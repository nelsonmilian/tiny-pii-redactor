"""Multi-domain English-only OOD PII benchmark suite:
  1. TAB (echr_test.json): 127 REAL human-written ECHR legal rulings (median 3,886 chars)
  2. Privy (PIIMB privy): 300 structured JSON/SQL/HTML/API developer payloads (seed=42)
  3. ai4privacy-en (PIIMB): 300 general-domain English documents (seed=42)

Benchmarks English-only local CPU models (4 threads, matched per-row symmetric Q8 weights
expanded to FP32 at runtime):
  - tiny-pii-redactor 6.93M Q8 (default Core-35 + --all-entities)
  - tiny-pii-redactor 9.06M Q8 (default Core-35 + --all-entities)
  - Isotonic/distilbert_finetuned_ai4privacy_v2 (66.4M EN Q8)
  - Microsoft Presidio (en_core_web_lg)

Usage:
  python3 pipeline/eval_ood_suite.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "data"
DEFAULT_OUT = REPO / "artifacts" / "extra_ood_results.json"

TAB_URL = "https://raw.githubusercontent.com/NorskRegnesentral/text-anonymization-benchmark/master/echr_test.json"
PIIMB_URL = "https://huggingface.co/datasets/piimb/pii-masking-benchmark/resolve/main/data/test.jsonl"


def ensure_file(path: Path, url: str) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {path} ...", flush=True)
    urllib.request.urlretrieve(url, path)
    return path


def resolve_binary(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    for cand in [
        REPO / "pii-redact" / "target" / "release" / "pii-redact",
        REPO / "dist" / "pii-redact",
    ]:
        if cand.exists():
            return cand
    found = shutil.which("pii-redact")
    if found:
        return Path(found)
    raise FileNotFoundError("Could not locate pii-redact binary; pass --bin <PATH>")


def load_tab(path: Path) -> list[dict]:
    raw = json.loads(path.read_text())
    docs = []
    for r in raw:
        ann = list(r["annotations"].values())[0]["entity_mentions"]
        direct_person, masked_person, direct_all, masked_all, other_mentions = [], [], [], [], []
        for m in ann:
            sp = (m["start_offset"], m["end_offset"], m["entity_type"])
            it = m["identifier_type"]
            if it == "DIRECT":
                direct_all.append(sp)
                masked_all.append(sp)
                if m["entity_type"] == "PERSON":
                    direct_person.append(sp)
                    masked_person.append(sp)
                else:
                    other_mentions.append(sp)
            elif it == "QUASI":
                masked_all.append(sp)
                if m["entity_type"] == "PERSON":
                    masked_person.append(sp)
                else:
                    other_mentions.append(sp)
            else:
                other_mentions.append(sp)
        docs.append(
            {
                "text": r["text"],
                "direct_person": direct_person,
                "masked_person": masked_person,
                "direct_all": direct_all,
                "masked_all": masked_all,
                "other_mentions": other_mentions,
            }
        )
    return docs


def load_piimb_task(path: Path, task: str, n: int = 300, seed: int = 42) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["task_name"] == task and r["entities"]:
                rows.append(
                    {
                        "text": r["text"],
                        "spans": [(e["start"], e["end"], e["label"]) for e in r["entities"]],
                    }
                )
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:n]


def score_binary(
    docs: list[dict],
    preds_per_doc: list[list[tuple[int, int]]],
    gold_key: str,
    ignore_key: str | None = None,
) -> dict:
    tp = fp = fn = 0
    span_hit = span_tot = 0
    for doc, preds in zip(docs, preds_per_doc):
        text = doc["text"]
        n = len(text)
        gmask = bytearray(n)
        imask = bytearray(n)
        pmask = bytearray(n)
        for s, e, _ in doc[gold_key]:
            for i in range(max(0, s), min(n, e)):
                gmask[i] = 1
        if ignore_key:
            for s, e, _ in doc[ignore_key]:
                for i in range(max(0, s), min(n, e)):
                    if not gmask[i]:
                        imask[i] = 1
        for s, e in preds:
            for i in range(max(0, s), min(n, e)):
                pmask[i] = 1
        for i, ch in enumerate(text):
            if ch.isspace():
                continue
            g, p = gmask[i], pmask[i]
            if g and p:
                tp += 1
            elif g and not p:
                fn += 1
            elif p and not g and not imask[i]:
                fp += 1
        for s, e, _ in doc[gold_key]:
            non_ws = [i for i in range(max(0, s), min(n, e)) if not text[i].isspace()]
            if not non_ws:
                continue
            cov = sum(1 for i in non_ws if pmask[i]) / len(non_ws)
            span_tot += 1
            if cov >= 0.5:
                span_hit += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    f2 = 5 * prec * rec / (4 * prec + rec) if (4 * prec + rec) else 0.0
    return {
        "char_p": round(100 * prec, 2),
        "char_r": round(100 * rec, 2),
        "char_f1": round(100 * f1, 2),
        "char_f2": round(100 * f2, 2),
        "span_r50": round(100 * span_hit / span_tot, 2) if span_tot else 0.0,
        "spans": span_tot,
    }


def run_tiny(
    binary: Path,
    docs: list[dict],
    model_dir: Path,
    threads: int = 4,
    all_entities: bool = False,
    labels_filter: set[str] | None = None,
):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for d in docs:
            f.write(json.dumps({"text": d["text"]}) + "\n")
        in_path = f.name
    try:
        cmd = [str(binary), "--model-dir", str(model_dir), "--threads", str(threads), "--batch-jsonl", in_path]
        if all_entities:
            cmd.append("--all-entities")
        proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
        preds, times = [], []
        for line in proc.stdout.splitlines():
            obj = json.loads(line)
            sps = [
                (sp["char_start"], sp["char_end"])
                for sp in obj["spans"]
                if labels_filter is None or sp["label"] in labels_filter
            ]
            preds.append(sps)
            times.append(obj["elapsed_ms"])
        return preds, times
    finally:
        os.unlink(in_path)


def make_presidio():
    from presidio_analyzer import AnalyzerEngine

    return AnalyzerEngine()


def run_presidio(ae, docs: list[dict], entities: list[str] | None = None):
    _ = ae.analyze(text=docs[0]["text"], language="en", entities=entities)
    preds, times = [], []
    for d in docs:
        t0 = time.perf_counter()
        res = ae.analyze(text=d["text"], language="en", entities=entities)
        times.append((time.perf_counter() - t0) * 1000.0)
        preds.append([(r.start, r.end) for r in res])
    return preds, times


def make_isotonic_distilbert_q8(threads: int = 4):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    torch.set_num_threads(threads)
    mid = "Isotonic/distilbert_finetuned_ai4privacy_v2"
    tok = AutoTokenizer.from_pretrained(mid)
    m = AutoModelForTokenClassification.from_pretrained(mid).eval()
    with torch.no_grad():
        for _, p in m.named_parameters():
            if p.ndim >= 2:
                w = p.data.float()
                flat = w.reshape(w.shape[0], -1)
                scale = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                q = torch.clamp(torch.round(flat / scale), -127, 127).to(torch.int8)
                p.data.copy_((q.float() * scale).reshape_as(w).to(p.dtype))
    return tok, m


def run_isotonic(tok, m, docs: list[dict], allowed_base: set[str] | None = None):
    import torch

    keep_ids = {
        int(k)
        for k, v in m.config.id2label.items()
        if v != "O" and (allowed_base is None or v.split("-", 1)[-1] in allowed_base)
    }

    def pred_one(text: str):
        enc = tok(
            text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=512,
            stride=64,
            return_overflowing_tokens=True,
            return_tensors="pt",
            padding=True,
        )
        off = enc.pop("offset_mapping")
        enc.pop("overflow_to_sample_mapping", None)
        with torch.no_grad():
            pids = m(**enc).logits.argmax(dim=-1)
        sps = []
        for bi in range(pids.shape[0]):
            for ti, pid in enumerate(pids[bi].tolist()):
                s, e = off[bi][ti].tolist()
                if s != e and pid in keep_ids:
                    sps.append((s, e))
        return sps

    _ = pred_one(docs[0]["text"])
    preds, times = [], []
    for d in docs:
        t0 = time.perf_counter()
        sps = pred_one(d["text"])
        times.append((time.perf_counter() - t0) * 1000.0)
        preds.append(sps)
    return preds, times


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-domain English-only OOD PII benchmark (TAB + Privy + ai4privacy-en)")
    ap.add_argument("--bin", dest="binary", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=300, help="Sample size for Privy and ai4privacy-en")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    binary = resolve_binary(args.binary)
    tab_path = ensure_file(args.data_dir / "echr_test.json", TAB_URL)
    piimb_path = ensure_file(args.data_dir / "piimb_test.jsonl", PIIMB_URL)

    tab_docs = load_tab(tab_path)
    privy_docs = load_piimb_task(piimb_path, "privy", n=args.n, seed=args.seed)
    ai4p_docs = load_piimb_task(piimb_path, "ai4privacy-en", n=args.n, seed=args.seed)

    ae = make_presidio()
    tok, iso = make_isotonic_distilbert_q8(threads=args.threads)
    all_res: dict[str, dict] = {}

    tab_res = {}
    for name, fn in [
        ("tiny-6.93M Q8 (PERSON)", lambda: run_tiny(binary, tab_docs, REPO / "dist/model", args.threads, False, {"first_name", "last_name"})),
        ("tiny-9.06M Q8 (PERSON)", lambda: run_tiny(binary, tab_docs, REPO / "dist/model-lossless-9m", args.threads, False, {"first_name", "last_name"})),
        ("Isotonic DistilBERT 66M Q8 (PERSON)", lambda: run_isotonic(tok, iso, tab_docs, {"FIRSTNAME", "MIDDLENAME", "LASTNAME", "PREFIX"})),
        ("Presidio en_core_web_lg (PERSON)", lambda: run_presidio(ae, tab_docs, ["PERSON"])),
    ]:
        preds, times = fn()
        sc_p = score_binary(tab_docs, preds, "masked_person", ignore_key="other_mentions")
        sc_dp = score_binary(tab_docs, preds, "direct_person", ignore_key="other_mentions")
        tab_res[name] = {**sc_p, "direct_person_span_r50": sc_dp["span_r50"], "p50_ms": round(statistics.median(times), 1)}

    for name, fn in [
        ("tiny-6.93M Q8 (--all-entities)", lambda: run_tiny(binary, tab_docs, REPO / "dist/model", args.threads, True)),
        ("tiny-9.06M Q8 (--all-entities)", lambda: run_tiny(binary, tab_docs, REPO / "dist/model-lossless-9m", args.threads, True)),
        ("Isotonic DistilBERT 66M Q8 (all)", lambda: run_isotonic(tok, iso, tab_docs, None)),
        ("Presidio en_core_web_lg (all)", lambda: run_presidio(ae, tab_docs, None)),
    ]:
        preds, times = fn()
        sc_all = score_binary(tab_docs, preds, "masked_all", ignore_key="other_mentions")
        sc_dir = score_binary(tab_docs, preds, "direct_all", ignore_key="other_mentions")
        tab_res[name] = {**sc_all, "direct_all_span_r50": sc_dir["span_r50"], "p50_ms": round(statistics.median(times), 1)}
    all_res["TAB_echr_test_127"] = tab_res

    privy_res = {}
    for name, fn in [
        ("tiny-6.93M Q8 (default)", lambda: run_tiny(binary, privy_docs, REPO / "dist/model", args.threads, False)),
        ("tiny-6.93M Q8 (--all-entities)", lambda: run_tiny(binary, privy_docs, REPO / "dist/model", args.threads, True)),
        ("tiny-9.06M Q8 (default)", lambda: run_tiny(binary, privy_docs, REPO / "dist/model-lossless-9m", args.threads, False)),
        ("tiny-9.06M Q8 (--all-entities)", lambda: run_tiny(binary, privy_docs, REPO / "dist/model-lossless-9m", args.threads, True)),
        ("Isotonic DistilBERT 66M Q8 (all)", lambda: run_isotonic(tok, iso, privy_docs, None)),
        ("Presidio en_core_web_lg (all)", lambda: run_presidio(ae, privy_docs, None)),
    ]:
        preds, times = fn()
        sc = score_binary(privy_docs, preds, "spans")
        privy_res[name] = {**sc, "p50_ms": round(statistics.median(times), 1)}
    all_res["Privy_300"] = privy_res

    ai4p_res = {}
    for name, fn in [
        ("tiny-6.93M Q8 (--all-entities)", lambda: run_tiny(binary, ai4p_docs, REPO / "dist/model", args.threads, True)),
        ("tiny-9.06M Q8 (--all-entities)", lambda: run_tiny(binary, ai4p_docs, REPO / "dist/model-lossless-9m", args.threads, True)),
        ("Isotonic DistilBERT 66M Q8 (in-dist!)", lambda: run_isotonic(tok, iso, ai4p_docs, None)),
        ("Presidio en_core_web_lg (all)", lambda: run_presidio(ae, ai4p_docs, None)),
    ]:
        preds, times = fn()
        sc = score_binary(ai4p_docs, preds, "spans")
        ai4p_res[name] = {**sc, "p50_ms": round(statistics.median(times), 1)}
    all_res["ai4privacy_en_300"] = ai4p_res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_res, indent=2) + "\n")
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
