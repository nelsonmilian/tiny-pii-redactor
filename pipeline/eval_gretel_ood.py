"""Out-of-distribution PII redaction benchmark on Gretel Finance PII (English test).

Reproducibly compares local CPU redactors across the exact same N English documents
from `gretelai/synthetic_pii_finance_multilingual` (default: 200 docs, seed=42):

  - tiny-7m:       tiny-pii-redactor 6.93M Q8 (Rust/Candle, 6.69 MB weights, f32 compute)
  - tiny-9m:       tiny-pii-redactor 9.06M Q8 (Rust/Candle, 8.72 MB weights, f32 compute)
  - presidio:      Microsoft Presidio + spaCy en_core_web_lg
  - piiranha-q8:   iiiorg/piiranha-v1 (per-row symmetric Q8 weights, f32 compute — matches tiny-pii)
  - gliner-q8:     urchade/gliner_multi_pii-v1 (per-row symmetric Q8 weights, f32 compute — matches tiny-pii)
  - piiranha-fp32: iiiorg/piiranha-v1-detect-personal-information (PyTorch FP32)
  - piiranha-int8: iiiorg/piiranha-v1-detect-personal-information (ONNX Runtime dynamic INT8)
  - gliner-fp32:   urchade/gliner_multi_pii-v1 (PyTorch FP32)
  - gliner-int8:   urchade/gliner_multi_pii-v1 (ONNX Runtime dynamic INT8)

Usage:
  python3 pipeline/eval_gretel_ood.py --models tiny-7m,tiny-9m
  python3 pipeline/eval_gretel_ood.py --models tiny-7m,tiny-9m,presidio,piiranha-q8,gliner-q8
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
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_PARQUET = REPO / "data" / "gretel_test.parquet"
DEFAULT_OUT = REPO / "artifacts" / "gretel_ood_results.json"

# Excluded from core PII scoring (and from FP penalties when predicted)
NON_CORE_GRETEL = {"date", "time", "date_time", "company"}

# Universal categories for per-category recall breakdown
CAT_MAP = {
    "name": "name",
    "first_name": "name",
    "last_name": "name",
    "email": "email",
    "phone_number": "phone",
    "street_address": "address",
    "ssn": "ssn",
    "credit_card_number": "card",
    "iban": "bank_id",
    "bban": "bank_id",
    "bank_routing_number": "bank_id",
    "swift_bic_code": "bank_id",
}

GLINER_LABELS = [
    "person",
    "email",
    "phone number",
    "street address",
    "social security number",
    "credit card number",
    "bank account number",
    "iban",
    "passport number",
    "driver's license",
    "date of birth",
    "ip address",
    "password",
    "username",
]

# Core Nemotron-PII snake_case labels matching nvidia/gliner-PII's training schema
NVIDIA_GLINER_CORE_LABELS = [
    "first_name",
    "last_name",
    "email",
    "phone_number",
    "street_address",
    "postcode",
    "date_of_birth",
    "ssn",
    "national_id",
    "tax_id",
    "credit_debit_card",
    "cvv",
    "account_number",
    "bank_routing_number",
    "swift_bic",
    "password",
    "pin",
    "api_key",
    "user_name",
    "ipv4",
    "ipv6",
    "mac_address",
]

# Core high-risk PII subset of ai4privacy_v2 (excludes non-PII financial fields like
# AMOUNT, CURRENCY, COMPANYNAME, DATE, TIME, JOBTITLE, etc., matching tiny-pii-redactor)
AI4PRIVACY_CORE_LABELS = {
    "FIRSTNAME",
    "MIDDLENAME",
    "LASTNAME",
    "PREFIX",
    "EMAIL",
    "PHONENUMBER",
    "BUILDINGNUMBER",
    "STREET",
    "SECONDARYADDRESS",
    "ZIPCODE",
    "NEARBYGPSCOORDINATE",
    "DOB",
    "SSN",
    "ACCOUNTNUMBER",
    "BIC",
    "IBAN",
    "CREDITCARDNUMBER",
    "CREDITCARDCVV",
    "MASKEDNUMBER",
    "BITCOINADDRESS",
    "ETHEREUMADDRESS",
    "LITECOINADDRESS",
    "PASSWORD",
    "PIN",
    "USERNAME",
    "IP",
    "IPV4",
    "IPV6",
    "MAC",
    "PHONEIMEI",
    "VEHICLEVIN",
    "VEHICLEVRM",
}


def ensure_gretel_parquet(path: Path) -> Path:
    if path.exists():
        return path
    from huggingface_hub import hf_hub_download

    path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id="gretelai/synthetic_pii_finance_multilingual",
        filename="data/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    shutil.copyfile(downloaded, path)
    return path


def load_sample(parquet_path: Path, n: int = 200, seed: int = 42) -> list[dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    en = [r for r in table.to_pylist() if r.get("language") == "English"]
    filtered = []
    for r in en:
        spans = json.loads(r["pii_spans"])
        core = [s for s in spans if s["label"] not in NON_CORE_GRETEL]
        non_core = [s for s in spans if s["label"] in NON_CORE_GRETEL]
        if core:
            filtered.append(
                {
                    "text": r["generated_text"],
                    "core": core,
                    "non_core": non_core,
                }
            )
    rng = random.Random(seed)
    rng.shuffle(filtered)
    return filtered[:n]


def score_predictions(docs: list[dict], pred_spans_per_doc: list[list[tuple[int, int]]]) -> dict:
    """Char-level P/R/F1 over non-whitespace chars (gold non_core ignored from FP)
    plus per-category span recall (>= 50% non-whitespace char coverage)."""
    tp = fp = fn = 0
    cat_hit = defaultdict(int)
    cat_tot = defaultdict(int)
    span_hit = 0
    span_tot = 0

    for doc, preds in zip(docs, pred_spans_per_doc):
        text = doc["text"]
        n = len(text)
        gold_mask = bytearray(n)
        ignore_mask = bytearray(n)
        pred_mask = bytearray(n)

        for sp in doc["core"]:
            s, e = max(0, sp["start"]), min(n, sp["end"])
            for i in range(s, e):
                gold_mask[i] = 1
        for sp in doc["non_core"]:
            s, e = max(0, sp["start"]), min(n, sp["end"])
            for i in range(s, e):
                if not gold_mask[i]:
                    ignore_mask[i] = 1
        for s, e in preds:
            s, e = max(0, s), min(n, e)
            for i in range(s, e):
                pred_mask[i] = 1

        for i, ch in enumerate(text):
            if ch.isspace():
                continue
            g = gold_mask[i]
            p = pred_mask[i]
            if g and p:
                tp += 1
            elif g and not p:
                fn += 1
            elif p and not g and not ignore_mask[i]:
                fp += 1

        for sp in doc["core"]:
            s, e = max(0, sp["start"]), min(n, sp["end"])
            non_ws = [i for i in range(s, e) if not text[i].isspace()]
            if not non_ws:
                continue
            cov = sum(1 for i in non_ws if pred_mask[i]) / len(non_ws)
            hit = 1 if cov >= 0.5 else 0
            span_tot += 1
            span_hit += hit
            cat = CAT_MAP.get(sp["label"])
            if cat:
                cat_tot[cat] += 1
                cat_hit[cat] += hit

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    cat_rec = {k: round(100.0 * cat_hit[k] / cat_tot[k], 1) for k in sorted(cat_tot)}
    return {
        "char_p": round(100.0 * prec, 2),
        "char_r": round(100.0 * rec, 2),
        "char_f1": round(100.0 * f1, 2),
        "span_recall_50": round(100.0 * span_hit / span_tot, 2) if span_tot else 0.0,
        "span_tot": span_tot,
        "cat_recall": cat_rec,
        "cat_counts": dict(sorted(cat_tot.items())),
    }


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


def run_tiny_pii(docs: list[dict], binary: Path, model_dir: Path, threads: int) -> tuple[list, list[float], float]:
    weights_mb = (model_dir / "model.safetensors").stat().st_size / (1024 * 1024)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for d in docs:
            f.write(json.dumps({"text": d["text"]}) + "\n")
        in_path = f.name
    try:
        proc = subprocess.run(
            [str(binary), "--model-dir", str(model_dir), "--threads", str(threads), "--batch-jsonl", in_path],
            text=True,
            capture_output=True,
            check=True,
        )
        preds = []
        times = []
        for line in proc.stdout.splitlines():
            obj = json.loads(line)
            preds.append([(sp["char_start"], sp["char_end"]) for sp in obj["spans"]])
            times.append(obj["elapsed_ms"])
        return preds, times, weights_mb
    finally:
        os.unlink(in_path)


def run_presidio(docs: list[dict]) -> tuple[list, list[float]]:
    from presidio_analyzer import AnalyzerEngine

    ae = AnalyzerEngine()
    entities = [
        "CREDIT_CARD",
        "EMAIL_ADDRESS",
        "IBAN_CODE",
        "IP_ADDRESS",
        "MAC_ADDRESS",
        "MEDICAL_LICENSE",
        "PERSON",
        "PHONE_NUMBER",
        "UK_NHS",
        "US_BANK_NUMBER",
        "US_DRIVER_LICENSE",
        "US_ITIN",
        "US_PASSPORT",
        "US_SSN",
    ]
    _ = ae.analyze(text=docs[0]["text"], language="en", entities=entities)
    preds = []
    times = []
    for d in docs:
        t0 = time.perf_counter()
        res = ae.analyze(text=d["text"], language="en", entities=entities)
        times.append((time.perf_counter() - t0) * 1000.0)
        preds.append([(r.start, r.end) for r in res])
    return preds, times


def apply_per_row_q8(module) -> float:
    """Apply the exact same per-row symmetric INT8 weight-only quantization used by
    tiny-pii-redactor (INT8 weights + FP32 per-row scales for >=2D tensors, FP32 for 1D,
    dequantized to FP32 in memory for runtime compute). Returns exact serialized weight MB."""
    import torch

    total_bytes = 0
    with torch.no_grad():
        for _name, p in module.named_parameters():
            if p.ndim >= 2:
                w = p.data.float()
                flat = w.reshape(w.shape[0], -1)
                scale = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                q = torch.clamp(torch.round(flat / scale), -127, 127).to(torch.int8)
                p.data.copy_((q.float() * scale).reshape_as(w).to(p.dtype))
                total_bytes += q.numel() * 1 + scale.numel() * 4
            else:
                total_bytes += p.numel() * 4
    return total_bytes / (1024 * 1024)


def run_hf_token_cls(
    docs: list[dict],
    model_id: str,
    threads: int,
    per_row_q8: bool = False,
    allowed_base_labels: set[str] | None = None,
) -> tuple[list, list[float], int, float]:
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForTokenClassification.from_pretrained(model_id).eval()
    n_params = sum(p.numel() for p in model.parameters())
    if per_row_q8:
        weights_mb = apply_per_row_q8(model)
    else:
        weights_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)

    keep_ids: set[int] = set()
    for k, v in model.config.id2label.items():
        if v == "O":
            continue
        base = v.split("-", 1)[-1]
        if allowed_base_labels is None or base in allowed_base_labels:
            keep_ids.add(int(k))

    def predict_one(text: str):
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
        offsets = enc.pop("offset_mapping")
        enc.pop("overflow_to_sample_mapping", None)
        spans = []
        with torch.no_grad():
            logits = model(**enc).logits
            pred_ids = logits.argmax(dim=-1)
        for bi in range(pred_ids.shape[0]):
            for ti, pid in enumerate(pred_ids[bi].tolist()):
                s, e = offsets[bi][ti].tolist()
                if s != e and pid in keep_ids:
                    spans.append((s, e))
        return spans

    _ = predict_one(docs[0]["text"])
    preds, times = [], []
    for d in docs:
        t0 = time.perf_counter()
        sp = predict_one(d["text"])
        times.append((time.perf_counter() - t0) * 1000.0)
        preds.append(sp)
    return preds, times, n_params, weights_mb


def run_piiranha_pt(docs: list[dict], threads: int, per_row_q8: bool = False) -> tuple[list, list[float], int, float]:
    return run_hf_token_cls(
        docs,
        "iiiorg/piiranha-v1-detect-personal-information",
        threads=threads,
        per_row_q8=per_row_q8,
        allowed_base_labels=None,
    )


def run_piiranha_int8(docs: list[dict], threads: int, keep_onnx: bool = False) -> tuple[list, list[float], int, float]:
    import numpy as np
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    mid = "iiiorg/piiranha-v1-detect-personal-information"
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForTokenClassification.from_pretrained(mid).eval()
    n_params = sum(p.numel() for p in model.parameters())
    o_id = [k for k, v in model.config.id2label.items() if v == "O"][0]

    tmp_dir = Path(tempfile.mkdtemp(prefix="piiranha_onnx_"))
    try:
        fp32_onnx = tmp_dir / "model.onnx"
        int8_onnx = tmp_dir / "model_quantized.onnx"
        dummy = tok("Customer Alex Murphy called.", return_tensors="pt")
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_onnx),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "logits": {0: "batch", 1: "seq"},
            },
            opset_version=17,
            dynamo=False,
        )
        del model
        quantize_dynamic(
            model_input=str(fp32_onnx),
            model_output=str(int8_onnx),
            weight_type=QuantType.QUInt8,
        )
        fp32_onnx.unlink(missing_ok=True)
        weights_mb = int8_onnx.stat().st_size / (1024 * 1024)

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(int8_onnx), sess_options=so, providers=["CPUExecutionProvider"])

        def predict_one(text: str):
            enc = tok(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=512,
                stride=64,
                return_overflowing_tokens=True,
                return_tensors="np",
                padding=True,
            )
            offsets = enc["offset_mapping"]
            logits = sess.run(
                ["logits"],
                {
                    "input_ids": enc["input_ids"].astype(np.int64),
                    "attention_mask": enc["attention_mask"].astype(np.int64),
                },
            )[0]
            pred_ids = logits.argmax(axis=-1)
            spans = []
            for bi in range(pred_ids.shape[0]):
                for ti, pid in enumerate(pred_ids[bi].tolist()):
                    s, e = int(offsets[bi][ti][0]), int(offsets[bi][ti][1])
                    if s != e and pid != o_id:
                        spans.append((s, e))
            return spans

        _ = predict_one(docs[0]["text"])
        preds, times = [], []
        for d in docs:
            t0 = time.perf_counter()
            sp = predict_one(d["text"])
            times.append((time.perf_counter() - t0) * 1000.0)
            preds.append(sp)
        return preds, times, n_params, weights_mb
    finally:
        if not keep_onnx:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _gliner_predict_chunked(model, text: str, labels: list[str] = GLINER_LABELS) -> list[tuple[int, int]]:
    if len(text) <= 1200:
        ents = model.predict_entities(text, labels, threshold=0.5)
        return [(e["start"], e["end"]) for e in ents]
    spans = []
    pos = 0
    while pos < len(text):
        end = min(len(text), pos + 1100)
        if end < len(text):
            sp = text.rfind(" ", pos + 700, end)
            if sp > pos:
                end = sp
        ents = model.predict_entities(text[pos:end], labels, threshold=0.5)
        for e in ents:
            spans.append((pos + e["start"], pos + e["end"]))
        if end >= len(text):
            break
        pos = max(pos + 1, end - 120)
    return spans


def run_gliner_pt(
    docs: list[dict],
    threads: int,
    per_row_q8: bool = False,
    model_id: str = "urchade/gliner_multi_pii-v1",
    labels: list[str] = GLINER_LABELS,
) -> tuple[list, list[float], int, float]:
    import torch
    from gliner import GLiNER

    torch.set_num_threads(threads)
    model = GLiNER.from_pretrained(model_id)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    if per_row_q8:
        weights_mb = apply_per_row_q8(model)
    else:
        weights_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)

    _ = _gliner_predict_chunked(model, docs[0]["text"], labels=labels)
    preds, times = [], []
    for d in docs:
        t0 = time.perf_counter()
        sp = _gliner_predict_chunked(model, d["text"], labels=labels)
        times.append((time.perf_counter() - t0) * 1000.0)
        preds.append(sp)
    return preds, times, n_params, weights_mb


def run_gliner_int8(docs: list[dict], threads: int, keep_onnx: bool = False) -> tuple[list, list[float], int, float]:
    import onnxruntime as ort
    from gliner import GLiNER

    mid = "urchade/gliner_multi_pii-v1"
    pt_model = GLiNER.from_pretrained(mid)
    pt_model.eval()
    n_params = sum(p.numel() for p in pt_model.parameters())

    tmp_dir = Path(tempfile.mkdtemp(prefix="gliner_onnx_"))
    try:
        exported = pt_model.export_to_onnx(tmp_dir, quantize=True)
        fp32_onnx = Path(exported["onnx_path"])
        int8_onnx = Path(exported["quantized_path"])
        del pt_model
        fp32_onnx.unlink(missing_ok=True)
        weights_mb = int8_onnx.stat().st_size / (1024 * 1024)

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        ort_model = GLiNER.from_pretrained(
            str(tmp_dir),
            load_onnx_model=True,
            onnx_model_file=int8_onnx.name,
            runtime_options={"session_options": so, "providers": ["CPUExecutionProvider"]},
        )

        _ = _gliner_predict_chunked(ort_model, docs[0]["text"])
        preds, times = [], []
        for d in docs:
            t0 = time.perf_counter()
            sp = _gliner_predict_chunked(ort_model, d["text"])
            times.append((time.perf_counter() - t0) * 1000.0)
            preds.append(sp)
        return preds, times, n_params, weights_mb
    finally:
        if not keep_onnx:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Gretel Finance OOD PII benchmark harness")
    ap.add_argument(
        "--models",
        default="tiny-7m,tiny-9m",
        help="Comma-separated models: tiny-7m,tiny-9m,presidio,piiranha-fp32,piiranha-int8,gliner-fp32,gliner-int8",
    )
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--bin", dest="binary", default=None, help="Path to pii-redact binary")
    ap.add_argument("--gretel-parquet", type=Path, default=DEFAULT_PARQUET)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--keep-onnx", action="store_true")
    args = ap.parse_args()

    parquet_path = ensure_gretel_parquet(args.gretel_parquet)
    docs = load_sample(parquet_path, n=args.n, seed=args.seed)
    avg_ch = sum(len(d["text"]) for d in docs) / len(docs)
    med_ch = statistics.median(len(d["text"]) for d in docs)
    total_core = sum(len(d["core"]) for d in docs)
    print(f"Dataset: gretelai/synthetic_pii_finance_multilingual (English test, n={len(docs)}, seed={args.seed})")
    print(f"Avg={avg_ch:.0f} chars, median={med_ch:.0f} chars, core spans={total_core}, threads={args.threads}\n")

    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    results: dict[str, dict] = {}
    if args.out.exists():
        try:
            results = json.loads(args.out.read_text())
        except Exception:
            results = {}

    binary = None
    if any(m.startswith("tiny-") for m in selected):
        binary = resolve_binary(args.binary)

    for key in selected:
        if key == "tiny-7m":
            label = "tiny-pii-redactor (6.93M Q8)"
            preds, times, mb = run_tiny_pii(docs, binary, REPO / "dist/model", args.threads)
            sc = score_predictions(docs, preds)
            sc.update(p50_ms=round(statistics.median(times), 1), mean_ms=round(statistics.mean(times), 1), weights_mb=round(mb, 2), params_m=6.93, runtime="rust-candle-f32-from-q8")
        elif key == "tiny-9m":
            label = "tiny-pii-redactor (9.06M Q8)"
            preds, times, mb = run_tiny_pii(docs, binary, REPO / "dist/model-lossless-9m", args.threads)
            sc = score_predictions(docs, preds)
            sc.update(p50_ms=round(statistics.median(times), 1), mean_ms=round(statistics.mean(times), 1), weights_mb=round(mb, 2), params_m=9.06, runtime="rust-candle-f32-from-q8")
        elif key == "presidio":
            label = "Microsoft Presidio (en_core_web_lg)"
            preds, times = run_presidio(docs)
            sc = score_predictions(docs, preds)
            sc.update(p50_ms=round(statistics.median(times), 1), mean_ms=round(statistics.mean(times), 1), weights_mb=382.0, runtime="spacy-en_core_web_lg")
        elif key == "isotonic-distilbert-q8":
            label = "Isotonic DistilBERT PII (66M EN Q8)"
            preds, times, n_p, mb = run_hf_token_cls(
                docs,
                "Isotonic/distilbert_finetuned_ai4privacy_v2",
                threads=args.threads,
                per_row_q8=True,
                allowed_base_labels=AI4PRIVACY_CORE_LABELS,
            )
            sc = score_predictions(docs, preds)
            sc.update(p50_ms=round(statistics.median(times), 1), mean_ms=round(statistics.mean(times), 1), weights_mb=round(mb, 1), params_m=round(n_p / 1e6, 1), runtime="pytorch-f32-from-q8", lang="en")
        elif key == "isotonic-deberta-q8":
            label = "Isotonic DeBERTa-v3 PII (184M EN Q8)"
            preds, times, n_p, mb = run_hf_token_cls(
                docs,
                "Isotonic/deberta-v3-base_finetuned_ai4privacy_v2",
                threads=args.threads,
                per_row_q8=True,
                allowed_base_labels=AI4PRIVACY_CORE_LABELS,
            )
            sc = score_predictions(docs, preds)
            sc.update(p50_ms=round(statistics.median(times), 1), mean_ms=round(statistics.mean(times), 1), weights_mb=round(mb, 1), params_m=round(n_p / 1e6, 1), runtime="pytorch-f32-from-q8", lang="en")
        elif key == "nvidia-gliner-q8":
            label = "NVIDIA GLiNER-PII (446M EN Q8)"
            preds, times, n_p, mb = run_gliner_pt(
                docs,
                args.threads,
                per_row_q8=True,
                model_id="nvidia/gliner-PII",
                labels=NVIDIA_GLINER_CORE_LABELS,
            )
            sc = score_predictions(docs, preds)
            sc.update(p50_ms=round(statistics.median(times), 1), mean_ms=round(statistics.mean(times), 1), weights_mb=round(mb, 1), params_m=round(n_p / 1e6, 1), runtime="pytorch-f32-from-q8", lang="en")
        elif key == "piiranha-q8":
            label = "Piiranha v1 (278M Q8)"
            preds, times, n_p, mb = run_piiranha_pt(docs, args.threads, per_row_q8=True)
            sc = score_predictions(docs, preds)
            sc.update(p50_ms=round(statistics.median(times), 1), mean_ms=round(statistics.mean(times), 1), weights_mb=round(mb, 1), params_m=round(n_p / 1e6, 1), runtime="pytorch-f32-from-q8")
        elif key == "piiranha-fp32":
            label = "Piiranha v1 (278M FP32)"
            preds, times, n_p, mb = run_piiranha_pt(docs, args.threads, per_row_q8=False)
            sc = score_predictions(docs, preds)
            sc.update(p50_ms=round(statistics.median(times), 1), mean_ms=round(statistics.mean(times), 1), weights_mb=round(mb, 1), params_m=round(n_p / 1e6, 1), runtime="pytorch-fp32")
        elif key == "piiranha-int8":
            label = "Piiranha v1 (278M ONNX INT8)"
            preds, times, n_p, mb = run_piiranha_int8(docs, args.threads, keep_onnx=args.keep_onnx)
            sc = score_predictions(docs, preds)
            sc.update(p50_ms=round(statistics.median(times), 1), mean_ms=round(statistics.mean(times), 1), weights_mb=round(mb, 1), params_m=round(n_p / 1e6, 1), runtime="onnxruntime-int8")
        elif key == "gliner-q8":
            label = "GLiNER Multi-PII v1 (289M Q8)"
            preds, times, n_p, mb = run_gliner_pt(docs, args.threads, per_row_q8=True)
            sc = score_predictions(docs, preds)
            sc.update(p50_ms=round(statistics.median(times), 1), mean_ms=round(statistics.mean(times), 1), weights_mb=round(mb, 1), params_m=round(n_p / 1e6, 1), runtime="pytorch-f32-from-q8")
        elif key == "gliner-fp32":
            label = "GLiNER Multi-PII v1 (289M FP32)"
            preds, times, n_p, mb = run_gliner_pt(docs, args.threads, per_row_q8=False)
            sc = score_predictions(docs, preds)
            sc.update(p50_ms=round(statistics.median(times), 1), mean_ms=round(statistics.mean(times), 1), weights_mb=round(mb, 1), params_m=round(n_p / 1e6, 1), runtime="pytorch-fp32")
        elif key == "gliner-int8":
            label = "GLiNER Multi-PII v1 (289M ONNX INT8)"
            preds, times, n_p, mb = run_gliner_int8(docs, args.threads, keep_onnx=args.keep_onnx)
            sc = score_predictions(docs, preds)
            sc.update(p50_ms=round(statistics.median(times), 1), mean_ms=round(statistics.mean(times), 1), weights_mb=round(mb, 1), params_m=round(n_p / 1e6, 1), runtime="onnxruntime-int8")
        else:
            raise ValueError(f"Unknown model key: {key}")

        results[label] = sc
        print(
            f"{label}: weights={sc['weights_mb']} MB, Char F1={sc['char_f1']}% "
            f"(P={sc['char_p']}%, R={sc['char_r']}%), SpanR@50={sc['span_recall_50']}%, "
            f"p50={sc['p50_ms']} ms (mean={sc['mean_ms']} ms)"
        )
        print(f"   cats: {sc['cat_recall']}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
