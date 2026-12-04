"""Sparse Weight-Space Programming (WSP) compiler for tiny-pii-redactor.

Leaves dist/model-lossless-9m's 9.06M Q8 weights 100% BYTE-FOR-BYTE UNTOUCHED,
and appends only ~85 KB of generic sparse `wsp.*` neural tensors (binary lexical mask,
sparse relative-offset shifts, sparse GeGLU gates, sparse classifier head) into
model.safetensors — zero dense padding, zero base-model perturbation!

Compiled circuits:
  1. GitHub classic tokens:     ghp_<payload>                       -> [API_KEY]
  2. GitHub fine-grained PATs:  github_pat_<payload>                -> [API_KEY]
  3. OpenAI project keys:       sk-proj-<payload> (w/ hyphens/us)   -> [API_KEY]
  4. Anthropic API keys:        sk-ant-api03-<payload> (multi-dash) -> [API_KEY]
  5. AWS access key IDs:        AKIA<upper_alnum_payload>           -> [API_KEY]
  6. Contextual CVV/CVC codes:  cvv/cvc [:= ] <3-4 digits> (1-2tok) -> [CVV]
"""
import json
import re
import shutil
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file, save_file

SRC = Path("/Users/nmilian/Projects/tiny-pii-redactor/dist/model-lossless-9m")
OUT = Path("/Users/nmilian/.gemini/antigravity-cli/brain/50e24d66-4bc7-4a7a-866f-3a71fcd382e5/scratch/wsp/model-sparse-wsp")

# 64 slots: 0..21 are static binary lexical bits (packed into uint32 lexical_mask),
# 22..63 are dynamic scratch & output rails.
SLOTS = [
    # Static binary lexical bits (0..21 -> packed into u32 wsp.lexical_mask)
    "const1",          # 0: always 1.0 (GeGLU threshold rail)
    "f_gh",            # 1: "gh"
    "f_p",             # 2: "p"
    "f_us",            # 3: "_"
    "f_github",        # 4: "github" (case-insensitive)
    "f_pat",           # 5: "pat"
    "f_sk",            # 6: "sk"
    "f_dash",          # 7: "-"
    "f_proj",          # 8: "proj"
    "f_ant",           # 9: "ant"
    "f_api",           # 10: starts with "api"
    "f_digits",        # 11: pure ASCII digits ^[0-9]+$
    "f_AK",            # 12: "AK"
    "f_IA",            # 13: "IA"
    "f_cv",            # 14: "cv" / "CV"
    "f_v_or_c",        # 15: "v" / "c" / "V" / "C"
    "f_cvv_whole",     # 16: "cvv" / "cvc" / "cvv2" / "csc"
    "f_digits34",      # 17: pure 3 or 4 ASCII digits
    "f_sep",           # 18: ":" / "=" / "#" / "Ġ"
    "f_alnum",         # 19: purely [A-Za-z0-9]
    "f_upper_alnum",   # 20: purely [A-Z0-9]
    "f_body_char",     # 21: [A-Za-z0-9_]+ (continues a secret word)
    # Layer 0 shifted & bigram slots
    "l0_prev_gh",           # 22
    "l0_prev_github",       # 23
    "l0_prev_sk",           # 24
    "l0_prev_AK",           # 25
    "l0_prev_cv",           # 26
    "l0_next_upalnum",      # 27
    "l0_next_digits",       # 28
    "bi_ghp",               # 29
    "bi_github_us",         # 30
    "bi_sk_dash",           # 31
    "bi_cvv",               # 32
    "cand_cvv_num",         # 33
    # Layer 1 shifted & trigram slots
    "l1_prev_bi_ghp",       # 34
    "l1_prev_bi_github_us", # 35
    "l1_prev_bi_sk_dash",   # 36
    "l1_prev_bi_cvv",       # 37
    "l1_prev_sep",          # 38
    "l1_prev2_bi_cvv",      # 39
    "tri_ghp_",             # 40
    "tri_github_pat",       # 41
    "tri_sk_proj",          # 42
    "tri_sk_ant",           # 43
    "out_cvv",              # 44: FINAL CVV output rail
    # Layer 2 shifted & 4-token verified seeds
    "l2_prev_tri_github_pat", # 45
    "l2_prev_tri_sk_proj",    # 46
    "l2_prev_tri_sk_ant",     # 47
    "l2_next_alnum",          # 48
    "l2_next_api",            # 49
    "seed_sk_proj_",          # 50
    "seed_sk_ant_",           # 51
    # Layer 3..6 sk-ant-api03- & backward prefix propagation
    "l3_prev_sk_proj_",       # 52
    "l3_prev_sk_ant_",        # 53
    "l3_next_sk_seed",        # 54
    "sk_ant_api",             # 55
    "l4_prev_sk_ant_api",     # 56
    "l4_next2_sk_seed",       # 57
    "sk_ant_api03",           # 58
    "l5_prev_sk_ant_api03",   # 59
    "l5_next_dash_seed",      # 60
    "sk_ant_api03_",          # 61
    # Multi-segment rightward propagation & final API key output rails
    "in_sk_body",             # 62: active on verified payload tokens (propagates across hyphens!)
    "prev_in_sk_body",        # 63: shifted scratch for multi-hyphen propagation
    "out_api_key_word",       # 64: whole-word strong impulse (averages over multi-subword words)
    "out_api_key_prefix",     # 65: per-token impulse (sk, -, proj, ant, api03, -, hyphenated segs)
]
NUM_SLOTS = len(SLOTS)
SLOT = {name: i for i, name in enumerate(SLOTS)}


def build_lexical_mask(tokenizer_json_path, vocab_size):
    """Pack 22 binary lexical flags into a single uint32[vocab_size] tensor (79 KB)."""
    tj = json.loads(Path(tokenizer_json_path).read_text())
    vocab = tj["model"]["vocab"]
    mask = np.zeros(vocab_size, dtype=np.uint32)
    mask[:] = np.uint32(1 << SLOT["const1"])

    re_digits34 = re.compile(r"^[0-9]{3,4}$")
    re_digits = re.compile(r"^[0-9]+$")
    re_alnum = re.compile(r"^[A-Za-z0-9]+$")
    re_upper_alnum = re.compile(r"^[A-Z0-9]+$")
    re_body = re.compile(r"^[A-Za-z0-9_]+$")

    def set_bit(tid, name):
        mask[tid] |= np.uint32(1 << SLOT[name])

    for tok_str, tid in vocab.items():
        low = tok_str.lower()
        if tok_str == "gh":
            set_bit(tid, "f_gh")
        if tok_str == "p":
            set_bit(tid, "f_p")
        if tok_str == "_":
            set_bit(tid, "f_us")
        if low == "github":
            set_bit(tid, "f_github")
        if low == "pat":
            set_bit(tid, "f_pat")
        if tok_str == "sk":
            set_bit(tid, "f_sk")
        if tok_str == "-":
            set_bit(tid, "f_dash")
        if tok_str == "proj":
            set_bit(tid, "f_proj")
        if tok_str == "ant":
            set_bit(tid, "f_ant")
        if low.startswith("api"):
            set_bit(tid, "f_api")
        if re_digits.match(tok_str):
            set_bit(tid, "f_digits")
        if tok_str == "AK":
            set_bit(tid, "f_AK")
        if tok_str == "IA":
            set_bit(tid, "f_IA")
        if low == "cv":
            set_bit(tid, "f_cv")
        if low in ("v", "c"):
            set_bit(tid, "f_v_or_c")
        if low in ("cvv", "cvc", "cvv2", "csc"):
            set_bit(tid, "f_cvv_whole")
        if re_digits34.match(tok_str):
            set_bit(tid, "f_digits34")
        if tok_str in (":", "=", "#", "Ġ"):
            set_bit(tid, "f_sep")
        if re_alnum.match(tok_str):
            set_bit(tid, "f_alnum")
        if re_upper_alnum.match(tok_str):
            set_bit(tid, "f_upper_alnum")
        if re_body.match(tok_str):
            set_bit(tid, "f_body_char")

    return mask


class SparseLayerBuilder:
    def __init__(self):
        self.shifts = []  # (src, dst, delta, gain)
        self.num_neurons = 0
        self.wi_raw = []  # (is_gate, neuron, src_slot, weight)
        self.wo_raw = []  # (dst_slot, neuron, weight)

    def shift(self, src_name, dst_name, delta, gain=1.0):
        self.shifts.append((SLOT[src_name], SLOT[dst_name], int(delta), float(gain)))

    def gate(self, terms, thresh_lo, thresh_hi, dst_name, out_scale=1.0, k_sharp=16.0):
        """Exact 2-neuron GeGLU clamped step gate:
            out = (gelu(K*(sum - lo*c)) - gelu(K*(sum - hi*c))) * c / (K*(hi-lo))
        Output is ~0.0000 when sum < lo and ~out_scale when sum > hi.
        """
        n1 = self.num_neurons
        n2 = self.num_neurons + 1
        self.num_neurons += 2
        wo_gain = float(out_scale) / (float(k_sharp) * float(thresh_hi - thresh_lo))

        # Neuron 1: +gelu(K*(sum - lo*c)) * (+c)
        for name, w in terms:
            self.wi_raw.append((False, n1, SLOT[name], float(k_sharp * w)))
        self.wi_raw.append((False, n1, SLOT["const1"], float(-k_sharp * thresh_lo)))
        self.wi_raw.append((True, n1, SLOT["const1"], 1.0))
        self.wo_raw.append((SLOT[dst_name], n1, wo_gain))

        # Neuron 2: +gelu(K*(sum - hi*c)) * (-c)
        for name, w in terms:
            self.wi_raw.append((False, n2, SLOT[name], float(k_sharp * w)))
        self.wi_raw.append((False, n2, SLOT["const1"], float(-k_sharp * thresh_hi)))
        self.wi_raw.append((True, n2, SLOT["const1"], -1.0))
        self.wo_raw.append((SLOT[dst_name], n2, wo_gain))

    def export(self, out_dict, layer_idx):
        p = f"wsp.layers.{layer_idx}"
        if self.shifts:
            out_dict[f"{p}.shift_idx"] = np.array(
                [[s, d, dl] for (s, d, dl, _) in self.shifts], dtype=np.int64
            )
            out_dict[f"{p}.shift_val"] = np.array(
                [g for (_, _, _, g) in self.shifts], dtype=np.float32
            )
        if self.num_neurons > 0:
            n = self.num_neurons
            out_dict[f"{p}.mlp_neurons"] = np.array([n], dtype=np.uint32)
            out_dict[f"{p}.wi_idx"] = np.array(
                [[(n + ni if is_gate else ni), col] for (is_gate, ni, col, _) in self.wi_raw],
                dtype=np.uint32,
            )
            out_dict[f"{p}.wi_val"] = np.array(
                [w for (_, _, _, w) in self.wi_raw], dtype=np.float32
            )
            out_dict[f"{p}.wo_idx"] = np.array(
                [[dst, ni] for (dst, ni, _) in self.wo_raw], dtype=np.uint32
            )
            out_dict[f"{p}.wo_val"] = np.array(
                [w for (_, _, w) in self.wo_raw], dtype=np.float32
            )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((SRC / "config.json").read_text())
    tensors = dict(load_file(str(SRC / "model.safetensors")))
    base_bytes = (SRC / "model.safetensors").stat().st_size

    layers = []

    # Layer 0: Bigrams + AKIA + multi-token CVV candidate
    l0 = SparseLayerBuilder()
    l0.shift("f_gh", "l0_prev_gh", +1)
    l0.shift("f_github", "l0_prev_github", +1)
    l0.shift("f_sk", "l0_prev_sk", +1)
    l0.shift("f_AK", "l0_prev_AK", +1)
    l0.shift("f_cv", "l0_prev_cv", +1)
    l0.shift("f_upper_alnum", "l0_next_upalnum", -1)
    l0.shift("f_digits", "l0_next_digits", -1)
    l0.gate([("f_p", 1.0), ("l0_prev_gh", 1.0)], 1.35, 1.65, "bi_ghp")
    l0.gate([("f_us", 1.0), ("l0_prev_github", 1.0)], 1.35, 1.65, "bi_github_us")
    l0.gate([("f_dash", 1.0), ("l0_prev_sk", 1.0)], 1.35, 1.65, "bi_sk_dash")
    l0.gate([("f_v_or_c", 1.0), ("l0_prev_cv", 1.0), ("f_cvv_whole", 2.0)], 1.35, 1.65, "bi_cvv")
    l0.gate([("f_digits34", 2.0), ("f_digits", 1.0), ("l0_next_digits", 1.0)], 1.35, 1.65, "cand_cvv_num")
    l0.gate([("f_IA", 1.0), ("l0_prev_AK", 1.0), ("l0_next_upalnum", 1.0)], 2.35, 2.65, "out_api_key_word")
    layers.append(l0)

    # Layer 1: Trigrams + CVV output
    l1 = SparseLayerBuilder()
    l1.shift("bi_ghp", "l1_prev_bi_ghp", +1)
    l1.shift("bi_github_us", "l1_prev_bi_github_us", +1)
    l1.shift("bi_sk_dash", "l1_prev_bi_sk_dash", +1)
    l1.shift("bi_cvv", "l1_prev_bi_cvv", +1)
    l1.shift("f_sep", "l1_prev_sep", +1)
    l1.shift("bi_cvv", "l1_prev2_bi_cvv", +2)
    l1.gate([("f_us", 1.0), ("l1_prev_bi_ghp", 1.0)], 1.35, 1.65, "tri_ghp_")
    l1.gate([("f_pat", 1.0), ("l1_prev_bi_github_us", 1.0)], 1.35, 1.65, "tri_github_pat")
    l1.gate([("f_proj", 1.0), ("l1_prev_bi_sk_dash", 1.0)], 1.35, 1.65, "tri_sk_proj")
    l1.gate([("f_ant", 1.0), ("l1_prev_bi_sk_dash", 1.0)], 1.35, 1.65, "tri_sk_ant")
    l1.gate([("cand_cvv_num", 1.0), ("l1_prev_bi_cvv", 1.0)], 1.35, 1.65, "out_cvv")
    l1.gate([("cand_cvv_num", 1.0), ("l1_prev_sep", 1.0), ("l1_prev2_bi_cvv", 1.0)], 2.35, 2.65, "out_cvv")
    layers.append(l1)

    # Layer 2: Verified 4-token seeds
    l2 = SparseLayerBuilder()
    l2.shift("tri_github_pat", "l2_prev_tri_github_pat", +1)
    l2.shift("tri_sk_proj", "l2_prev_tri_sk_proj", +1)
    l2.shift("tri_sk_ant", "l2_prev_tri_sk_ant", +1)
    l2.shift("f_alnum", "l2_next_alnum", -1)
    l2.shift("f_api", "l2_next_api", -1)
    l2.gate([("tri_ghp_", 1.0), ("l2_next_alnum", 1.0)], 1.35, 1.65, "out_api_key_word")
    l2.gate([("f_us", 1.0), ("l2_prev_tri_github_pat", 1.0), ("l2_next_alnum", 1.0)], 2.35, 2.65, "out_api_key_word")
    l2.gate([("f_dash", 1.0), ("l2_prev_tri_sk_proj", 1.0), ("l2_next_alnum", 1.0)], 2.35, 2.65, "seed_sk_proj_")
    l2.gate([("f_dash", 1.0), ("l2_prev_tri_sk_ant", 1.0), ("l2_next_api", 1.0)], 2.35, 2.65, "seed_sk_ant_")
    layers.append(l2)

    # Layer 3: sk-proj- payload start + sk-ant-api detection + backward to proj/ant
    l3 = SparseLayerBuilder()
    l3.shift("seed_sk_proj_", "l3_prev_sk_proj_", +1)
    l3.shift("seed_sk_ant_", "l3_prev_sk_ant_", +1)
    l3.shift("seed_sk_proj_", "l3_next_sk_seed", -1)
    l3.shift("seed_sk_ant_", "l3_next_sk_seed", -1)
    l3.gate([("f_api", 1.0), ("l3_prev_sk_ant_", 1.0)], 1.35, 1.65, "sk_ant_api")
    l3.gate([("l3_prev_sk_proj_", 1.0), ("l3_prev_sk_ant_", 1.0)], 0.45, 0.85, "out_api_key_word")
    l3.gate([("seed_sk_proj_", 1.0), ("seed_sk_ant_", 1.0), ("l3_next_sk_seed", 1.0)], 0.45, 0.85, "out_api_key_prefix")
    layers.append(l3)

    # Layer 4: sk-ant-api03 + backward to first "-"
    l4 = SparseLayerBuilder()
    l4.shift("sk_ant_api", "l4_prev_sk_ant_api", +1)
    l4.shift("seed_sk_proj_", "l4_next2_sk_seed", -2)
    l4.shift("seed_sk_ant_", "l4_next2_sk_seed", -2)
    l4.gate([("f_digits", 1.0), ("l4_prev_sk_ant_api", 1.0)], 1.35, 1.65, "sk_ant_api03")
    l4.gate([("l4_next2_sk_seed", 1.0)], 0.45, 0.85, "out_api_key_prefix")
    layers.append(l4)

    # Layer 5: third "-" of sk-ant-api03- + backward to "sk"
    l5 = SparseLayerBuilder()
    l5.shift("sk_ant_api03", "l5_prev_sk_ant_api03", +1)
    l5.shift("l4_next2_sk_seed", "l5_next_dash_seed", -1)
    l5.gate([("f_dash", 1.0), ("l5_prev_sk_ant_api03", 1.0)], 1.35, 1.65, "sk_ant_api03_")
    l5.gate([("l5_next_dash_seed", 1.0)], 0.45, 0.85, "out_api_key_prefix")
    layers.append(l5)

    # Layer 6: first payload token of sk-ant-api03- -> out_api_key_word (tags entire word safely!)
    l6 = SparseLayerBuilder()
    l6.shift("sk_ant_api03_", "in_sk_body", +1)
    l6.gate([("in_sk_body", 1.0)], 0.45, 0.85, "out_api_key_word")
    l6.gate([("sk_ant_api03_", 1.0)], 0.45, 0.85, "out_api_key_prefix")
    layers.append(l6)

    # Export wsp.* tensors directly alongside untouched base Q8 tensors
    tensors["wsp.meta"] = np.array([NUM_SLOTS, len(layers)], dtype=np.uint32)
    tensors["wsp.lexical_mask"] = build_lexical_mask(SRC / "tokenizer.json", cfg["vocab_size"])
    for idx, layer in enumerate(layers):
        layer.export(tensors, idx)

    # Sparse classifier readout (exact direct logit deltas, 0.000000 on inactive tokens!)
    label2id = {v: int(k) for k, v in cfg["id2label"].items()}
    id_api_b = label2id["B-api_key"]
    id_api_i = label2id["I-api_key"]
    id_cvv_b = label2id["B-cvv"]
    id_cookie_b = label2id["B-http_cookie"]
    id_cookie_i = label2id["I-http_cookie"]
    id_o = label2id["O"]

    head_edges = [
        # Whole-word strong impulse (ghp_, github_pat_, AKIA -> averaged across 10..40 subwords)
        (id_api_b, SLOT["out_api_key_word"], 350.0),
        (id_api_i, SLOT["out_api_key_word"], 350.0),
        (id_cookie_b, SLOT["out_api_key_word"], -180.0),
        (id_cookie_i, SLOT["out_api_key_word"], -180.0),
        (id_o, SLOT["out_api_key_word"], -120.0),
        # Per-token impulse (sk, -, proj, ant, api03, -, and every propagated sk body token!)
        (id_api_b, SLOT["out_api_key_prefix"], 45.0),
        (id_api_i, SLOT["out_api_key_prefix"], 45.0),
        (id_cookie_b, SLOT["out_api_key_prefix"], -35.0),
        (id_cookie_i, SLOT["out_api_key_prefix"], -35.0),
        (id_o, SLOT["out_api_key_prefix"], -25.0),
        # CVV (1-token or first subword of 2-token 3-4 digit CVV)
        (id_cvv_b, SLOT["out_cvv"], 40.0),
        (id_o, SLOT["out_cvv"], -25.0),
    ]
    tensors["wsp.head_idx"] = np.array([[c, s] for (c, s, _) in head_edges], dtype=np.uint32)
    tensors["wsp.head_val"] = np.array([w for (_, _, w) in head_edges], dtype=np.float32)

    save_file(tensors, str(OUT / "model.safetensors"))
    shutil.copy(SRC / "config.json", OUT / "config.json")
    shutil.copy(SRC / "tokenizer.json", OUT / "tokenizer.json")

    new_bytes = (OUT / "model.safetensors").stat().st_size
    delta_kb = (new_bytes - base_bytes) / 1024.0
    n_circuit_edges = sum(
        len(l.shifts) + len(l.wi_raw) + len(l.wo_raw) for l in layers
    ) + len(head_edges)
    print(f"Compiled Sparse WSP model to {OUT}")
    print(f"  Base Q8 size  : {base_bytes / 1e6:.3f} MB")
    print(f"  Sparse WSP    : {new_bytes / 1e6:.3f} MB (+{delta_kb:.1f} KB total overhead!)")
    print(f"  Circuit edges : {n_circuit_edges} sparse weights across {len(layers)} layers (0 dense params added!)")


if __name__ == "__main__":
    main()
