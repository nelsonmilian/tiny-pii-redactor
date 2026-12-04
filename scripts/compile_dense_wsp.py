"""Additive Weight-Space Programming (WSP) compiler for tiny-pii-redactor.

Expands dist/model-lossless-9m (H=256, 4 heads, I=384) to (H=384, 6 heads, I=448)
with an exact mean-tracking orthogonal subspace and compiles hand-written multi-token
circuits directly into model.safetensors (zero gradient steps, zero Rust code changes):

  1. GitHub classic tokens:     ghp_<payload>              -> [API_KEY]
  2. GitHub fine-grained PATs:  github_pat_<payload>       -> [API_KEY]
  3. OpenAI project keys:       sk-proj-<payload>          -> [API_KEY]
  4. Anthropic API keys:        sk-ant-[api03-]<payload>   -> [API_KEY]
  5. AWS access key IDs:        AKIA<upper_alnum_payload>  -> [API_KEY]
  6. Contextual CVV/CVC codes:  cvv/cvc [:=] <3-4 digits>  -> [CVV]

Run the resulting directory with the UNMODIFIED ./dist/pii-redact binary.
"""
import json
import math
import re
import shutil
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file, save_file

SRC = Path("/Users/nmilian/Projects/tiny-pii-redactor/dist/model-lossless-9m")
OUT = Path("/Users/nmilian/.gemini/antigravity-cli/brain/50e24d66-4bc7-4a7a-866f-3a71fcd382e5/scratch/wsp/model-wsp")

H0, H1 = 256, 384      # 4 -> 6 attention heads (head_dim = 64 unchanged!)
I0, I1 = 384, 448      # +64 GeGLU neurons per layer for hand-compiled logic gates
HEAD_DIM = 64
HALF_DIM = 32
ROPE_THETA = 160000.0
SCALE_LN = math.sqrt(H0 / H1)

# Residual differential amplitude: (+EPS_RES, -EPS_RES) per active slot (diff = 2*EPS_RES = 0.05)
# Chosen so embeddings, Wo outputs, and classifier rows survive per-row INT8 (Q8) quantization
# with < 1% variance perturbation on the original 0..256 subspace!
EPS_RES = 0.02
W_LN_EMB = 2.0
INV_DIFF_L0 = 1.0 / (2.0 * EPS_RES)  # = 20.0 (Layer 0 attn has no attn_norm)

# Per-layer calibrated LayerNorm weights so post-norm unit slot diff (2*EPS_RES * W_LN / std_x) ~= 1.00
W_LN_ATTN = [None, 23.0, 25.0, 26.0, 26.0, 30.0, 41.0]
W_LN_MLP = [22.5, 25.0, 25.5, 26.0, 26.0, 32.0, 60.0]
W_LN_FINAL = 35.0

# 64 balanced differential slots inside dims 256..383: slot s uses (H0 + 2*s, H0 + 2*s + 1)
SLOTS = [
    # Static lexical embeddings (written in embeddings, never overwritten)
    "const1",          # 0: always 1.0 (threshold rail + RoPE shift head Q/K driver)
    "f_gh",            # 1: "gh"
    "f_p",             # 2: "p"
    "f_us",            # 3: "_"
    "f_github",        # 4: "github" (case-insensitive)
    "f_pat",           # 5: "pat"
    "f_sk",            # 6: "sk"
    "f_dash",          # 7: "-"
    "f_proj",          # 8: "proj"
    "f_ant",           # 9: "ant"
    "f_api",           # 10: starts with "api" (e.g. "api")
    "f_03",            # 11: pure digits (e.g. "03" in sk-ant-api03-)
    "f_AK",            # 12: "AK"
    "f_IA",            # 13: "IA"
    "f_cv",            # 14: "cv" / "CV"
    "f_v_or_c",        # 15: "v" / "c" / "V" / "C"
    "f_cvv_whole",     # 16: "cvv" / "cvc" / "cvv2" / "csc"
    "f_digits34",      # 17: pure 3 or 4 ASCII digits
    "f_colon",         # 18: ":" / "=" / "#"
    "f_alnum",         # 19: purely [A-Za-z0-9]
    "f_upper_alnum",   # 20: purely [A-Z0-9]
    # Layer 0 shifted & bigram scratch slots
    "l0_prev_gh",      # 21
    "l0_prev_github",  # 22
    "l0_prev_sk",      # 23
    "l0_prev_AK",      # 24
    "l0_prev_cv",      # 25
    "l0_next_upalnum", # 26
    "bi_ghp",          # 27: p preceded by gh
    "bi_github_us",    # 28: _ preceded by github
    "bi_sk_dash",      # 29: - preceded by sk
    "bi_cvv",          # 30: cvv/cvc end token
    "l0_next_digits",  # 31: next token is pure digits (for multi-token CVV like 7+39, 8+472)
    # Layer 1 shifted & trigram slots
    "l1_prev_bi_ghp",       # 32
    "l1_prev_bi_github_us", # 33
    "l1_prev_bi_sk_dash",   # 34
    "l1_prev_bi_cvv",       # 35
    "l1_prev_colon",        # 36
    "l1_prev2_bi_cvv",      # 37
    "tri_ghp_",             # 38: _ in ghp_
    "tri_github_pat",       # 39: pat in github_pat
    "tri_sk_proj",          # 40: proj in sk-proj
    "tri_sk_ant",           # 41: ant in sk-ant
    "out_cvv",              # 42: FINAL CVV output rail!
    # Layer 2 shifted & verified 4-token seeds
    "l2_prev_tri_github_pat", # 43
    "l2_prev_tri_sk_proj",    # 44
    "l2_prev_tri_sk_ant",     # 45
    "l2_next_alnum",          # 46
    "l2_next_api",            # 47: next token starts with "api" (prevents sk-ant-notes FP!)
    "cand_cvv_num",           # 48: f_digits34 OR (f_03 AND next_digits)
    "seed_sk_proj_",          # 49: second - in sk-proj-<payload>
    "seed_sk_ant_",           # 50: second - in sk-ant-api...
    # Layer 3..5 propagation for sk-proj- / sk-ant-[api03-]<payload>
    "l3_prev_sk_proj_",       # 51: first payload token of sk-proj-<payload>
    "l3_prev_sk_ant_",        # 52: first token after sk-ant- (payload or "api")
    "l3_next_sk_seed",        # 53: "proj" or "ant" (1 left of second -)
    "sk_ant_api",             # 54: "api" in sk-ant-api...
    "l4_prev_sk_ant_api",     # 55: "03" (or "-") after sk-ant-api
    "l4_next2_sk_seed",       # 56: first "-" in sk-proj- / sk-ant- (2 left of second -)
    "sk_ant_api03",           # 57: "03" in sk-ant-api03-
    "l5_prev_sk_ant_api03",   # 58: third "-" in sk-ant-api03-
    "l5_next_dash_seed",      # 59: "sk" (1 left of first "-")
    "sk_ant_api03_",          # 60: third "-" verified before payload
    "l6_prev_sk_ant_api03_",  # 61: first payload token of sk-ant-api03-<payload>
    # Final output rails
    "out_api_key_word",       # 62: strong impulse for whole-word/payload-start [API_KEY]
    "out_api_key_prefix",     # 63: moderate impulse for sk / - / proj / ant / api03 tokens
]
assert len(SLOTS) == 64
SLOT = {name: i for i, name in enumerate(SLOTS)}


def pos_dim(name):
    return H0 + 2 * SLOT[name]


def neg_dim(name):
    return H0 + 2 * SLOT[name] + 1


def read_slot(vec_row, name, coeff):
    """Read differential slot `name` into linear input row `vec_row`."""
    vec_row[pos_dim(name)] += coeff
    vec_row[neg_dim(name)] -= coeff


def write_slot(mat_col, name, coeff):
    """Write differential slot `name` into linear output column `mat_col` (zero-mean balanced!)."""
    mat_col[pos_dim(name)] += coeff * EPS_RES
    mat_col[neg_dim(name)] -= coeff * EPS_RES


def build_lexical_flags(tokenizer_json_path, vocab_size):
    """Return [vocab_size, 64] binary flag table computed purely from tokenizer vocabulary strings."""
    tj = json.loads(Path(tokenizer_json_path).read_text())
    vocab = tj["model"]["vocab"]
    flags = np.zeros((vocab_size, 64), dtype=np.float32)
    flags[:, SLOT["const1"]] = 1.0

    re_digits34 = re.compile(r"^[0-9]{3,4}$")
    re_digits_any = re.compile(r"^[0-9]+$")
    re_alnum = re.compile(r"^[A-Za-z0-9]+$")
    re_upper_alnum = re.compile(r"^[A-Z0-9]+$")

    for tok_str, tid in vocab.items():
        low = tok_str.lower()
        if tok_str == "gh":
            flags[tid, SLOT["f_gh"]] = 1.0
        if tok_str == "p":
            flags[tid, SLOT["f_p"]] = 1.0
        if tok_str == "_":
            flags[tid, SLOT["f_us"]] = 1.0
        if low == "github":
            flags[tid, SLOT["f_github"]] = 1.0
        if low == "pat":
            flags[tid, SLOT["f_pat"]] = 1.0
        if tok_str == "sk":
            flags[tid, SLOT["f_sk"]] = 1.0
        if tok_str == "-":
            flags[tid, SLOT["f_dash"]] = 1.0
        if tok_str == "proj":
            flags[tid, SLOT["f_proj"]] = 1.0
        if tok_str == "ant":
            flags[tid, SLOT["f_ant"]] = 1.0
        if low.startswith("api"):
            flags[tid, SLOT["f_api"]] = 1.0
        if re_digits_any.match(tok_str):
            flags[tid, SLOT["f_03"]] = 1.0
        if tok_str == "AK":
            flags[tid, SLOT["f_AK"]] = 1.0
        if tok_str == "IA":
            flags[tid, SLOT["f_IA"]] = 1.0
        if low == "cv":
            flags[tid, SLOT["f_cv"]] = 1.0
        if low in ("v", "c"):
            flags[tid, SLOT["f_v_or_c"]] = 1.0
        if low in ("cvv", "cvc", "cvv2", "csc"):
            flags[tid, SLOT["f_cvv_whole"]] = 1.0
        if re_digits34.match(tok_str):
            flags[tid, SLOT["f_digits34"]] = 1.0
        if tok_str in (":", "=", "#", "Ġ"):
            flags[tid, SLOT["f_colon"]] = 1.0
        if re_alnum.match(tok_str):
            flags[tid, SLOT["f_alnum"]] = 1.0
        if re_upper_alnum.match(tok_str):
            flags[tid, SLOT["f_upper_alnum"]] = 1.0

    return flags


def program_rope_shift_head(wqkv, wo, head_idx, delta, copy_pairs, input_read_scale, qk_alpha=18.0):
    """Program attention head `head_idx` (4 or 5) to attend strictly to `j = p - delta`
    using a signed-RoPE kernel:
        F(d) = sum_{i=0..15} p_i * cos(d * inv_freq[i]) - baseline * cos(d * inv_freq[31])
    where F(0) = +0.0884 > 0 and F(d) <= -0.0883 < 0 for EVERY d in [1, 2048].
    Because non-target scores are strictly negative, this shift head is 100% invariant
    to arbitrary per-token LayerNorm scaling!
    """
    h_off = head_idx * HEAD_DIM
    inv_freq = 1.0 / (ROPE_THETA ** (2.0 * np.arange(HALF_DIM) / HEAD_DIM))

    # Build signed frequency weights p[0..15] > 0 and p[31] < 0
    p_pos = inv_freq[:16]
    p_pos = p_pos / p_pos.sum()
    baseline = 0.9116  # puts F(0) = +0.0884, max_{d=1..2048} F(d) = -0.0883

    q_base = 0 * H1 + h_off
    k_base = 1 * H1 + h_off
    v_base = 2 * H1 + h_off

    # Positive frequencies i = 0..15
    for i in range(16):
        a = qk_alpha * math.sqrt(float(p_pos[i])) * input_read_scale
        read_slot(wqkv[q_base + i], "const1", a)
        read_slot(wqkv[k_base + i], "const1", a * float(np.cos(delta * inv_freq[i])))
        read_slot(wqkv[k_base + i + HALF_DIM], "const1", a * float(np.sin(delta * inv_freq[i])))

    # Negative baseline on slowest frequency i = 31 (opposite sign on K!)
    a_neg = qk_alpha * math.sqrt(baseline) * input_read_scale
    read_slot(wqkv[q_base + 31], "const1", a_neg)
    read_slot(wqkv[k_base + 31], "const1", -a_neg * float(np.cos(delta * inv_freq[31])))
    read_slot(wqkv[k_base + 31 + HALF_DIM], "const1", -a_neg * float(np.sin(delta * inv_freq[31])))

    # Copy each (src_slot, dst_slot) through its own channel in V (head_dim=64 gives 64 channels!)
    assert len(copy_pairs) <= HEAD_DIM
    for ch, (src_slot, dst_slot, gain) in enumerate(copy_pairs):
        read_slot(wqkv[v_base + ch], src_slot, input_read_scale)
        write_slot(wo[:, h_off + ch], dst_slot, gain)


class MlpProgrammer:
    """Allocates GeGLU neurons in indices I0..I1-1 of a layer's MLP for exact boolean gates."""

    def __init__(self, wi, wo):
        self.wi = wi
        self.wo = wo
        self.next_n = I0

    def add_clamped_gate(self, terms, thresh_lo, thresh_hi, dst_slot, out_scale=1.0, k_sharp=16.0):
        """Implements a bounded binary logic gate using 2 GeGLU neurons:
            out = (gelu(K*(sum(terms) - thresh_lo*c)) - gelu(K*(sum(terms) - thresh_hi*c))) * c
        normalized so True outputs ~out_scale and False outputs ~0.000.
        """
        n1 = self.next_n
        n2 = self.next_n + 1
        assert n2 < I1, f"Out of MLP neurons ({n2} >= {I1})"
        self.next_n += 2

        width = thresh_hi - thresh_lo
        # After calibrated mlp_norm, differential amplitude of a unit slot is ~1.00.
        # With gate = d_c (~1.00), (gelu(K*(u-lo)) - gelu(K*(u-hi))) * d_c ~= K * width * d_c^2.
        norm_div = k_sharp * width * (1.00 ** 2)
        wo_gain = out_scale / norm_div

        # Neuron 1: +gelu(K * (sum - thresh_lo * c)) * c
        for slot_name, w in terms:
            read_slot(self.wi[n1], slot_name, k_sharp * w)
        read_slot(self.wi[n1], "const1", -k_sharp * thresh_lo)
        read_slot(self.wi[I1 + n1], "const1", 1.0)
        write_slot(self.wo[:, n1], dst_slot, wo_gain)

        # Neuron 2: -gelu(K * (sum - thresh_hi * c)) * c
        for slot_name, w in terms:
            read_slot(self.wi[n2], slot_name, k_sharp * w)
        read_slot(self.wi[n2], "const1", -k_sharp * thresh_hi)
        read_slot(self.wi[I1 + n2], "const1", -1.0)
        write_slot(self.wo[:, n2], dst_slot, wo_gain)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((SRC / "config.json").read_text())
    raw = load_file(str(SRC / "model.safetensors"))

    def dequant(prefix):
        if prefix in raw:
            return raw[prefix].astype(np.float32)
        q = raw[prefix + ".q8"].astype(np.float32)
        s = raw[prefix + ".scale"].astype(np.float32).reshape(-1, 1)
        return (q - 128.0) * s

    def expand_ln(w0, w_new_val):
        w = np.zeros(H1, dtype=np.float32)
        w[:H0] = w0 * SCALE_LN
        w[H0:] = w_new_val
        return w

    def expand_wo_mean_track(w0, in_new):
        in0 = w0.shape[1]
        w = np.zeros((H1, in_new), dtype=np.float32)
        w[:H0, :in0] = w0
        w[H0:, :in0] = w0.mean(axis=0, keepdims=True)
        return w

    out_t = {}

    # 1. Embeddings + exact post-emb-norm mean tracking + balanced lexical WSP flags
    emb0 = dequant("embeddings.tok_embeddings.weight")
    ln0_w = dequant("embeddings.norm.weight")
    mu0 = emb0.mean(axis=1, keepdims=True)
    var0 = ((emb0 - mu0) ** 2).mean(axis=1, keepdims=True)
    std0 = np.sqrt(var0 + cfg["norm_eps"])
    post0 = ((emb0 - mu0) / std0) * ln0_w[None, :]
    post0_mean = post0.mean(axis=1, keepdims=True)

    target = post0_mean * (SCALE_LN * std0) / W_LN_EMB
    delta_mu = (H1 / H0) * target

    emb1 = np.zeros((emb0.shape[0], H1), dtype=np.float32)
    emb1[:, :H0] = emb0
    emb1[:, H0:] = mu0 + delta_mu

    # Inject balanced lexical WSP flags so AFTER embeddings.norm (with W_LN_EMB=200),
    # each active flag has amplitude (+EPS_RES, -EPS_RES) in the residual stream!
    flags = build_lexical_flags(SRC / "tokenizer.json", emb0.shape[0])
    # Post-norm value of (+a, -a) is (+a / (SCALE_LN * std0) * W_LN_EMB) == +EPS_RES
    # => a = EPS_RES * SCALE_LN * std0 / W_LN_EMB  (exact per token!)
    a_scale = (EPS_RES * SCALE_LN * std0 / W_LN_EMB)  # [V, 1]
    for s_idx in range(64):
        col_flags = flags[:, s_idx : s_idx + 1]
        if col_flags.any():
            emb1[:, H0 + 2 * s_idx : H0 + 2 * s_idx + 1] += col_flags * a_scale
            emb1[:, H0 + 2 * s_idx + 1 : H0 + 2 * s_idx + 2] -= col_flags * a_scale

    out_t["embeddings.tok_embeddings.weight"] = emb1
    out_t["embeddings.norm.weight"] = expand_ln(ln0_w, W_LN_EMB)

    # 2. Expand all 7 layers first, then program WSP circuits layer by layer
    layers = []
    for l in range(cfg["num_hidden_layers"]):
        p = f"layers.{l}"
        if l > 0:
            out_t[f"{p}.attn_norm.weight"] = expand_ln(dequant(f"{p}.attn_norm.weight"), W_LN_ATTN[l])
        wqkv0 = dequant(f"{p}.attn.Wqkv.weight")
        wqkv1 = np.zeros((3 * H1, H1), dtype=np.float32)
        for blk in range(3):
            wqkv1[blk * H1 : blk * H1 + H0, :H0] = wqkv0[blk * H0 : (blk + 1) * H0, :]
        wo_attn = expand_wo_mean_track(dequant(f"{p}.attn.Wo.weight"), H1)

        out_t[f"{p}.mlp_norm.weight"] = expand_ln(dequant(f"{p}.mlp_norm.weight"), W_LN_MLP[l])
        wi0 = dequant(f"{p}.mlp.Wi.weight")
        wi1 = np.zeros((2 * I1, H1), dtype=np.float32)
        wi1[:I0, :H0] = wi0[:I0, :]
        wi1[I1 : I1 + I0, :H0] = wi0[I0:, :]
        wo_mlp = expand_wo_mean_track(dequant(f"{p}.mlp.Wo.weight"), I1)

        layers.append((wqkv1, wo_attn, wi1, wo_mlp))

    # --- PROGRAM LAYER 0: Bigram shifts + AKIA / CVV cue ---
    wqkv, wo_a, wi, wo_m = layers[0]
    program_rope_shift_head(
        wqkv, wo_a, head_idx=4, delta=+1, input_read_scale=INV_DIFF_L0,
        copy_pairs=[
            ("f_gh", "l0_prev_gh", 1.0),
            ("f_github", "l0_prev_github", 1.0),
            ("f_sk", "l0_prev_sk", 1.0),
            ("f_AK", "l0_prev_AK", 1.0),
            ("f_cv", "l0_prev_cv", 1.0),
        ],
    )
    program_rope_shift_head(
        wqkv, wo_a, head_idx=5, delta=-1, input_read_scale=INV_DIFF_L0,
        copy_pairs=[
            ("f_upper_alnum", "l0_next_upalnum", 1.0),
            ("f_03", "l0_next_digits", 1.0),
        ],
    )
    mlp0 = MlpProgrammer(wi, wo_m)
    mlp0.add_clamped_gate([("f_p", 1.0), ("l0_prev_gh", 1.0)], 1.35, 1.65, "bi_ghp")
    mlp0.add_clamped_gate([("f_us", 1.0), ("l0_prev_github", 1.0)], 1.35, 1.65, "bi_github_us")
    mlp0.add_clamped_gate([("f_dash", 1.0), ("l0_prev_sk", 1.0)], 1.35, 1.65, "bi_sk_dash")
    # bi_cvv = (f_v_or_c AND prev_cv) OR f_cvv_whole
    mlp0.add_clamped_gate([("f_v_or_c", 1.0), ("l0_prev_cv", 1.0), ("f_cvv_whole", 2.0)], 1.35, 1.65, "bi_cvv")
    # cand_cvv_num = f_digits34 OR (f_03 AND next_digits) — catches single-token (412) & split-token (7+39, 8+472) CVVs!
    mlp0.add_clamped_gate([("f_digits34", 2.0), ("f_03", 1.0), ("l0_next_digits", 1.0)], 1.35, 1.65, "cand_cvv_num")
    # AKIA: f_IA AND prev_AK AND next_upper_alnum -> directly drives out_api_key_word!
    mlp0.add_clamped_gate([("f_IA", 1.0), ("l0_prev_AK", 1.0), ("l0_next_upalnum", 1.0)], 2.35, 2.65, "out_api_key_word")

    # --- PROGRAM LAYER 1: Trigram prefixes + CVV digit trigger ---
    # After calibrated attn_norm, differential unit signal is ~1.0, so input_read_scale=1.0
    wqkv, wo_a, wi, wo_m = layers[1]
    program_rope_shift_head(
        wqkv, wo_a, head_idx=4, delta=+1, input_read_scale=1.0,
        copy_pairs=[
            ("bi_ghp", "l1_prev_bi_ghp", 1.0),
            ("bi_github_us", "l1_prev_bi_github_us", 1.0),
            ("bi_sk_dash", "l1_prev_bi_sk_dash", 1.0),
            ("bi_cvv", "l1_prev_bi_cvv", 1.0),
            ("f_colon", "l1_prev_colon", 1.0),
        ],
    )
    program_rope_shift_head(
        wqkv, wo_a, head_idx=5, delta=+2, input_read_scale=1.0,
        copy_pairs=[
            ("bi_cvv", "l1_prev2_bi_cvv", 1.0),
        ],
    )
    mlp1 = MlpProgrammer(wi, wo_m)
    mlp1.add_clamped_gate([("f_us", 1.0), ("l1_prev_bi_ghp", 1.0)], 1.35, 1.65, "tri_ghp_")
    mlp1.add_clamped_gate([("f_pat", 1.0), ("l1_prev_bi_github_us", 1.0)], 1.35, 1.65, "tri_github_pat")
    mlp1.add_clamped_gate([("f_proj", 1.0), ("l1_prev_bi_sk_dash", 1.0)], 1.35, 1.65, "tri_sk_proj")
    mlp1.add_clamped_gate([("f_ant", 1.0), ("l1_prev_bi_sk_dash", 1.0)], 1.35, 1.65, "tri_sk_ant")
    # CVV: cand_cvv_num AND prev1(bi_cvv)  OR  cand_cvv_num AND prev1(colon/space) AND prev2(bi_cvv)
    mlp1.add_clamped_gate([("cand_cvv_num", 1.0), ("l1_prev_bi_cvv", 1.0)], 1.35, 1.65, "out_cvv")
    mlp1.add_clamped_gate([("cand_cvv_num", 1.0), ("l1_prev_colon", 1.0), ("l1_prev2_bi_cvv", 1.0)], 2.35, 2.65, "out_cvv")

    # --- PROGRAM LAYER 2: Verified 4-token secret seeds (requiring trailing payload!) ---
    wqkv, wo_a, wi, wo_m = layers[2]
    program_rope_shift_head(
        wqkv, wo_a, head_idx=4, delta=+1, input_read_scale=1.0,
        copy_pairs=[
            ("tri_github_pat", "l2_prev_tri_github_pat", 1.0),
            ("tri_sk_proj", "l2_prev_tri_sk_proj", 1.0),
            ("tri_sk_ant", "l2_prev_tri_sk_ant", 1.0),
        ],
    )
    program_rope_shift_head(
        wqkv, wo_a, head_idx=5, delta=-1, input_read_scale=1.0,
        copy_pairs=[
            ("f_alnum", "l2_next_alnum", 1.0),
            ("f_api", "l2_next_api", 1.0),
        ],
    )
    mlp2 = MlpProgrammer(wi, wo_m)
    mlp2.add_clamped_gate([("tri_ghp_", 1.0), ("l2_next_alnum", 1.0)], 1.35, 1.65, "out_api_key_word")
    mlp2.add_clamped_gate([("f_us", 1.0), ("l2_prev_tri_github_pat", 1.0), ("l2_next_alnum", 1.0)], 2.35, 2.65, "out_api_key_word")
    mlp2.add_clamped_gate([("f_dash", 1.0), ("l2_prev_tri_sk_proj", 1.0), ("l2_next_alnum", 1.0)], 2.35, 2.65, "seed_sk_proj_")
    # Require sk-ant-api... so English phrases like "sk-ant-notes" never false-positive!
    mlp2.add_clamped_gate([("f_dash", 1.0), ("l2_prev_tri_sk_ant", 1.0), ("l2_next_api", 1.0)], 2.35, 2.65, "seed_sk_ant_")

    # --- PROGRAM LAYER 3: Forward to payload / "api", backward to "proj"/"ant" ---
    wqkv, wo_a, wi, wo_m = layers[3]
    program_rope_shift_head(
        wqkv, wo_a, head_idx=4, delta=+1, input_read_scale=1.0,
        copy_pairs=[
            ("seed_sk_proj_", "l3_prev_sk_proj_", 1.0),
            ("seed_sk_ant_", "l3_prev_sk_ant_", 1.0),
        ],
    )
    program_rope_shift_head(
        wqkv, wo_a, head_idx=5, delta=-1, input_read_scale=1.0,
        copy_pairs=[
            ("seed_sk_proj_", "l3_next_sk_seed", 1.0),
            ("seed_sk_ant_", "l3_next_sk_seed", 1.0),
        ],
    )
    mlp3 = MlpProgrammer(wi, wo_m)
    # sk-ant-api... detection on "api" token
    mlp3.add_clamped_gate([("f_api", 1.0), ("l3_prev_sk_ant_", 1.0)], 1.35, 1.65, "sk_ant_api")
    # Whole-word impulses (first payload tok of sk-proj- and "api" word of sk-ant-api03-)
    mlp3.add_clamped_gate([("l3_prev_sk_proj_", 1.0), ("l3_prev_sk_ant_", 1.0)], 0.45, 0.85, "out_api_key_word")
    # Prefix impulses (second "-" of sk-proj-/sk-ant-, plus "proj"/"ant")
    mlp3.add_clamped_gate([("seed_sk_proj_", 1.0), ("seed_sk_ant_", 1.0), ("l3_next_sk_seed", 1.0)], 0.45, 0.85, "out_api_key_prefix")

    # --- PROGRAM LAYER 4: Handle sk-ant-api03- & propagate back to first "-" ---
    wqkv, wo_a, wi, wo_m = layers[4]
    program_rope_shift_head(
        wqkv, wo_a, head_idx=4, delta=+1, input_read_scale=1.0,
        copy_pairs=[
            ("sk_ant_api", "l4_prev_sk_ant_api", 1.0),
        ],
    )
    program_rope_shift_head(
        wqkv, wo_a, head_idx=5, delta=-2, input_read_scale=1.0,
        copy_pairs=[
            ("seed_sk_proj_", "l4_next2_sk_seed", 1.0),
            ("seed_sk_ant_", "l4_next2_sk_seed", 1.0),
        ],
    )
    mlp4 = MlpProgrammer(wi, wo_m)
    mlp4.add_clamped_gate([("f_03", 1.0), ("l4_prev_sk_ant_api", 1.0)], 1.35, 1.65, "sk_ant_api03")
    mlp4.add_clamped_gate([("l4_next2_sk_seed", 1.0)], 0.45, 0.85, "out_api_key_prefix")

    # --- PROGRAM LAYER 5: Third "-" of sk-ant-api03- & propagate back to "sk" ---
    wqkv, wo_a, wi, wo_m = layers[5]
    program_rope_shift_head(
        wqkv, wo_a, head_idx=4, delta=+1, input_read_scale=1.0,
        copy_pairs=[
            ("sk_ant_api03", "l5_prev_sk_ant_api03", 1.0),
        ],
    )
    program_rope_shift_head(
        wqkv, wo_a, head_idx=5, delta=-1, input_read_scale=1.0,
        copy_pairs=[
            ("l4_next2_sk_seed", "l5_next_dash_seed", 1.0),
        ],
    )
    mlp5 = MlpProgrammer(wi, wo_m)
    mlp5.add_clamped_gate([("f_dash", 1.0), ("l5_prev_sk_ant_api03", 1.0)], 1.35, 1.65, "sk_ant_api03_")
    mlp5.add_clamped_gate([("l5_next_dash_seed", 1.0)], 0.45, 0.85, "out_api_key_prefix")

    # --- PROGRAM LAYER 6: Forward from third "-" of sk-ant-api03- to first payload token ---
    wqkv, wo_a, wi, wo_m = layers[6]
    program_rope_shift_head(
        wqkv, wo_a, head_idx=4, delta=+1, input_read_scale=1.0,
        copy_pairs=[
            ("sk_ant_api03_", "l6_prev_sk_ant_api03_", 1.0),
        ],
    )
    mlp6 = MlpProgrammer(wi, wo_m)
    mlp6.add_clamped_gate([("l6_prev_sk_ant_api03_", 1.0)], 0.45, 0.85, "out_api_key_word")
    mlp6.add_clamped_gate([("sk_ant_api03_", 1.0)], 0.45, 0.85, "out_api_key_prefix")

    # Save all 7 layers into out_t
    for l, (wqkv, wo_a, wi, wo_m) in enumerate(layers):
        p = f"layers.{l}"
        out_t[f"{p}.attn.Wqkv.weight"] = wqkv
        out_t[f"{p}.attn.Wo.weight"] = wo_a
        out_t[f"{p}.mlp.Wi.weight"] = wi
        out_t[f"{p}.mlp.Wo.weight"] = wo_m

    # 3. final_norm -> head_dense -> gelu_erf -> head_norm -> classifier
    out_t["final_norm.weight"] = expand_ln(dequant("final_norm.weight"), W_LN_FINAL)

    # Because head_dense is followed by asymmetric gelu_erf BEFORE head_norm, mean-tracking puts
    # new dims at gelu(0)=0 instead of E[gelu(d0)]>0. Instead, copy 122 rows from head_dense[:H0]
    # into H0+6..H1 so the post-gelu mean and variance match the original 256 dims to ~5.6x tighter error!
    hd0 = dequant("head_dense.weight")
    head_dense = np.zeros((H1, H1), dtype=np.float32)
    head_dense[:H0, :H0] = hd0
    head_dense[H0 + 6 : H1, :H0] = hd0[::2][: H1 - (H0 + 6)]
    # Dims H0..H0+5 stay 0.0 on :H0 for our 3 differential WSP output pairs:
    # (H0+0, H0+1) for out_api_key_word, (H0+2, H0+3) for out_api_key_prefix, (H0+4, H0+5) for out_cvv.
    # Because head_norm subtracts the same mean from both dims in each pair,
    # classifier[c, H0+2k] = +W and classifier[c, H0+2k+1] = -W cancels head_norm's mean IDENTICALLY!
    read_slot(head_dense[H0 + 0], "out_api_key_word", 0.15)
    read_slot(head_dense[H0 + 2], "out_api_key_prefix", 0.15)
    read_slot(head_dense[H0 + 4], "out_cvv", 0.15)
    out_t["head_dense.weight"] = head_dense

    hn0 = dequant("head_norm.weight")
    head_norm_w = np.zeros(H1, dtype=np.float32)
    head_norm_w[:H0] = hn0 * math.sqrt((H1 - 6) / H1)
    # Put output gain into 1D FP32 head_norm.weight so 2D classifier.weight stays in [-0.11, +0.11],
    # matching original classifier row scale (<=0.125) for lossless per-row Q8 quantization!
    head_norm_w[H0 + 0 : H0 + 2] = 44000.0
    head_norm_w[H0 + 2 : H0 + 4] = 6000.0
    head_norm_w[H0 + 4 : H0 + 6] = 5200.0
    out_t["head_norm.weight"] = head_norm_w

    # Wire into classifier.weight!
    label2id = {v: int(k) for k, v in cfg["id2label"].items()}
    id_api_b = label2id["B-api_key"]
    id_api_i = label2id["I-api_key"]
    id_cvv_b = label2id["B-cvv"]
    id_cookie_b = label2id["B-http_cookie"]
    id_cookie_i = label2id["I-http_cookie"]
    id_o = label2id["O"]

    cls_w0 = dequant("classifier.weight")
    cls_w1 = np.zeros((cls_w0.shape[0], H1), dtype=np.float32)
    cls_w1[:, :H0] = cls_w0

    def wire_cls(cls_id, pair_idx, w):
        cls_w1[cls_id, H0 + 2 * pair_idx] += w
        cls_w1[cls_id, H0 + 2 * pair_idx + 1] -= w

    # All classifier WSP weights stay within [-0.10, +0.10] (no Q8 dynamic-range inflation!).
    # Pair 0 (out_api_key_word, head_norm=44000): effective gain = 4400
    wire_cls(id_api_b, 0, 0.10)
    wire_cls(id_api_i, 0, 0.10)
    wire_cls(id_cookie_b, 0, -0.055)
    wire_cls(id_cookie_i, 0, -0.055)
    wire_cls(id_o, 0, -0.036)

    # Pair 1 (out_api_key_prefix, head_norm=6000): effective gain = 600
    wire_cls(id_api_b, 1, 0.10)
    wire_cls(id_api_i, 1, 0.10)
    wire_cls(id_cookie_b, 1, -0.083)
    wire_cls(id_cookie_i, 1, -0.083)
    wire_cls(id_o, 1, -0.050)

    # Pair 2 (out_cvv, head_norm=5200): effective gain = 520 (works for 1-token & 2-token CVVs!)
    wire_cls(id_cvv_b, 2, 0.10)
    wire_cls(id_o, 2, -0.067)

    out_t["classifier.weight"] = cls_w1
    out_t["classifier.bias"] = dequant("classifier.bias")

    cfg_new = dict(cfg)
    cfg_new["hidden_size"] = H1
    cfg_new["num_attention_heads"] = 6
    cfg_new["intermediate_size"] = I1
    cfg_new.pop("quantization", None)
    (OUT / "config.json").write_text(json.dumps(cfg_new, indent=2))
    shutil.copy(SRC / "tokenizer.json", OUT / "tokenizer.json")
    save_file(out_t, str(OUT / "model.safetensors"))

    n_params = sum(v.size for v in out_t.values())
    print(f"Compiled WSP model to {OUT}")
    print(f"  Total params: {n_params/1e6:.2f}M (was 9.06M), file: {(OUT/'model.safetensors').stat().st_size/1e6:.2f} MB (FP32)")


if __name__ == "__main__":
    main()
