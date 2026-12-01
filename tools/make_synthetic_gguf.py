#!/usr/bin/env python3
"""Build a tiny synthetic hy_v4 GGUF for loader and parity testing.

Uses toy dimensions (NOT Hy4's real 770B-scale shape) but the REAL
tensor naming confirmed in docs/ARCHITECTURE.md S3 and the REAL metadata
keys Strata's vendored gguf-py writer exposes for MODEL_ARCH.HY_V4. The
goal is to exercise hy4_gguf.c's parser against a structurally correct
hy_v4 file without downloading/converting 200GB+ of real weights.

Needs the hy_v4-aware gguf-py from Strata's vendored llama.cpp
(https://github.com/Niko1221/Strata, third_party/llama.cpp/gguf-py):
    LLAMA_CPP_DIR=/path/to/Strata/third_party/llama.cpp \
        python3 tools/make_synthetic_gguf.py tests/data/synthetic-hy4.gguf

This does NOT produce a file this engine's hy4_shape would accept for
real inference - dimensions are toy-sized (n_layer=3, n_embd=64, etc.)
purely to keep the file small and fast to generate/parse. It exists
only to validate hy4_gguf.c's GGUF v3 parsing (header/KV directory/
tensor directory/offset resolution), not any model math.
"""
import sys
import os

GGUF_PY = os.path.join(os.environ.get("LLAMA_CPP_DIR", "third_party/llama.cpp"), "gguf-py")
if os.path.isdir(GGUF_PY) and GGUF_PY not in sys.path:
    sys.path.insert(0, GGUF_PY)

import numpy as np
import gguf

# Toy dimensions - small enough to generate/parse in milliseconds, but
# structurally following every shape relationship documented in
# docs/ARCHITECTURE.md S1 (e.g. qk_head_dim = qk_nope_head_dim +
# qk_rope_head_dim, kv_a output width = kv_lora_rank + qk_rope_head_dim).
N_LAYER = 3            # layer 0 dense, layers 1-2 sparse MoE
N_EMBD = 64
N_FF_DENSE = 128
N_FF_EXP = 32
N_EXPERT = 8
N_EXPERT_USED = 2
N_EXPERT_SHARED = 1
N_HEAD = 4
QK_NOPE = 12
QK_ROPE = 4
QK_HEAD_DIM = QK_NOPE + QK_ROPE       # 16
V_HEAD_DIM = 20   # deliberately != KV_LORA_RANK, so a wk_b/wv_b dim-order bug would surface as a shape mismatch
Q_LORA_RANK = 24
KV_LORA_RANK = 16
HC_MULT = 2
INDEXER_N_HEAD = 2
INDEXER_HEAD_DIM = 8
INDEXER_TOPK = 4
VOCAB = 100
N_CTX_TRAIN = 4096
ROPE_THETA = 10000000.0
RMS_EPS = 1e-5
HC_EPS = 1e-6
HC_MAGNITUDE = 2.0
SWIGLU_LIMIT = 10.0
ROUTED_SCALING = 2.827

# indexer_types: layer 0 full (first layer must own one), rest shared -
# mirrors the real model's "layer 0,1 full then every 4th" pattern at a
# scale small enough that a single "full" layer is enough to exercise
# both the full-tensor-present and shared-tensor-absent code paths.
INDEXER_FULL = [True, False, False]


def rnd(*shape):
    return np.random.default_rng(42).standard_normal(shape).astype(np.float32)


def main():
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} OUTPUT.gguf", file=sys.stderr)
        return 2
    out_path = sys.argv[1]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    writer = gguf.GGUFWriter(out_path, "hy_v4")

    # --- required general/tokenizer metadata ---
    writer.add_architecture()
    writer.add_name("hy4-synthetic-test")
    writer.add_vocab_size(VOCAB)
    writer.add_context_length(N_CTX_TRAIN)
    writer.add_embedding_length(N_EMBD)
    writer.add_block_count(N_LAYER)
    writer.add_feed_forward_length(N_FF_DENSE)
    writer.add_head_count(N_HEAD)
    writer.add_layer_norm_rms_eps(RMS_EPS)
    writer.add_rope_freq_base(ROPE_THETA)

    # --- MLA ---
    writer.add_key_length_mla(QK_HEAD_DIM)
    writer.add_value_length_mla(V_HEAD_DIM)
    writer.add_q_lora_rank(Q_LORA_RANK)
    writer.add_kv_lora_rank(KV_LORA_RANK)
    writer.add_rope_dimension_count(QK_ROPE)

    # --- MoE ---
    writer.add_expert_count(N_EXPERT)
    writer.add_expert_used_count(N_EXPERT_USED)
    writer.add_expert_shared_count(N_EXPERT_SHARED)
    writer.add_expert_feed_forward_length(N_FF_EXP)
    writer.add_expert_weights_scale(ROUTED_SCALING)
    writer.add_expert_weights_norm(True)
    writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    writer.add_leading_dense_block_count(1)  # layer 0 only

    # --- iHC ---
    writer.add_hyper_connection_count(HC_MULT)
    writer.add_hyper_connection_epsilon(HC_EPS)
    writer.add_hyper_connection_magnitude(HC_MAGNITUDE)

    # --- DSA indexer ---
    writer.add_indexer_head_count(INDEXER_N_HEAD)
    writer.add_indexer_key_length(INDEXER_HEAD_DIM)
    writer.add_indexer_top_k(INDEXER_TOPK)
    writer.add_indexer_types(INDEXER_FULL)

    # --- swiglu clamp (routed experts only, per docs/ARCHITECTURE.md S2.6) ---
    writer.add_swiglu_clamp_exp([SWIGLU_LIMIT] * N_LAYER)

    # --- global tensors ---
    writer.add_tensor("token_embd.weight", rnd(VOCAB, N_EMBD))
    writer.add_tensor("output_norm.weight", rnd(N_EMBD))
    writer.add_tensor("output.weight", rnd(VOCAB, N_EMBD))
    writer.add_tensor("output_hc_fn.weight", rnd(HC_MULT, HC_MULT * N_EMBD))
    writer.add_tensor("output_hc_base.weight", rnd(HC_MULT))
    writer.add_tensor("output_hc_scale.weight", rnd(1))

    for bid in range(N_LAYER):
        writer.add_tensor(f"blk.{bid}.attn_norm.weight", rnd(N_EMBD))
        writer.add_tensor(f"blk.{bid}.attn_sinks.weight", rnd(N_HEAD))

        writer.add_tensor(f"blk.{bid}.attn_q_a.weight", rnd(Q_LORA_RANK, N_EMBD))
        writer.add_tensor(f"blk.{bid}.attn_q_a_norm.weight", rnd(Q_LORA_RANK))
        writer.add_tensor(f"blk.{bid}.attn_q_b.weight", rnd(N_HEAD * QK_HEAD_DIM, Q_LORA_RANK))
        writer.add_tensor(f"blk.{bid}.attn_kv_a_mqa.weight", rnd(KV_LORA_RANK + QK_ROPE, N_EMBD))
        writer.add_tensor(f"blk.{bid}.attn_kv_a_norm.weight", rnd(KV_LORA_RANK))
        writer.add_tensor(f"blk.{bid}.attn_k_b.weight", rnd(N_HEAD, KV_LORA_RANK, QK_NOPE))
        writer.add_tensor(f"blk.{bid}.attn_v_b.weight", rnd(N_HEAD, V_HEAD_DIM, KV_LORA_RANK))
        writer.add_tensor(f"blk.{bid}.attn_output.weight", rnd(N_EMBD, N_HEAD * V_HEAD_DIM))
        writer.add_tensor(f"blk.{bid}.attn_gate.weight", rnd(N_HEAD * V_HEAD_DIM, N_EMBD))

        if INDEXER_FULL[bid]:
            writer.add_tensor(f"blk.{bid}.indexer.attn_q_b.weight",
                               rnd(INDEXER_N_HEAD * INDEXER_HEAD_DIM, Q_LORA_RANK))
            writer.add_tensor(f"blk.{bid}.indexer.attn_k.weight", rnd(INDEXER_HEAD_DIM, N_EMBD))
            writer.add_tensor(f"blk.{bid}.indexer.k_norm.weight", rnd(INDEXER_HEAD_DIM))
            writer.add_tensor(f"blk.{bid}.indexer.k_norm.bias", rnd(INDEXER_HEAD_DIM))
            writer.add_tensor(f"blk.{bid}.indexer.proj.weight", rnd(INDEXER_N_HEAD, N_EMBD))

        writer.add_tensor(f"blk.{bid}.hc_attn_fn.weight", rnd(2 * HC_MULT, HC_MULT * N_EMBD))
        writer.add_tensor(f"blk.{bid}.hc_attn_base.weight", rnd(2 * HC_MULT))
        writer.add_tensor(f"blk.{bid}.hc_attn_scale.weight", rnd(2))
        writer.add_tensor(f"blk.{bid}.hc_ffn_fn.weight", rnd(2 * HC_MULT, HC_MULT * N_EMBD))
        writer.add_tensor(f"blk.{bid}.hc_ffn_base.weight", rnd(2 * HC_MULT))
        writer.add_tensor(f"blk.{bid}.hc_ffn_scale.weight", rnd(2))

        writer.add_tensor(f"blk.{bid}.ffn_norm.weight", rnd(N_EMBD))

        if bid == 0:
            writer.add_tensor(f"blk.{bid}.ffn_gate.weight", rnd(N_FF_DENSE, N_EMBD))
            writer.add_tensor(f"blk.{bid}.ffn_down.weight", rnd(N_EMBD, N_FF_DENSE))
            writer.add_tensor(f"blk.{bid}.ffn_up.weight", rnd(N_FF_DENSE, N_EMBD))
        else:
            writer.add_tensor(f"blk.{bid}.ffn_gate_inp.weight", rnd(N_EXPERT, N_EMBD))
            writer.add_tensor(f"blk.{bid}.exp_probs_b.bias", rnd(N_EXPERT))
            writer.add_tensor(f"blk.{bid}.ffn_gate_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD))
            writer.add_tensor(f"blk.{bid}.ffn_up_exps.weight", rnd(N_EXPERT, N_FF_EXP, N_EMBD))
            writer.add_tensor(f"blk.{bid}.ffn_down_exps.weight", rnd(N_EXPERT, N_EMBD, N_FF_EXP))
            writer.add_tensor(f"blk.{bid}.ffn_gate_shexp.weight",
                               rnd(N_FF_EXP * N_EXPERT_SHARED, N_EMBD))
            writer.add_tensor(f"blk.{bid}.ffn_up_shexp.weight",
                               rnd(N_FF_EXP * N_EXPERT_SHARED, N_EMBD))
            writer.add_tensor(f"blk.{bid}.ffn_down_shexp.weight",
                               rnd(N_EMBD, N_FF_EXP * N_EXPERT_SHARED))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
