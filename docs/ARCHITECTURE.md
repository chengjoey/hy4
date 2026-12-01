# Hy4 architecture mapping

This document translates Tencent Hunyuan Hy4's published `config.json`
(HuggingFace [`tencent/Hy4`](https://huggingface.co/tencent/Hy4) `text_config`,
identical in every shape key to `tencent/Hy4-preview`'s `HYV4ForCausalLM`
config this mapping was first built from; GGUF arch `hy_v4`) into the
`hy4_shape` struct this engine uses, and maps each
mechanism to the closest reusable code in `ds4` and `Strata` (see
README.md for repo locations).

**Revision note (2026-11-06, second pass):** the first version of this
document was written from the llama.cpp PR's *description* only (GitHub
PR #28127's text). This revision reads the actual merged source present
in Strata's vendored fork
([Niko1221/Strata](https://github.com/Niko1221/Strata) `third_party/llama.cpp`, commit `fb58e0d`,
specifically `src/models/hy-v4.cpp`, `src/llama-graph.cpp`'s
`build_attn_mha`/`build_moe_ffn`/`build_ffn`, `ggml/src/ggml-cpu/ops.cpp`'s
`ggml_compute_forward_soft_max_f32` and `ggml_compute_forward_swiglu_clamp_f32`,
and `conversion/hy_v4.py`) and **corrects several substantive mistakes**
from the first pass, marked below with ⚠️. Treat this revision as
authoritative; the previous assumptions about iHC-as-sinkhorn and a
separate from-scratch sink kernel are wrong and must not be implemented
as originally sketched in `hy4_gpu.h`.

## 1. Raw config.json fields (Hy4 preview)

| config.json key | value | hy4_shape field (planned) | notes |
|---|---|---|---|
| `num_hidden_layers` | 78 | `n_layer` | 1 dense + 77 MoE (see `mlp_layer_types`) |
| `hidden_size` | 6144 | `n_embd` | |
| `intermediate_size` | 18432 | `n_ff_dense` | only layer 0 (dense FFN) uses this |
| `moe_intermediate_size` | 2048 | `n_ff_exp` | per-expert FFN width |
| `n_routed_experts` | 256 | `n_expert` | |
| `n_shared_experts` | 1 | `n_expert_shared` | |
| `num_experts_per_tok` | 8 | `n_expert_used` | top-k routing |
| `n_group` / `topk_group` | 1 / 1 | (dropped) | ⚠️ the converter (`hy_v4.py`'s `set_gguf_parameters`) explicitly **pops** `n_group`/`topk_group` from hparams when both are 1, so llama.cpp takes the *ungrouped* MoE path (no `n_expert_groups`). Do not implement expert-group routing for Hy4. |
| `norm_topk_prob` | true | `norm_topk_prob` | normalize routing weights after top-k (see §2.3 exact formula) |
| `routed_scaling_factor` | 2.827 | `routed_scaling` | multiplies routed-expert contribution after normalization |
| `mlp_layer_types` | `["dense", "sparse"x77]` | `n_layer_dense_lead=1` | layer 0 is dense FFN; the converter derives `first_k_dense_replace` as the contiguous leading-dense-block length and **asserts** no dense layer appears after a sparse one |
| `num_attention_heads` | 64 | `n_head` | |
| `num_key_value_heads` | 8 (config) but ⚠️ **overridden to 64** | n/a for inference | ⚠️ `hy_v4.py`'s `prepare_tensors()` explicitly overrides `num_key_value_heads = num_attention_heads` before calling into `DeepseekV2Model`'s tensor-shape logic ("Hy4-preview for some reason has num_key_value_heads equal to 8 ... without this conversion/deepseek.py fails on assert"). This is an MLA model: there is effectively one shared KV latent (`kv_lora_rank`), not 8 real KV heads - `num_key_value_heads` in the raw config is irrelevant to the actual tensor shapes and must not be used to size anything. |
| `head_dim` | 64 | `n_rot` (RoPE width) | this is `qk_rope_head_dim` restated; used as `hparams.n_rot()` |
| `qk_head_dim` | 256 | `n_embd_head_k_mla` | total per-head K width after MLA up-projection = nope(192) + rope(64) |
| `qk_nope_head_dim` | 192 | `n_embd_head_qk_nope` | = `qk_head_dim - qk_rope_head_dim`, computed, not read directly from config in the reference |
| `qk_rope_head_dim` | 64 | `n_embd_head_qk_rope` | equals `head_dim` |
| `v_head_dim` | 256 | `n_embd_head_v_mla` | |
| `q_lora_rank` | 2048 | `n_lora_q` | |
| `kv_lora_rank` | 512 | `n_lora_kv` | |
| `use_mla` | true | (structural) | `GGML_ASSERT(hparams.is_mla())` in `load_arch_hparams` |
| `gated_mla` | true | `gated_mla` | ⚠️ **not a separate kernel concept** - see §2.1, it is one extra weight matrix (`attn_gate`/`wqkv_gate`) and one `ggml_sigmoid` + `ggml_mul` on the attention output, computed from the **same normed input `cur`** that feeds Q/KV, in parallel with the whole attention computation (not derived from the attention output itself) |
| `gating_type` | `"elementwise"` | (structural) | confirmed: plain elementwise sigmoid gate, no softmax/head-wise variant in the reference |
| `learnable_sink` | true | `attn_sinks[n_head]` per layer | ⚠️ **not folded in as a "virtual token" column I need to write by hand in attention math** - it is `ggml`'s built-in `sinks` parameter to `build_attn`/`build_attn_mha`, which calls `ggml_soft_max_add_sinks`/`ggml_flash_attn_ext_add_sinks`. See §2.2 for the exact formula - this *is* a StreamingLLM-style sink, but the formula must match exactly: `max' = max(max(scores), sink[h])`; `sum' = sum(exp(scores-max')) + exp(sink[h]-max')`. |
| `use_dsa` | true | (structural) | confirms DeepSeek Sparse Attention-style indexer is active |
| `index_n_heads` | 32 | `indexer_n_head` | |
| `index_head_dim` | 128 | `indexer_head_size` | |
| `index_topk` | 2048 | `indexer_top_k` | clamped to `min(n_kv, indexer_top_k)` at runtime (`score->ne[0] < indexer_top_k ? score->ne[0] : indexer_top_k`) |
| `indexer_types` | per-layer `"full"`/`"shared"` | `is_indexer_full[l]` | **Confirmed exact 78-entry list** (fetched directly, not inferred): layer 0,1 = full; then every 4th layer starting at 5 (i.e. 5,9,13,...,77) = full; all others = shared. This matches the heuristic rule already coded in `hy4.c`'s `hy4_shape_init_indexer_types()` - **no change needed there**. The reference throws if layer 0 is not full (nothing precedes it to share from). |
| `layer_types` | all 78 = `"deepseek_sparse_attention"` | (structural) | every layer is DSA-attending; a fallback path exists in the converter for older checkpoints using `layer_types` instead of `indexer_types`, not relevant to this preview |
| `enable_ihc` | true | `n_hc` (nonzero) | |
| `hc_mult` | 4 | `dsv4_hc_mult` | ⚠️ **same name, different mechanism than ds4's `n_hc`** - see §2.4, this is NOT ds4's sinkhorn-normalized hyper-connections |
| `hc_eps` | 1e-6 | `dsv4_hc_eps` | added after the sigmoid gates (see exact formula §2.4) |
| `hc_magnitude` | 2.0 | `hc_magnitude` | multiplies the "post" gate only, not "pre" |
| `vocab_size` | 120832 | `n_vocab` | |
| `bos_token_id` / `eos_token_id` / `pad_token_id` | 120000 / 120025 / 120002 | tokenizer constants | |
| `max_position_embeddings` | 1048576 | `n_ctx_train` | 1M token native context |
| `rope_parameters.rope_theta` | 10000000 | `rope_freq_base` | |
| `rope_parameters.rope_type` | `"default"` | `rope_type` | plain RoPE, `ggml_rope_ext` with no YaRN scaling params read for this model |
| `rms_norm_eps` | 1e-5 | `f_norm_rms_eps` | used for attention/FFN/HC RMSNorms; also reused as `f_norm_eps` for the indexer's `k_norm` LayerNorm when DSA is active (⚠️ see §2.5 - `k_norm` is a `LLM_NORM` **LayerNorm with a bias tensor**, not `LLM_NORM_RMS`) |
| `swiglu_limit` | 10.0 | `swiglu_clamp_exp[l]` (routed), **NOT** `swiglu_clamp_shexp[l]` | ⚠️ **only applies to routed experts**, see §2.6. The shared-expert FFN and the layer-0 dense FFN are never clamped (`hy_v4.py`: *"routed-expert SwiGLU logits clamp (only routed experts; shared/dense are not clamped, so swiglu_clamp_shexp is intentionally not written)"*). My first-pass `hy4_gpu_moe_shared_ffn_tensor(..., float swiglu_limit)` signature in `hy4_gpu.h` is wrong and is being fixed. |
| `num_nextn_predict_layers` | 1 | (dropped at conversion) | confirmed dropped; no prior art, unchanged from first pass |
| `mtp_loss_factor` | 0.1 | (training only) | |
| `attention_bias` | false | (structural) | no bias on Q/K/V/O projections (the indexer's `k_norm` DOES have a bias though - that's a LayerNorm bias, unrelated to `attention_bias`) |
| `tie_word_embeddings` | false | (structural) | |
| `enable_lm_head_fp32` | true | forces `output.weight` to F32 at quantization time | handled entirely at GGUF-conversion/quantization time in the reference (`tensor_force_quant` forces `output.weight` to `GGMLQuantizationType.F32`), not as a runtime kernel flag |
| `bitwise_backward_align` | false | (training only) | |
| (no `scoring_func`/`gating_op` key in config.json) | — | router gating = **SIGMOID** | ⚠️ **big correction**: the converter hardcodes `self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)` with the comment *"HY4 uses DeepSeek-V3 sigmoid routing with e_score_correction_bias"*. The router is **not softmax** - see §2.3. My first-pass `hy4_gpu_moe_router_tensor` implied softmax-style top-k selection without being explicit; this must be sigmoid. |

## 2. Corrected mechanism-by-mechanism detail (ground truth from source)

### 2.1 Gated MLA — simpler than first pass assumed

Real formula, straight from `build_attention`/`build_attention_dsa` in `hy-v4.cpp`:

```
gate = sigmoid(wqkv_gate @ cur)          # cur = post-attn-norm hidden state, SAME input that feeds Q/KV
attn = build_attn(...)                    # the full MLA attention output, BEFORE o_proj
attn = attn * gate                        # elementwise, same shape as attn ([n_head*v_head_dim, n_tokens])
out  = wo @ attn                          # THEN o_proj
```

Tensor: `ATTN_GATE` = `blk.{bid}.attn_gate`, shape `{n_embd, n_head * n_embd_head_v_mla}` (same output
width as the un-projected attention output). This is a single extra weight
matrix read in parallel with Q/KV/indexer projections - no new "decompress
then gate" two-stage idea is needed; just one more `mul_mat` + `sigmoid` +
`mul` sitting between `build_attn_mha` and `wo`.

### 2.2 Learnable sink — exact softmax correction formula

From `ggml_compute_forward_soft_max_f32` (`ggml/src/ggml-cpu/ops.cpp:5584-5690`),
`sk[h]` = `attn_sinks[h]` for head `h` (one F32 scalar per head, tensor
`ATTN_SINKS` = `blk.{bid}.attn_sinks`, shape `{n_head}`):

```
max'   = max(max_j(scores[j]), sk[h])
exp_j  = exp(scores[j] - max')              for each real key j
sum'   = sum_j(exp_j) + exp(sk[h] - max')   # the sink's own "virtual" term
softmax[j] = exp_j / sum'                    # sink itself contributes no V - it only inflates the denominator
```

This is precisely a StreamingLLM-style sink: it reserves probability mass
that drains away without contributing a weighted value, uniformly
lowering every real attention weight by a head-dependent amount. The
flash-attention path threads the same `sinks` tensor through
`ggml_flash_attn_ext_add_sinks` - same math, fused kernel. **Implementation
note for `hy4_gpu.h`:** this must be built into the attention
kernel itself (an extra per-head scalar input to whatever softmax routine
the decode/prefill kernels use), not a bolt-on separate kernel call. The
previous `hy4_gpu_mla_attention_decode_with_sink_tensor` as a *distinct
function from* the non-sink variant is directionally fine (new capability
= new name, per AGENT.md), but its documentation incorrectly described
the mechanism as a novel "virtual token in the KV sequence" - it's purely
a softmax-normalization-constant correction, no virtual key/value row is
materialized.

### 2.3 MoE router: sigmoid gating + bias + optional normalization + scaling

From `build_moe_ffn` (`llama-graph.cpp:1993-2170`) with `gating_op = SIGMOID`:

```
logits  = gate_inp @ cur                          # [n_expert, n_tokens], tensor FFN_GATE_INP
probs   = sigmoid(logits)                         # NOT softmax - gating_op is SIGMOID for hy_v4
sel_probs = probs + exp_probs_b                   # bias tensor FFN_EXP_PROBS_B ("e_score_correction_bias"), used ONLY for selection
selected_experts = top_k(sel_probs, n_expert_used)  # indices chosen using the BIASED probs
weights = gather(probs, selected_experts)          # weights for the FFN sum use the UNBIASED probs
if norm_topk_prob:
    weights = weights / clamp(sum(weights), 6.103515625e-5, inf)   # avoid div-by-zero, matches F16 smallest normal
weights = weights * routed_scaling_factor          # 2.827, applied after normalization
```

Note the bias/no-bias split: the correction bias steers *which* experts
get picked without perturbing the *magnitude* used to weight their
outputs. `hy4_gpu_moe_router_tensor`'s signature needs a bias tensor input
and must apply sigmoid, not an implicit softmax.

### 2.4 Hyper-connections (iHC) — NOT ds4's sinkhorn mechanism

⚠️ **This is the most important correction.** ds4's hyper-connections use
Sinkhorn-normalized mixing matrices (`hc_split_sinkhorn`,
`n_hc_sinkhorn_iter=20`). Hy4's iHC, per `build_hc_pre`/`build_hc_post`/
`build_hc_head` in `hy-v4.cpp`, uses a much simpler **two-gate sigmoid**
mechanism with no Sinkhorn iteration at all:

```
# build_hc_pre: collapse hc parallel streams x[n_embd, hc, nt] down to one [n_embd, nt]
# for feeding into attention or FFN, while computing a "post" gate to use later.
flat      = reshape(x, hc*n_embd, nt)
flat_norm = rms_norm(flat, eps=f_norm_rms_eps)
mixes     = hc_fn @ flat_norm                      # [2*hc, nt]; hc_fn is e.g. ATTN_HC_FN / FFN_HC_FN
pre       = sigmoid(mixes[0:hc]   * hc_scale[0] + hc_base[0:hc])  + hc_eps
post      = sigmoid(mixes[hc:2hc] * hc_scale[1] + hc_base[hc:2hc]) * hc_magnitude + hc_eps
collapsed = sum_i( x[:,i,:] * pre[i,:] )           # weighted sum across the hc streams -> [n_embd, nt]
# (collapsed goes into attn_norm/ffn_norm -> attention or FFN; "post" is carried forward)

# build_hc_post: after attention or FFN produces `cur` [n_embd, nt], re-expand to hc streams
# residual is the PRE-build_hc_pre value of x (the hc streams before this sub-block), all in fp32:
out[:, i, :] = residual[:, i, :] + cur[:, :] * post[i, :]     for each stream i in 0..hc
# cast back to bf16

# build_hc_head: same pre-style collapse but with ONLY one gate (no "post"), used once at the
# very end to collapse the final hc streams into a single vector before output_norm/lm_head:
flat      = reshape(x, hc*n_embd, nt)
flat_norm = rms_norm(flat, eps)
mixes     = hc_head_fn @ flat_norm                 # [hc, nt] -- only hc outputs, not 2*hc
pre       = sigmoid(mixes * hc_head_scale + hc_head_base) + hc_eps
collapsed = sum_i( x[:,i,:] * pre[i,:] )
```

Key facts that change the kernel design:
- `hc_fn` is a **2D fp32-forced weight matrix** (`hy_v4.py`'s
  `tensor_force_quant` forces `hc_attn_fn.weight`/`hc_ffn_fn.weight`/
  `output_hc_fn.weight` to F32 regardless of the model's overall
  quantization - these are small matrices (`{hc*n_embd, 2*hc}` =
  `{24576, 8}` for attn/ffn, `{24576, 4}` for head) so F32 storage cost is
  negligible, but kernels must read them as F32, not whatever quant
  format the rest of the model uses).
- The "pre" gate and the "post" gate come from **the same linear
  projection** (`hc_fn`), just different halves of its `2*hc`-wide output
  - one `mul_mat` produces both.
  A `hy4_gpu_hc_split_tensor` that tries to do only "pre" and a separate
  `hy4_gpu_hc_weighted_sum_tensor` for "post" is roughly the right
  decomposition, but must NOT contain any Sinkhorn/iterative-normalization
  code, and must thread the "post" gate computed in build_hc_pre all the
  way through to build_hc_post of the *same* sub-block (attn or ffn),
  not reuse ds4's any-shape-matches assumption.
- `build_hc_post`'s accumulation runs in **fp32** explicitly, cast back to
  the model dtype (bf16) only at the end - "the reference HC post runs
  entirely in fp32 to avoid bf16 rounding accumulation across 78 layers."
  Any CUDA kernel implementing this must accumulate in fp32 even if
  everything else is bf16/f16.
- There are **three** separate sets of HC weights per the tensor list: one
  for the attention sub-block (`hc_attn_fn/base/scale`), one for the FFN
  sub-block (`hc_ffn_fn/base/scale`), and one global set used only once at
  the very end (`output_hc_fn/base/scale` i.e. `hc_head_fn/base/scale`,
  not per-layer). `output_hc_fn` has `{hc*n_embd, hc}` shape (only one
  gate, no "post" needed since there's nothing after it to re-expand into).

**Action already taken:** `hy4_gpu.h`'s `hy4_gpu_hc_split_tensor` and
`hy4_gpu_hc_weighted_sum_tensor` signatures are being rewritten to match
this (see hy4_gpu.h's updated HC section) - the old signatures referencing
"hc_weights" as one opaque blob and no explicit pre/post split must be
replaced.

### 2.5 DSA indexer — LayerNorm not RMSNorm, ReLU-sum score, not a generic three-stage reuse

Real formula from `build_indexer_top_k` (`hy-v4.cpp`):

```
iq = indexer_attn_q_b @ qr          # qr = the SAME Q low-rank-projected-and-normed tensor used for
                                     # the main MLA Q path (wq_a @ cur, then RMSNorm) - shared input!
iq = reshape(iq, indexer_head_size, indexer_n_head, n_tokens)
iq = rope(iq, offset=n_embd_indexer_nope)      # only the ROPE tail of each indexer head rotates

ik = indexer_attn_k @ cur
ik = layer_norm(ik, indexer_k_norm_weight, indexer_k_norm_bias)   # ⚠️ LayerNorm WITH BIAS, not RMSNorm
ik = reshape(ik, indexer_head_size, 1, n_tokens)
ik = rope(ik, offset=n_embd_indexer_nope)

iw = indexer_proj @ cur                         # [n_indexer_head, n_tokens] -- a per-head scalar weight
iw = iw * (1 / sqrt(indexer_head_size * indexer_n_head))     # fold BOTH reference scale factors in here

score = relu( dot(iq_per_head, ik) )            # for each indexer head, each kv position
score = score * iw                               # weight by the per-head projection weight
score = sum_over_heads(score)                    # collapse n_indexer_head down to one scalar per kv position
score = score + kq_mask_lid                       # causal mask (very negative where masked)

top_k = top_k(score, min(indexer_top_k, n_kv))   # indices only, used as the attention's sparse key set
```

Differences from the original (wrong) plan:
- `indexer_k_norm` is a **LayerNorm with a learned bias** (`LLM_NORM`, not
  `LLM_NORM_RMS`). The GGUF has both `indexer.k_norm.weight` and
  `indexer.k_norm.bias` tensors (confirmed in `hy_v4.py`'s
  `INDEXER_SUFFIXES` set and `tensor_force_quant`, which force the bias to
  F32).
- The score is **ReLU of the dot product**, not a raw dot-product/softmax
  score like ds4's `ds4_gpu_indexer_score_one_tensor` presumably computes
  (ds4's kernel signature takes a `scale` float but we don't yet know if
  it applies ReLU - **must verify against ds4's actual kernel body, not
  just its header signature, before assuming reuse** - this is now a
  standing caveat, not a "probably fine" assumption).
- The indexer's Q input (`qr`) is the **shared low-rank-projected-and-RMSNormed**
  tensor that ALSO feeds the main attention Q path (`wq_a @ cur` then
  `attn_q_a_norm`) - computed once per layer and reused for both the main
  attention and (on "full" indexer layers) the indexer. This is an
  important sharing opportunity for the CUDA implementation: don't
  recompute `wq_a @ cur` + RMSNorm twice.
- A Hadamard rotation step exists in the reference's FP8 kernels but is
  explicitly skipped here because "it is orthogonal, so it does not
  change q.k" - confirms there's no additional transform to replicate.
- Score computation reduces over indexer heads via `ggml_sum_rows` after
  a permute; a correctly fused CUDA kernel can compute the per-head ReLU
  dot-products and reduce in one pass instead of materializing an
  intermediate `[n_kv, n_indexer_head, n_tokens]` tensor, but must produce
  numerically the same result for parity testing.

### 2.6 SwiGLU clamp — exact formula, and the architecture-specific "swiglu_clamp" op

From `ggml_compute_forward_swiglu_clamp_f32` (`ggml-cpu/ops.cpp:3408-3464`),
used because `hy-v4.cpp`'s routed-expert FFN path hits the
`arch == LLM_ARCH_HY_V4` branch in `build_moe_ffn`'s SwiGLU-clamp handling:

```
for each element k:
    gate = min(gate_proj[k], limit)              # clamp gate from ABOVE only
    up   = clamp(up_proj[k], -limit, limit)       # clamp up on BOTH sides
    out[k] = silu(gate) * up                      # silu(x) = x * sigmoid(x), i.e. gate/(1+exp(-gate)) * up
```

(the kernel literally computes `gate / (1.0f + expf(-gate)) * up`, which
is `silu(gate) * up` written out). Confirmed: **limit=10.0 applies only
to the routed-expert path** (`swiglu_clamp_exp[il]`); `swiglu_clamp_shexp`
is explicitly zero-filled by `llama-model.cpp:1325`
(`std::fill(hparams.swiglu_clamp_shexp.begin(), ..., 0.0f)`) for every
architecture including hy_v4, and the converter never writes a value for
it for this model, so the shared-expert and the layer-0 dense FFN use
plain, unclamped SwiGLU (`silu(gate) * up` with no `min`/`clamp`). My
first-pass `hy4_gpu_swiglu_clamped_tensor(..., float limit)` as one
generic function is fine *as a kernel*, but `hy4_gpu_moe_shared_ffn_tensor`
must NOT take a `swiglu_limit` parameter at all - it always calls the
plain unclamped SwiGLU path (or calls the clamped kernel with
`limit=+infinity`, which is mathematically equivalent but clearer to just
not call).

## 3. GGUF tensor naming (from Strata's vendored `gguf-py/gguf/constants.py`)

Confirmed string templates (`{bid}` = zero-based layer index):

| Tensor role | GGUF name | Shape |
|---|---|---|
| Token embedding | `token_embd.weight` | `{n_embd, n_vocab}` |
| Output norm | `output_norm.weight` | `{n_embd}` |
| Output head | `output.weight` | `{n_embd, n_vocab}` (forced F32 if `enable_lm_head_fp32`) |
| Global HC head | `output_hc_fn.weight` / `output_hc_base.weight` / `output_hc_scale.weight` | `{hc*n_embd, hc}` / `{hc}` / `{1}` |
| Attention norm | `blk.{bid}.attn_norm.weight` | `{n_embd}` |
| Attention sink | `blk.{bid}.attn_sinks.weight` | `{n_head}` |
| Q low-rank down | `blk.{bid}.attn_q_a.weight` | `{n_embd, q_lora_rank}` |
| Q low-rank norm | `blk.{bid}.attn_q_a_norm.weight` | `{q_lora_rank}` |
| Q up-projection | `blk.{bid}.attn_q_b.weight` | `{q_lora_rank, n_head*n_embd_head_k_mla}` |
| KV joint low-rank down | `blk.{bid}.attn_kv_a_mqa.weight` | `{n_embd, kv_lora_rank + qk_rope_head_dim}` |
| KV low-rank norm | `blk.{bid}.attn_kv_a_norm.weight` | `{kv_lora_rank}` |
| K up-projection (absorbed) | `blk.{bid}.attn_k_b.weight` | `{qk_nope_head_dim, kv_lora_rank, n_head}` |
| V up-projection (absorbed) | `blk.{bid}.attn_v_b.weight` | `{kv_lora_rank, v_head_dim, n_head}` |
| Output projection | `blk.{bid}.attn_output.weight` | `{n_head*v_head_dim, n_embd}` | ⚠️ **corrected 2026-11-07**: Strata's vendored gguf-py constants (what this table was originally sourced from) imply `attn_out`, but a real downloaded community GGUF (6block/Hy4-preview-GGUF, IQ2_XS tier) confirms the ACTUAL on-disk tensor name is `attn_output` - trust the real file over the inferred constant name whenever they disagree. |
| Gated-MLA gate | `blk.{bid}.attn_gate.weight` | `{n_embd, n_head*v_head_dim}` |
| Indexer Q up-proj (full layers only) | `blk.{bid}.indexer.attn_q_b.weight` | `{q_lora_rank, indexer_n_head*indexer_head_size}` |
| Indexer K proj (full layers only) | `blk.{bid}.indexer.attn_k.weight` | `{n_embd, indexer_head_size}` |
| Indexer K LayerNorm (full layers only) | `blk.{bid}.indexer.k_norm.weight` / `.bias` | `{indexer_head_size}` each |
| Indexer per-head weight proj (full layers only) | `blk.{bid}.indexer.proj.weight` | `{n_embd, indexer_n_head}` |
| HC (attention sub-block) | `blk.{bid}.hc_attn_fn.weight` / `hc_attn_base.weight` / `hc_attn_scale.weight` | `{hc*n_embd, 2*hc}` / `{2*hc}` / `{2}` |
| HC (FFN sub-block) | `blk.{bid}.hc_ffn_fn.weight` / `hc_ffn_base.weight` / `hc_ffn_scale.weight` | `{hc*n_embd, 2*hc}` / `{2*hc}` / `{2}` |
| FFN norm | `blk.{bid}.ffn_norm.weight` | `{n_embd}` |
| Dense FFN (layer 0 only) | `blk.{bid}.ffn_gate.weight` / `ffn_down.weight` / `ffn_up.weight` | `{n_embd,n_ff}` / `{n_ff,n_embd}` / `{n_embd,n_ff}` |
| Router | `blk.{bid}.ffn_gate_inp.weight` | `{n_embd, n_expert}` |
| Router selection bias | `blk.{bid}.exp_probs_b.bias` | `{n_expert}` (optional, `TENSOR_NOT_REQUIRED`) |
| Routed experts | `blk.{bid}.ffn_gate_exps.weight` / `ffn_up_exps.weight` / `ffn_down_exps.weight` | `{n_embd,n_ff_exp,n_expert}` / same / `{n_ff_exp,n_embd,n_expert}` |
| Shared expert | `blk.{bid}.ffn_gate_shexp.weight` / `ffn_up_shexp.weight` / `ffn_down_shexp.weight` | `{n_embd, n_ff_exp*n_expert_shared}` / same / `{n_ff_exp*n_expert_shared, n_embd}` |

Note the raw HF checkpoint ships **fused** `gate_up_proj` expert tensors
(`mlp.experts.gate_up_proj`, shape `[n_expert, 2*moe_intermediate_size,
hidden]`) which the converter splits into separate `gate`/`up` GGUF
tensors (`split_gate_up()` in `hy_v4.py`) - if building a converter
ourselves rather than reusing Strata's, this split must be replicated
exactly (gate is the **first** half along dim 1, up is the **second**
half).

## 4. What ds4 still usefully informs (revised)

| Mechanism | ds4 location | Revised reuse plan |
|---|---|---|
| MLA absorption trick (`q_nope @ wk_b` into compressed space before scoring) | ds4_gpu.h's kv_lora/MLA family conceptually matches | **The exact absorption algebra matters now**: `q_nope` is permuted and matrix-multiplied against `wk_b` (`{qk_nope_head_dim, kv_lora_rank, n_head}`) to move it into the `kv_lora_rank`-dimensional compressed space, then concatenated with the (separately roped) `q_pe` tail to form the full `Qcur`. `Kcur` is the compressed KV latent concatenated with its own roped tail; `Vcur` is **just the compressed KV latent itself** (`kv_cmpr`, reused directly as V - this is the "MLA-as-MQA" trick, one shared single-row-per-token cache serves as both K's nope part and V in its entirety). `wv_b` (the V up-projection) is passed as `v_mla` into `build_attn_mha`, applied as a matmul on the **attention_output side** (after the softmax-weighted sum over the compressed latent), not on V before scoring. Any ds4 kernel reused for this must replicate this exact absorption placement, not just "some low-rank KV projection." |
| Indexer three-stage pipeline (score/topk/mask) shape | ds4_gpu.h:692-790 | Shape (score tensor -> top_k -> use as sparse key set) is still a reasonable skeleton, but the **score formula itself** (ReLU-then-weighted-sum-over-heads, LayerNorm-not-RMSNorm on K) must be re-derived per §2.5, not assumed identical to whatever ds4's kernel body does. Do not reuse ds4's indexer kernel bodies without first reading them (not just their `ds4_gpu.h` signatures) and diffing against §2.5. |
| Routed-expert SSD/RAM streaming (begin/finish async load) | ds4.c/ds4_cuda.cu, unaffected by this revision | **Still directly reusable** - this is pure infrastructure (byte-range reads, LRU cache, async load) independent of the model math corrected above. No change needed. |
| `hy4_gpu_stream_expert_table` contract | ds4_gpu.h:466-476 | Still reusable: `gate_offset`/`up_offset`/`down_offset` per layer map directly onto the `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` tensors above. |
| Makefile two-axis design | ds4/Makefile | Unaffected, still the right shape. |

## 5. What has no prior art anywhere (revised, now more precise)

| Mechanism | Precise requirement |
|---|---|
| **iHC two-gate sigmoid mixing** (§2.4) | New kernels: `hc_pre` (RMSNorm -> mul_mat against a fp32 `hc_fn` -> split into pre/post halves -> two independent scale+bias+sigmoid(+eps/magnitude)) and `hc_post` (fp32-accumulated weighted re-expansion into hc streams). Also `hc_head` (same as `hc_pre` but single-gate, used once at the model's end). None of ds4's Sinkhorn-based HC kernels apply. |
| **Gated MLA** (§2.1) | One `mul_mat` (`attn_gate` against the pre-attention normed hidden state) + `sigmoid` + elementwise `mul` against the raw attention output, before `wo`. Simple, but must read from the correct input (the SAME `cur` that feeds Q/KV/indexer, not the attention output itself as an input to the gate projection). |
| **Learnable attention sink** (§2.2) | A per-head F32 scalar folded into softmax normalization per the exact `max'`/`sum'` formula in §2.2. Must be built into whatever softmax/flash-attention kernel is written, as an extra scalar input per head - not a separate "virtual key" tensor concatenated into the KV sequence. |
| **DSA indexer with LayerNorm K-norm and ReLU score** (§2.5) | New score kernel: ReLU(dot(roped Q, roped K)) per indexer head, weighted by a per-head projection output, summed over heads, masked, top-k'd. K-side normalization is LayerNorm-with-bias, not RMSNorm. Alternating full/shared layer scheduling (already correctly modeled in `hy4.c`). |
| **Sigmoid MoE router with asymmetric bias usage** (§2.3) | Router probabilities via sigmoid (not softmax); a separate correction-bias tensor affects only which experts are *selected*, not their final blend weight; optional sum-normalization with a specific clamp floor (`6.103515625e-5`, the smallest positive F16 normal) before dividing; `routed_scaling_factor` applied last. |
| **Asymmetric SwiGLU clamp** (§2.6) | Routed experts: `silu(min(gate,limit)) * clamp(up,-limit,limit)`. Shared expert and the one dense layer: plain unclamped `silu(gate) * up`. These must be two different code paths, not one function with a limit that happens to be set to infinity for one caller (a limit=infinity call is fine as an implementation detail, but the *shared expert's calling code* must never pass Hy4's `swiglu_limit=10.0` to it). |

## 6. Reference implementation for parity testing

Strata's vendored `third_party/llama.cpp` (commit
`fb58e0dbc8399662c0e47c76578c6e878b14f6cf`, confirmed present on the
Strata checkout under `third_party/llama.cpp`) contains
the full, buildable `hy_v4` graph implementation this document is now
derived from:

- `src/models/hy-v4.cpp` — the model graph (iHC, gated MLA, learnable
  sink, MoE, DSA indexer) - **read directly, line references above are
  stable against this exact commit**.
- `src/llama-graph.cpp` — shared graph-building helpers actually invoked
  by `hy-v4.cpp`: `build_attn_mha` (softmax-with-sinks, MLA v_mla
  absorption), `build_moe_ffn` (sigmoid routing, bias-selection,
  normalization, scaling), `build_ffn` (SwiGLU clamp dispatch).
- `ggml/src/ggml-cpu/ops.cpp` — the actual numeric kernels:
  `ggml_compute_forward_soft_max_f32` (sinks formula),
  `ggml_compute_forward_swiglu_clamp_f32` (clamp formula).
- `conversion/hy_v4.py` — HF-to-GGUF conversion (`HYV4Model`, extends
  `DeepseekV2Model`), including the gate_up expert tensor split, the
  hardcoded SIGMOID gating function, the `num_key_value_heads` override,
  and the per-tensor forced-F32 quantization rules.
- `gguf-py/gguf/constants.py` — `MODEL_ARCH.HY_V4` tensor name templates
  (§3 table above is sourced directly from this file, not inferred).

This is the primary numerical correctness reference for every kernel in
this project: convert a (small-scale, if available, otherwise truncated)
Hy4 checkpoint through this llama.cpp fork, dump intermediate
activations/logits on a fixed prompt, and compare against this project's
CUDA kernels tensor-by-tensor before trusting any new kernel.

## 7. Open items to re-verify before implementation

- **Released `tencent/Hy4` vs `tencent/Hy4-preview` (checked 2026-11-25).**
  The release's `text_config` (architecture `HYV4VLForConditionalGeneration`,
  `model_type: hy_v4`) matches the preview config on all 52 keys both define except
  `architectures`,
  including `n_routed_experts`, `hc_mult`, `index_topk`, `indexer_types`,
  `layer_types`, `mlp_layer_types`, the MLA ranks and `vocab_size`.
  Differences: `qk_norm: true` (absent from the preview config), M-RoPE
  `mrope_section [12,10,10]` with `mrope_interleaved` (same rotation as
  plain RoPE when all three position components are equal, i.e. for text),
  `num_nextn_predict_layers` 1 -> 0, plus the new vision tower and DFly2
  drafter. The Hy4 GGUF has no extra q/k norm tensors (§7's tensor census
  below), so `qk_norm` needs no new weights; the end-to-end parity tests
  for the released file are described at the end of this section.
- **Official Hy4 GGUF (`AngelSlim/Hy4-GGUF` `Hy4-IQ2.gguf`, rev `3ab6319e`,
  header checked 2026-11-25).** `general.architecture = hy_v4`, 2134 tensors
  with exactly the names and shapes of the Hy4-preview IQ2_XS GGUF, and no
  extra q/k norm tensors. New metadata: `hy_v4.rope.dimension_sections
  = [12, 10, 10, 0]`. Quant types differ:

  | tensor | Hy4-IQ2 | preview IQ2_XS |
  |---|---|---|
  | `ffn_gate_exps` / `ffn_up_exps` | IQ2_XS | IQ2_XS |
  | `ffn_down_exps` | Q4_K / Q6_K | IQ2_XS / Q2_K |
  | `attn_q_b`, `attn_output`, `attn_gate`, shared + dense FFN | Q4_K (Q6_K for some `down`) | IQ2_XS / Q8_0 / Q6_K |
  | `attn_k_b`, `attn_v_b`, `attn_kv_a_mqa`, indexer `attn_k` / `attn_q_b` | BF16 | Q8_0 |
  | `token_embd` / `output` | Q8_0 / Q8_0 | Q2_K / Q5_K |

  A header census of the released file (2026-11-25) found 77 MoE layers:
  40 Q4_K and 37 Q6_K `ffn_down_exps`, i.e. 40 adjacent-layer type
  switches per forward. Each switch clears every logical slot of the
  unified-stride routed-expert cache, but a 48-token trace replay showed
  that removing those clears does NOT raise the decode hit rate (0% with
  default LRU either way). See docs/CACHE_PARTITION.md section 0.

  Per decode token: ~16.7 GiB non-routed + ~9.1 GiB routed (8/256 of the
  experts) vs ~17.4 + ~6.3 GiB for the preview file. The rest of the graph
  is unchanged.

  **Device dequant (implemented 2026-11-25).** `src/model/hy4_dequant.h`
  gained host reference rows for Q4_K (144 B / 256 elements, Q5_K's
  6-bit scale packing) and BF16 (`bits << 16`); Q6_K's host row already
  existed. `src/cuda/hy4_cuda_dequant.cu` gained matching kernels, and
  `hy4_cuda_dequant_expand()` now dispatches F32 / BF16 / Q8_0 / Q4_K /
  Q6_K / IQ2_XS / Q2_K. BF16 has no 256-element block structure, so it is
  the one type allowed at an arbitrary element count; the others keep the
  fail-closed `elements % 256 == 0` + exact raw-byte-geometry check.
  `src/stream/hy4_stream_layout.h` gained Q4_K (256/144) and BF16 (1/2)
  geometry, and the routed-expert raw-cache reuse whitelist now accepts
  the Q4_K/Q6_K `down` family as well as the preview's Q2_K/IQ2_XS pair
  (slots are sized for the larger of the pair). Q5_K, F16 and Q8_K remain
  host-only.

  Verification chain, all bit-exact (not `max_abs` tolerances):
  1. `gguf-py`'s numpy `quants.dequantize()` vs the host rows, 524288
     random elements per type, including BF16 NaN payloads: identical.
  2. `make dequant-parity` (`--random`) vs the CUDA kernels, 1048576
     random elements per type plus an odd-length BF16 case: `diff_bits=0`.
  3. Real weight bytes sliced out of `Hy4-IQ2.gguf` itself (4096 blocks
     each of Q4_K, Q6_K, BF16, Q8_0, IQ2_XS): `diff_bits=0`.
  4. The preview model's logits remain byte-identical to the pre-change
     baseline over 10 decode steps, with `host-fallback tensors=0`.
  5. End-to-end on the official `Hy4-IQ2.gguf` (sha256 verified): the
     daemon bound, rendered the released template, prefilled 29 tokens and
     generated 8 coherent tokens, `host-fallback tensors=0` across 6163
     device-dequantized layer tensors. `tools/verify_chat_template.py`
     matches real Jinja2 + `llama-tokenize` 9/9 on both GGUFs (the new
     renderer reads the template's `HYTK` suffix instead of assuming
     `:opensource`).
  6. The Q4_K/Q6_K `down` family reuse is visible in the log as
     `ST33A REUSE down=Q4_K ... region_kept=1` / `down=Q6_K ...`, i.e.
     the device regions survive the per-layer type switch.

  **Performance note.** Q4_K/Q6_K `down` experts are 16.78 MiB of raw
  bytes per cache slot vs 10.88 MiB for preview's Q2_K/IQ2_XS, so the
  fixed 4 GiB expert cache holds 244 slots instead of 376. A single
  8-token Hy4 smoke run decoded at 13.6 s/token vs 7.6 for preview in
  the same session; this is one cold-cache observation, not a controlled
  benchmark. Splitting the cache by down type (to avoid sizing Q4_K slots
  for the larger Q6_K) was evaluated in docs/CACHE_PARTITION.md: the
  phase-0 hit-rate simulation returned NO-GO under the default LRU policy,
  so it was not implemented.

- *(original note)* This mapping was built from `tencent/Hy4-preview`'s config.json and
  the preview-era llama.cpp PR; re-verify against an updated llama.cpp
  patch for the full release, if one exists, before finalizing `hy4_shape` for real
  inference.
- ds4's indexer kernel *bodies* (not just `ds4_gpu.h` signatures) have
  still not been read line-by-line against §2.5's ReLU/LayerNorm formula
  - do this before writing any CUDA indexer kernel, in case there is
  still a reusable low-level pattern (e.g. the top-k selection kernel
  itself, as opposed to the score formula) worth borrowing.
  "Full" weights total ≈1.5 TB (bf16); this project's `hy4_shape_print()`
  independently estimated 1494.7 GB from the FFN tensor counts alone,
  consistent with the official figure.
