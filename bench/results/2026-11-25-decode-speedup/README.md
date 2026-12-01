# 2026-11-25: decode speed-up on the T4

Real Hy4-preview IQ2_XS weights, fast-disk copy, greedy, `hy4 --chat-daemon`.
Every A/B compares the dumped full logits of every step byte for byte.

| Run | What | Decode s/token | Logits |
|---|---|---|---|
| `prof` | first per-token breakdown (baseline) | 12.36 | - |
| `ab_A_pageable` vs `ab_B_pinned` | pinned host mirror | 11.16 -> 9.40 | 24/24 identical |
| `ab2_A_nopool` vs `ab2_B_devpool` | device block pool | 9.04 -> 6.94 | 24/24 identical (and vs `ab_A_pageable`) |
| `ab3_A_lru` vs `ab3_B_lfu376` | lfu_cyc + keep-slots (rejected) | 6.81 -> 6.96 | diverge at token 36 |
| `ab4_A_nopf` vs `ab4_B_pf` | next-layer prefetch | 7.10 -> 6.16 | 48/48 identical (and vs `ab3_A_lru`) |

Prompts: 24-token runs use "用三句话介绍一下长城。"; 48-token runs use
"请详细介绍一下长城的历史，按朝代分别说明。".

The expert-cache study in docs/PERFORMANCE.md used a `HY4_EXPERT_TRACE`
dump of 63 decode tokens (one `layer id x8` line per MoE layer call).
Record your own with `HY4_EXPERT_TRACE=trace.txt` on the chat daemon and
replay it with `python3 tools/expert_cache_sim.py trace.txt`.
