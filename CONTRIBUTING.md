# Contributing to hy4

Thanks for your interest. hy4 is a small, single-purpose engine: it runs
Tencent Hunyuan Hy4 on one specific kind of machine (a 16 GB Tesla T4, see
docs/HARDWARE.md) and is not a general GGUF runner. Please read AGENT.md
first: it is the short list of design rules every change is held to.

## Before you start

- Open an issue for anything larger than a bug fix, so we can agree on the
  approach before you spend time on it.
- New backends, other GPUs, multi-GPU and model formats other than Hy4 are
  out of scope (docs/ROADMAP.md).

## The rules that matter most

1. **Correctness first.** A change to a default code path must keep the
   full logits **byte-identical** to the previous build, verified on real
   weights with `bench/decode_ab.sh` (it compares every step's logits).
   If a change cannot be bit-exact, it goes behind an opt-in switch that is
   off by default, and the PR says exactly how the numbers move.
2. **New kernels need a parity check** against a reference: the CPU
   reference session, the host dequant code, or the llama.cpp `hy_v4`
   implementation (docs/ARCHITECTURE.md section 6).
3. **No new permanent flags on existing kernels.** New capability means a
   new function name.
4. **Report performance honestly.** State the storage state (cold / warm
   page cache, effective read rate) next to every timing, and say which arm
   ran first.
5. **Never commit machine-specific data**: host names, IPs, SSH details,
   absolute local paths, tokens. Put them in the git-ignored `.hy4env`.

## Checks to run

Everyone (no GPU needed):

```bash
make test
```

With a T4 / `sm_75` GPU:

```bash
make && make dequant-parity
python3 tools/make_synthetic_gguf.py tests/data/synthetic-hy4.gguf
./hy4 --stream-test
./hy4 --stream-decode-parity tests/data/synthetic-hy4.gguf 1 6
./hy4 --prefill-parity tests/data/synthetic-hy4.gguf
compute-sanitizer --tool memcheck --leak-check full \
    ./hy4 --stream-decode-parity tests/data/synthetic-hy4.gguf 1 4
```

With real weights (performance or default-path changes):

```bash
bench/decode_ab.sh /tmp/hy4ab "HY4_SOMETHING=0" "HY4_SOMETHING=1" 24
```

Paste the `LOGITS steps=N byte_identical=N` line and the per-arm decode
numbers into the PR. Larger measurement rounds go into
`bench/results/<date-topic>/README.md` (summaries only; do not commit raw
daemon logs or logits dumps).

## Code style

- C11 for host code, CUDA C++14 for kernels; the public headers
  (`include/hy4.h`, `src/cuda/hy4_gpu.h`) stay plain C.
- Code goes into the matching `src/<area>/` directory.
- Comment cache lifetimes, memory policy and model mechanics where they are
  not obvious from the code. Describe what the code does, not the history
  of how it got there.
- Name runtime switches `HY4_<AREA>_<WHAT>`. When renaming one, keep the
  old name working via `src/engine/hy4_env.h`.

## License

By contributing you agree that your contributions are licensed under the
MIT License in [LICENSE](LICENSE).
