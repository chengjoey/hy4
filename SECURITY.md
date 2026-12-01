# Security policy

## Scope and threat model

hy4 is a research inference engine for a single trusted machine.

- The HTTP servers (`--serve`, `--chat-serve`, `--chat-daemon`) bind to
  **127.0.0.1 only** and have **no TLS** and no concurrency. Do not expose
  them to an untrusted network. If you need remote access, use an SSH tunnel
  or put an authenticating, TLS-terminating proxy in front.
- `HY4_AUTH_TOKEN` adds a static Bearer token check (constant-time compare,
  fails closed on malformed values). It protects against other local users,
  not against a network attacker who can see the traffic.
- GGUF files and `.hy4pack` sidecars are trusted input. The parser validates
  sizes and offsets, but loading a malicious model file is outside the
  threat model.
- On-disk prefix-cache snapshots (`HY4_PREFIX_CACHE_DIR`) are validated
  field by field before use and bound to the loaded model's fingerprint.
  Keep the directory writable only by the user running hy4.

## Reporting a problem

Please open an issue in this repository describing the problem, the
affected version or commit, and how to reproduce it.
