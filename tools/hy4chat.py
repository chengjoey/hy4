#!/usr/bin/env python3
"""Interactive streaming chat client for `hy4 --chat-daemon` (stdlib only).

    python3 tools/hy4chat.py [--port 18890] [--max-tokens 512]

Keeps the whole conversation client-side and re-sends it every turn; the
daemon's prefix cache recognises the already-processed history, so only
the new user message has to be prefilled.

Commands:  /reset  /think  /nothink  /temp X  /max N  /system TEXT  /history  /exit
Ctrl-C while the model is answering stops the answer (the daemon notices at
the next token); Ctrl-C / Ctrl-D at the prompt exits.
"""

import argparse
import http.client
import json
import re
import socket
import sys
import threading
import time

try:
    import readline  # noqa: F401  (line editing / history for input())
except ImportError:
    pass

SPECIAL = re.compile(r"<｜[^｜]*｜>|</?think:[^>]*>")  # any HYTK suffix (:opensource, :6124c78e, ...)


def fmt_secs(s):
    s = int(s)
    return "%dm%02ds" % (s // 60, s % 60) if s >= 60 else "%ds" % s


class Waiter:
    """Shows elapsed time (and daemon prefill progress, if its log is
    readable) until the first token arrives."""

    LAYER = re.compile(rb"prefill: layer (\d+)/(\d+)")

    def __init__(self, label, log_path=None):
        self.label, self.t0 = label, time.time()
        self.log_path, self.log_off = log_path, None
        if log_path:
            try:
                import os
                self.log_off = os.path.getsize(log_path)
            except OSError:
                self.log_path = None
        self.stop_ev = threading.Event()
        self.th = threading.Thread(target=self.run, daemon=True)

    def progress(self):
        if not self.log_path:
            return ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(self.log_off)
                tail = f.read()
        except OSError:
            return ""
        m = None
        for m in self.LAYER.finditer(tail):
            pass
        return " · 层 %s/%s" % (m.group(1).decode(), m.group(2).decode()) if m else ""

    def run(self):
        while not self.stop_ev.wait(1.0):
            sys.stderr.write("\r\033[2m%s %s%s\033[0m\033[K" %
                             (self.label, fmt_secs(time.time() - self.t0), self.progress()))
            sys.stderr.flush()

    def __enter__(self):
        self.th.start()
        return self

    def stop(self):
        if not self.stop_ev.is_set():
            self.stop_ev.set()
            self.th.join()
            sys.stderr.write("\r\033[K")
            sys.stderr.flush()

    def __exit__(self, *a):
        self.stop()


def stream_chat(args, messages, state):
    body = {
        "messages": messages,
        "max_tokens": state["max_tokens"],
        "stream": True,
        "reasoning": "high" if state["think"] else "no_think",
    }
    if state["temperature"] > 0:
        body.update(temperature=state["temperature"], top_p=args.top_p,
                    seed=int(time.time()) & 0x7FFFFFFF)
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection(args.host, args.port, timeout=None)
    pieces, t_first, n_tok, interrupted, done = [], None, 0, False, None
    t0 = time.time()
    waiter = Waiter("⏳ 正在处理输入（prefill）", args.log)
    try:
        with waiter:
            conn.request("POST", "/v1/chat", body=data,
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                waiter.stop()
                print("[服务端错误 %d] %s" % (resp.status, resp.read().decode("utf-8", "replace")))
                return None, False
            event = None
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.decode("utf-8", "replace").rstrip("\r\n")
                if line.startswith("event:"):
                    event = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                payload = json.loads(line[5:].strip())
                if event == "done":
                    done = payload
                    break
                if t_first is None:
                    t_first = time.time()
                    waiter.stop()
                    sys.stdout.write("hy4> ")
                n_tok += 1
                text = SPECIAL.sub("", payload.get("text", ""))
                pieces.append(text)
                sys.stdout.write(text)
                sys.stdout.flush()
    except KeyboardInterrupt:
        interrupted = True
        waiter.stop()
        try:
            conn.sock and conn.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    finally:
        conn.close()
    t_end = time.time()
    reply = "".join(pieces)
    if t_first is None:
        print("[%s，未生成 token，用时 %s]" % ("已中断" if interrupted else "无输出", fmt_secs(t_end - t0)))
        return (reply if reply else None), interrupted
    print()
    dec = t_end - t_first
    stats = "首 token %s · %d tokens · %.1f s/token" % (
        fmt_secs(t_first - t0), n_tok, dec / max(n_tok - 1, 1))
    if interrupted:
        stats += " · 已中断"
    elif done and not done.get("eos", False) and n_tok >= state["max_tokens"]:
        stats += " · 达到 max_tokens 上限"
    if done and done.get("hit_k"):
        stats += " · 复用历史缓存 %d tokens" % done["hit_k"]
    print("\033[2m[%s]\033[0m" % stats)
    return reply, interrupted


def health(args):
    try:
        conn = http.client.HTTPConnection(args.host, args.port, timeout=5)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        if resp.status != 200:
            conn.close()
            return None
        info = json.loads(resp.read().decode("utf-8", "replace"))
        conn.close()
        return info
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18890)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.6,
                    help="0 = greedy (default 0.6)")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--system", default=None)
    ap.add_argument("--think", action="store_true", help="enable reasoning mode")
    ap.add_argument("--log", default=None,
                    help="daemon log to read prefill progress from (set by hy4chat.sh)")
    args = ap.parse_args()

    info = health(args)
    if not info:
        print("连接不到 hy4 chat daemon (%s:%d)。请先运行 tools/hy4chat.sh start" % (args.host, args.port))
        return 1

    state = {"max_tokens": args.max_tokens, "temperature": args.temperature,
             "think": args.think, "system": args.system}
    history = []
    model_name = info.get("model") or "Hy4"
    layers = info.get("layers", 78)
    cached_n = info.get("cache_entries", 0)
    print("hy4 流式对话已连接（%s · %s 层 · 历史缓存 %s 条）。输入 /help 查看命令；回答过程中按 Ctrl-C 可打断。"
          % (model_name, layers, cached_n))
    print("\033[2m提示：Hy4 正式版（310 GiB IQ2）从磁盘流式加载路由专家，融合量化 GEMV + 预热已开启；多轮对话自动复用 KV 前缀缓存。\033[0m")
    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user:
            continue
        if user.startswith("/"):
            cmd, _, arg = user.partition(" ")
            if cmd in ("/exit", "/quit"):
                return 0
            elif cmd == "/reset":
                history.clear()
                print("[对话已清空]")
            elif cmd == "/think":
                state["think"] = True
                print("[已开启思考模式（会先输出推理过程，更慢）]")
            elif cmd == "/nothink":
                state["think"] = False
                print("[已关闭思考模式]")
            elif cmd == "/temp":
                state["temperature"] = float(arg or 0)
                print("[temperature = %g]" % state["temperature"])
            elif cmd == "/max":
                state["max_tokens"] = int(arg or 512)
                print("[max_tokens = %d]" % state["max_tokens"])
            elif cmd == "/system":
                state["system"] = arg or None
                history.clear()
                print("[system 提示已设置并清空对话]")
            elif cmd == "/history":
                for m in history:
                    print("%s: %s" % (m["role"], m["content"]))
            else:
                print(__doc__)
            continue
        msgs = ([{"role": "system", "content": state["system"]}] if state["system"] else [])
        msgs += history + [{"role": "user", "content": user}]
        if len(msgs) > 64:
            print("[对话已超过 64 条消息上限，请 /reset]")
            continue
        reply, _ = stream_chat(args, msgs, state)
        if reply is not None:
            history.append({"role": "user", "content": user})
            history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    sys.exit(main())
