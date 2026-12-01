#!/usr/bin/env python3
"""Verify hy4's C chat-template renderer against real Jinja2 + llama-tokenize.

Usage (on the T4 box, where jinja2 and the llama.cpp fork are available):

    python3 tools/verify_chat_template.py models/hy4-iq2/Hy4-IQ2.gguf
    # or the preview split set:
    python3 tools/verify_chat_template.py \
        models/hy4-preview-iq2xs/Hy4-preview-IQ2_XS-00001-of-00039.gguf

For each case this script:
  1. renders the GGUF's chat_template with real Jinja2 (ground truth);
  2. asks `hy4 --chat-prompt` to render the same conversation with hy4_chat.c;
  3. compares the two rendered strings byte-for-byte;
  4. tokenizes the ground-truth string with llama-tokenize --ids and
     compares against hy4's own token ids.

Re-run this whenever the model's chat_template changes: hy4_chat.c
renders an exact-equivalent SUBSET, not a general Jinja2 engine, and
deliberately refuses templates it does not recognise.
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

from jinja2 import Template

# llama-tokenize from Strata's vendored llama.cpp; set LLAMA_CPP_DIR.
DEFAULT_LLAMA_TOKENIZE = os.path.join(
    os.environ.get("LLAMA_CPP_DIR", "third_party/llama.cpp"),
    "build", "bin", "llama-tokenize")


def read_val(f, t):
    sizes = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i',
             6: '<f', 10: '<Q', 11: '<q', 12: '<d'}
    if t in sizes:
        return struct.unpack(sizes[t], f.read(struct.calcsize(sizes[t])))[0]
    if t == 7:
        return bool(f.read(1)[0])
    if t == 8:
        n = struct.unpack('<Q', f.read(8))[0]
        return f.read(n).decode('utf-8', 'replace')
    if t == 9:
        et = struct.unpack('<I', f.read(4))[0]
        n = struct.unpack('<Q', f.read(8))[0]
        return [read_val(f, et) for _ in range(n)]
    raise ValueError('unknown GGUF value type %d' % t)


def read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', 'replace')


def load_template(path):
    with open(path, 'rb') as f:
        if f.read(4) != b'GGUF':
            raise ValueError('not a GGUF file')
        _ver, _nt, nk = struct.unpack('<IQQ', f.read(20))
        kv = {}
        for _ in range(nk):
            k = read_str(f)
            t = struct.unpack('<I', f.read(4))[0]
            kv[k] = read_val(f, t)
    if 'tokenizer.chat_template' not in kv:
        raise ValueError('GGUF has no tokenizer.chat_template')
    return kv['tokenizer.chat_template']


def unescape(s):
    """Undo hy4's print_escaped (byte-preserving for UTF-8)."""
    b = s.encode('utf-8')
    out = bytearray()
    i = 0
    simple = {ord('\\'): 0x5c, ord('"'): 0x22, ord('n'): 10,
              ord('r'): 13, ord('t'): 9}
    while i < len(b):
        if b[i] == 0x5c and i + 1 < len(b):
            c = b[i + 1]
            if c in simple:
                out.append(simple[c]); i += 2; continue
            if c == ord('x') and i + 3 < len(b):
                out.append(int(b[i + 2:i + 4], 16)); i += 4; continue
        out.append(b[i]); i += 1
    return out.decode('utf-8')


def hy_chat_prompt(hy4, gguf, user_text, env_extra):
    env = os.environ.copy()
    for k in ('HY4_CHAT_SYSTEM', 'HY4_CHAT_REASONING', 'HY4_CHAT_MESSAGES'):
        env.pop(k, None)
    env.update(env_extra)
    r = subprocess.run([hy4, '--chat-prompt', gguf, user_text],
                       env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError('hy4 --chat-prompt failed: ' + r.stderr.strip())
    lines = r.stdout.splitlines()
    ids = [int(x) for x in re.findall(r'-?\d+', lines[0].split(':', 1)[1])]
    m = re.match(r'prompt \(\d+ bytes\): (.*)$', lines[1], re.S)
    if not m:
        raise RuntimeError('cannot parse hy4 --chat-prompt output: ' + r.stdout)
    return unescape(m.group(1)), ids


def ll_ids(llama_tokenize, gguf, text):
    # llama-tokenize defaults to --escape, which applies
    # string_process_escapes() to -p: a LITERAL "\n" / "\t" two-character
    # sequence becomes a real newline/tab before tokenizing. hy4's
    # --tokenize takes argv verbatim, so without --no-escape the two
    # tools are not being fed the same bytes for backslash-heavy text.
    r = subprocess.run([llama_tokenize, '-m', gguf, '-p', text,
                        '--ids', '--no-escape'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError('llama-tokenize failed: ' + r.stderr.strip())
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gguf')
    ap.add_argument('--hy4', default='./hy4')
    ap.add_argument('--llama-tokenize', default=DEFAULT_LLAMA_TOKENIZE)
    args = ap.parse_args()

    tpl = Template(load_template(args.gguf))
    # (name, messages for Jinja2, reasoning_effort, HY4_CHAT_SYSTEM,
    #  use HY4_CHAT_MESSAGES json, positional user text for hy4)
    cases = [
        ('single_user_high', [{'role': 'user', 'content': 'Hi'}],
         'high', None, False, 'Hi'),
        ('single_user_nothink', [{'role': 'user', 'content': 'Hi'}],
         'no_think', None, False, 'Hi'),
        ('chinese_high', [{'role': 'user', 'content': '你好，请介绍一下你自己。'}],
         'high', None, False, '你好，请介绍一下你自己。'),
        ('system_user', [{'role': 'system', 'content': 'You are helpful.'},
                         {'role': 'user', 'content': '1+1=?'}],
         'high', 'You are helpful.', False, '1+1=?'),
        ('multiturn', [{'role': 'user', 'content': 'Hello'},
                       {'role': 'assistant', 'content': 'Hi there!'},
                       {'role': 'user', 'content': 'How are you?'}],
         'high', None, True, '(unused)'),
        ('multiturn_nothink', [{'role': 'user', 'content': 'Hello'},
                               {'role': 'assistant', 'content': 'Hi there!'},
                               {'role': 'user', 'content': 'How are you?'}],
         'no_think', None, True, '(unused)'),
        ('emoji_special_text',
         [{'role': 'user', 'content': 'emoji 😀 and 1,048,576 <think> literal'}],
         'high', None, False, 'emoji 😀 and 1,048,576 <think> literal'),
        ('system_only_user_chinese',
         [{'role': 'system', 'content': '用中文回答'},
          {'role': 'user', 'content': '讲个笑话'}],
         'no_think', '用中文回答', False, '讲个笑话'),
        # exercises print_escaped / unescape round-trip for backslashes
        # and embedded double quotes (a literal "\n", not a newline).
        ('backslash_quotes',
         [{'role': 'user', 'content': 'C:\\tmp\\a "quoted" and \\n literal'}],
         'high', None, False, 'C:\\tmp\\a "quoted" and \\n literal'),
    ]

    ok = 0
    for name, messages, effort, system, use_json, user_text in cases:
        truth = tpl.render(messages=messages, add_generation_prompt=True,
                           reasoning_effort=effort)
        env = {'HY4_CHAT_REASONING': effort}
        if system:
            env['HY4_CHAT_SYSTEM'] = system
        tmp = None
        if use_json:
            tmp = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False,
                                              encoding='utf-8')
            json.dump(messages, tmp, ensure_ascii=False)
            tmp.close()
            env['HY4_CHAT_MESSAGES'] = tmp.name

        try:
            rendered, ids = hy_chat_prompt(args.hy4, args.gguf, user_text, env)
        except RuntimeError as e:
            print('ERROR %-24s %s' % (name, e))
            continue
        finally:
            if tmp:
                os.unlink(tmp.name)

        reference_ids = ll_ids(args.llama_tokenize, args.gguf, truth)
        str_ok = rendered == truth
        ids_ok = ids == reference_ids
        good = str_ok and ids_ok
        ok += good
        print('%s %-24s rendered=%d ids=%d' %
              ('MATCH' if good else 'DIFF ', name, len(rendered), len(ids)))
        if not str_ok:
            print('   hy4   =', repr(rendered))
            print('   jinja =', repr(truth))
        if not ids_ok:
            print('   hy4 ids  =', ids)
            print('   llama ids=', reference_ids)
    print('\n%d/%d exact (rendered prompt + token ids)' % (ok, len(cases)))
    return 0 if ok == len(cases) else 1


if __name__ == '__main__':
    sys.exit(main())
