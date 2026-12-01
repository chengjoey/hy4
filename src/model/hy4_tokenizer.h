#ifndef HY4_TOKENIZER_H
#define HY4_TOKENIZER_H

#include "hy4_gguf.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Hy4 prompt tokenizer.
 *
 * The real Hy4-preview GGUF declares `tokenizer.ggml.model = "gpt2"` and
 * `tokenizer.ggml.pre = "hy_v4"`: a GPT-2-style byte-level BPE vocab
 * (120832 tokens, 119744 merge rules, byte-level `Ġ` prefixes) with a
 * Hunyuan-specific three-regex pre-tokenizer. This module reproduces
 * llama.cpp's `llm_tokenizer_bpe` + `unicode_regex_split` pipeline for
 * that exact configuration:
 *
 *   1. split the UTF-8 text on special tokens (longest match first);
 *   2. for each ordinary segment, apply the three `hy_v4` pre-tokenizer
 *      regexes IN ORDER, on llama.cpp's "collapsed" one-byte-per-codepoint
 *      representation (unicode.cpp: k_ucat_cpt / k_ucat_map);
 *   3. GPT-2 byte-encode every resulting piece, then run BPE merges by
 *      priority rank, then look each symbol up in the vocab;
 *   4. detokenize by mapping byte-level codepoints back to raw bytes.
 *
 * The Unicode category table (hy4_unicode_flags.h) is extracted
 * programmatically from the SAME llama.cpp fork used as this project's
 * correctness reference, mirroring the way hy4_iq2xs_tables.h was
 * extracted from ggml-common.h. See tools/gen_unicode_flags.py.
 *
 * Scope note: this is a text->ids / ids->text layer. The sampling policy
 * and the generation loop live in hy4.c; the `hy4_engine` API
 * skeleton in hy4.h is still not implemented. */

typedef struct hy4_tokenizer hy4_tokenizer;

/* Loads tokenizer metadata out of an ALREADY-OPEN GGUF (the returned
 * tokenizer borrows hy4_str pointers into that file's mmap - keep the
 * hy4_cpu_model alive for as long as the tokenizer is in use). Returns
 * NULL with a message in `err` when the file has no tokenizer metadata,
 * is not a gpt2/hy_v4 vocab, or is malformed. */
hy4_tokenizer *hy4_tokenizer_load(const hy4_gguf_file *f, char *err, size_t errlen);
void hy4_tokenizer_free(hy4_tokenizer *t);

uint32_t hy4_tokenizer_n_vocab(const hy4_tokenizer *t);
int32_t  hy4_tokenizer_bos(const hy4_tokenizer *t);
int32_t  hy4_tokenizer_eos(const hy4_tokenizer *t);
bool     hy4_tokenizer_is_special(const hy4_tokenizer *t, int32_t id);

/* Encode UTF-8 `text` into a malloc'd token-id array. `add_special`
 * mirrors llama_tokenize's add_special flag: when true, BOS/EOS are
 * auto-inserted only if the model metadata asks for them (the real Hy4
 * GGUF does NOT - see hy4_tokenizer.c). Special-token strings that occur
 * literally in the text are emitted as their own ids regardless. Returns
 * the token count, or -1 on error; caller frees *out. */
int hy4_tokenizer_encode(hy4_tokenizer *t, const char *text, bool add_special,
                         int32_t **out);

/* Append one token's decoded bytes to `buf` (raw UTF-8 byte stream -
 * deliberately NOT NUL-terminated, since a multi-byte character can be
 * split across token boundaries). Special/control tokens are appended
 * as their literal token text instead of byte-decoded. Returns the
 * number of bytes appended (0 on an out-of-range id). */
size_t hy4_tokenizer_decode_token(const hy4_tokenizer *t, int32_t id,
                                  char *buf, size_t cap);

/* Debug helper: token's literal vocab string in a static buffer. */
const char *hy4_tokenizer_token_text(const hy4_tokenizer *t, int32_t id);

#endif /* HY4_TOKENIZER_H */
