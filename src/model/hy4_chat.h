#ifndef HY4_CHAT_H
#define HY4_CHAT_H

#include "hy4_gguf.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Hy4 chat-template rendering.
 *
 * The real GGUF's `tokenizer.chat_template` is a 14634-character Jinja2
 * template (macros, namespace(), tool-call rendering, reasoning/thinking
 * preservation). Implementing a general Jinja2 engine in C is out of
 * scope, and silently approximating it would produce wrong prompts.
 * Instead this module renders an EXACT EQUIVALENT of the template's
 * commonly used subset and REFUSES to run against a template it does not
 * recognise (hy4_chat_template_supported).
 *
 * Supported subset:
 *   - messages with role "system" / "user" / "assistant", string content;
 *   - no tools, no reasoning/reasoning_content, no tool_calls, no
 *     preserved_thinking, no raw_last_assistant, no fallback_strategy;
 *   - add_generation_prompt = true (what a generation CLI needs);
 *   - reasoning_effort = "high" or "no_think".
 *
 * Equivalence was checked case-by-case against real Jinja2 3.1.3 plus
 * llama-tokenize --ids (tools/verify_chat_template.py): 8/8 exact over
 * single-turn, no_think, Chinese, leading system, multi-turn, emoji,
 * full-width punctuation and special-token cases. Re-run that script
 * whenever the model's chat_template changes.
 *
 * Note: `<｜hy_start{HYTK}｜>` IS the GGUF's BOS (id 120000) and
 * `<｜hy_end{HYTK}｜>` IS its EOS (id 120025), HYTK being the template's
 * special-token suffix (':opensource' preview, ':6124c78e' Hy4); the
 * encoder emits these as single special tokens, not as ordinary text. */

typedef enum {
    HY4_CHAT_THINK_HIGH = 0,   /* reasoning_effort = "high"    */
    HY4_CHAT_THINK_OFF  = 1    /* reasoning_effort = "no_think" */
} hy4_chat_reasoning;

typedef struct {
    const char *role;     /* "system" | "user" | "assistant" */
    const char *content;  /* UTF-8, NUL-terminated */
} hy4_chat_message;

/* True when the GGUF has a Hy4-style chat_template this renderer knows
 * how to reproduce. On false, `err` explains why (missing KV, wrong
 * template family, unsupported constructs). */
bool hy4_chat_template_supported(const hy4_gguf_file *f, char *err, size_t errlen);

/* Renders `msgs` into a malloc'd NUL-terminated prompt string (caller
 * frees). `add_generation_prompt` appends the open assistant turn the
 * model should continue from. Returns NULL on error, with `err` set. */
char *hy4_chat_render(const hy4_gguf_file *f,
                      const hy4_chat_message *msgs, uint32_t n_msgs,
                      hy4_chat_reasoning reasoning,
                      bool add_generation_prompt,
                      char *err, size_t errlen);

/* Parses a minimal JSON message array: [{"role":"user","content":"..."}]
 * with standard JSON string escapes (including \uXXXX -> UTF-8). Extra
 * object keys are ignored (their values are skipped). Returns the message
 * count, or -1 with `err` set; caller frees with
 * hy4_chat_messages_free. This is deliberately NOT a general JSON
 * library - it only needs to cover chat histories. */
int hy4_chat_parse_messages_json(const char *json, hy4_chat_message **out,
                                 char *err, size_t errlen);
void hy4_chat_messages_free(hy4_chat_message *msgs, uint32_t n_msgs);

#endif /* HY4_CHAT_H */
