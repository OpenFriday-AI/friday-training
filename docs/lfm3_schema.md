# Canonical LFM3-Omni-2B SFT & Multimodal Schema

Derived directly from `models/LFM3-Omni-2B/chat_template.jinja`, `tokenizer_config.json`, `processor_config.json`, and `config.json`.

Every dataset ingested by `rust_dataprep` MUST be normalized to this canonical intermediate JSON structure before tokenization, length bucketing, and Parquet/Arrow export.

---

## 1. Special Tokens & Backbone Reference

- **BOS:** `<|startoftext|>` (`id=124894`)
- **EOS (turn end):** `<|im_end|>` (`id=124900`)
- **Reasoning:** `<think>` (124901) and `</think>` (124902). Each is one token. Legacy `<thought>` and `</thought>` each encode as three ordinary pieces. Normalize leading legacy markup before rendering.
- **PAD:** `<|pad|>` (`id=124893`)
- **Vision markers:** `<|vision_start|><|image|><|vision_end|>` (`image_token_id=125030`)
- **Video markers:** `<|vision_start|><|video|><|vision_end|>` (`video_token_id=125029`)
- **Audio markers:** `<|vision_start|><|audio|><|vision_end|>` (`audio_token_id=125031`)
- **Vision geometry:** `patch_size=16`, `spatial_merge_size=2` (32×32 px = 1 vision token), `shortest_edge=65536` px, `longest_edge=2097152` px.
- **24-layer tri-hybrid backbone (`text_config`):**
  - `L0–L7` (Prelude): `conv, conv, full_attn, conv, sliding_attn, conv, full_attn, conv`
  - `L8–L15` (Default Looped Core, 2 full cycles): `sliding_attn, conv, full_attn, conv, sliding_attn, conv, full_attn, conv`
  - `L16–L23` (Coda): `sliding_attn, conv, full_attn, conv, sliding_attn, conv, full_attn, conv`
  - `conv_L_cache = 7`, `sliding_window = 256`, `use_sandwich_norm = true`.

---

## 2. Canonical Intermediate Record Schema (Pre-Template JSON)

Each normalized sample stored before tokenization has the following fields:

```json
{
  "id": "sha256-or-source-unique-id",
  "source": "Nanbeige/ToolMind",
  "category": "tool_calling",
  "modality": "text",
  "tools": [
    {
      "name": "get_weather",
      "description": "Get weather for a city",
      "parameters": {
        "type": "object",
        "properties": {
          "city": {"type": "string"}
        },
        "required": ["city"]
      }
    }
  ],
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant."
    },
    {
      "role": "user",
      "content": [
        {"type": "image"},
        {"type": "text", "text": "Click the Save button."}
      ]
    },
    {
      "role": "assistant",
      "thinking": "I see the Save button in the top-left toolbar at (120, 48).",
      "content": "",
      "tool_calls": [
        {
          "function": {
            "name": "click",
            "arguments": {"x": 120, "y": 48}
          }
        }
      ]
    },
    {
      "role": "tool",
      "content": "{\"status\": \"ok\"}"
    },
    {
      "role": "assistant",
      "thinking": "",
      "content": "Clicked the Save button."
    }
  ],
  "images": [
    "data/raw/gui/GroundCUA/images/000001.png"
  ],
  "token_count": 512,
  "length_bucket": "le_1k"
}
```

---

## 3. Hard Validation Invariants (Enforced by `rust_dataprep`)

1. **Tool call `arguments` MUST be a JSON object (mapping), never a JSON-encoded string.**
   - `chat_template.jinja` explicitly raises an exception if `arguments` is a non-empty string. Always `json.loads()` stringified arguments during normalization; drop samples that fail JSON parsing.
2. **Tool definitions in `tools`:**
   - Normalized to unwrapped `{"name", "description", "parameters"}` objects (or OpenAI `{"type": "function", "function": {...}}`, which the template unwraps). Rendered one compact JSON per line inside `<tools>\n...\n</tools>` in the system prompt.
3. **Rendered Assistant `<tool_call>` syntax:**
   ```xml
   <tool_call>
   <function=func_name>
   <parameter=arg_name>
   arg_value
   </parameter>
   </function>
   </tool_call>
   ```
   Multiple tool calls in a single assistant turn are separated by `\n\n`.
4. **Thinking tags (`<think>...</think>`):**
   - Every assistant turn rendered by `chat_template.jinja` starts with `<think>...</think>` (or `<think></think>` when empty).
   - Store reasoning traces in the message's `thinking` field (not duplicated inside `content`), and strip any stray `<think>...</think>` tags from `content` during normalization.
   - Use `preserve_thinking=True` during multi-turn SFT rendering when training reasoning/agentic trajectories so earlier-turn thoughts remain supervised.
5. **Tool responses:**
   - Role `"tool"` wraps content in `<tool_response>\n...\n</tool_response>`. Never double-wrap `<tool_response>` tags.
6. **Multimodal alignment:**
   - The count of `{"type": "image"}` content items across `messages` MUST strictly equal `len(images)`.
   - All image paths must exist and decode cleanly as RGB images.
7. **Assistant-only loss masking:**
   - `chat_template.jinja` includes `{% generation %} ... {% endgeneration %}` around every `assistant` turn (including `<think>`, content, `<tool_call>`, and `<|im_end|>\n`). SFT loss is computed strictly on assistant generation spans.
8. **Turn ordering & completeness:**
   - Conversations MUST end on an `assistant` turn (never a dangling `user` or `tool` turn).
   - Never slice conversations mid-dialogue; if capping by token length, only keep valid prefixes ending on an `assistant` turn (or drop if even the first turn exceeds `max_tokens`).
9. **Length buckets (for bucketed batching, no cross-sample packing):**
   - `le_1k`: `<= 1024` tokens
   - `1k_2k`: `1025..2048` tokens
   - `2k_4k`: `2049..4096` tokens
   - `4k_8k`: `4097..8192` tokens
   - Drop `> 8192` tokens for Milestone 1.


## Offline token and label audit for Friday

Use the tokenizer shipped with the exact local LFM3-Omni-2B checkpoint. Token IDs below are specific to that tokenizer. A spelling that displays correctly can still encode as several ordinary tokens.

| Meaning | Opening text | ID | Closing text | ID |
| --- | --- | ---: | --- | ---: |
| ChatML turn | `<\|im_start\|>` | 124899 | `<\|im_end\|>` | 124900 |
| Reasoning | `<think>` | 124901 | `</think>` | 124902 |
| Available functions | `<tools>` | 125017 | `</tools>` | 125018 |
| Assistant call | `<tool_call>` | 125019 | `</tool_call>` | 125020 |
| Function | `<function=` | 125021 | `</function>` | 125022 |
| Argument | `<parameter=` | 125023 | `</parameter>` | 125024 |
| Tool observation | `<tool_response>` | 125025 | `</tool_response>` | 125026 |

The opening function and argument tokens include the equals sign. The model supplies the name and closing angle bracket separately. The assistant header followed by the opening reasoning marker encodes as `[124899, 63514, 207, 124901]`. An immediate 124902 is the correct direct-answer path.

### Checks before assistant SFT

1. Legacy pre-Skydive baseline shards are archived read-only under `data/archive_pre_v1/`. Build canonical `Friday v1` (`v5` contract) shards into `data/processed_v1/` via `scripts/data/build_v5_skydive_scaffold.py` (strictly decontaminated across both `thinking` and `content` plus perceptual/SHA-256 image overlap once full multimodal ingestion lands).
2. Run `.venv/bin/python scripts/verify.py dataset-audit --dataset-dir data/processed_v1` from the training checkout. This local CPU gate runs `audit_friday_tokens.py`, verifying manifest hashes, re-encoding rendered text, checking structural token order, verifying `v5` tool signatures, and auditing every assistant turn prefix.
3. Verify every output action against the structured call in the same assistant turn. One native function name and its parameter names must match the frozen `v5` contract in `scripts/data/v5_contract.py` (directly imported from `OpenFriday`). Reject missing required or unknown arguments, and never emit Python-style calls inside XML `<tool_call>` wrappers.
4. Check the loss mask with the real tokenizer in `tests/test_friday_alignment.py` and `tests/test_v5_contract_parity.py`. System definitions, user turns, tool observations, and padding are context only. Supervise assistant reasoning delimiters, assistant calls, visible replies, and turn ends.
5. Keep the build report (`build_report.json`) with each shard build. Repair defects at source and rebuild rather than patching shards in place.

The audit checks syntax and declared argument names. It cannot establish whether the tools succeeded, a value has the intended meaning, or a prior observation is truthful. Image processor expansion and live tool retrieval require separate checks. For the next screenshot collection, keep each pre-action PC screenshot with the visible labels or coordinates, window dimensions, role, tools shown, action, observation and verified final state. Keep all frames of a task family in one split.
