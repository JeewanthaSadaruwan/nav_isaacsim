# Checkpoint setup: `acvlab/FantasyVLN`

Source: <https://huggingface.co/acvlab/FantasyVLN> (Apache-2.0). Local copy: `checkpoints/FantasyVLN/`.

## What the release is

* A **complete** `Qwen2_5_VLForConditionalGeneration` checkpoint (Qwen2.5-VL-7B architecture, 28 layers, hidden size 3584). No base model or adapter is needed.
* 8.32 B parameters, bf16, `safetensors` in 4 shards (16.7 GB), plus tokenizer, processor and chat template.
* The vocabulary includes the action and special tokens `<|left|> <|right|> <|forward|> <|stop|> <|NAV|>`, `<think>`, `<var>`, `<answer>` (`added_tokens.json`, `special_tokens_map.json`).
* `args.json` is the ms-swift training config (MM-CoT run, 2025-09-23). `generation_config.json`: `do_sample=True, temperature=1e-6, repetition_penalty=1.05`, which is effectively greedy. It is used unchanged.

## Files (19) and verification

| File | Bytes | SHA-256 (first 16 hex) |
|---|---|---|
| model-00001-of-00004.safetensors | 4,995,768,424 | c2e31b580a726876 |
| model-00002-of-00004.safetensors | 4,991,495,816 | 6f1782ce312984a8 |
| model-00003-of-00004.safetensors | 4,932,751,040 | 171dcc3d1e5fe48f |
| model-00004-of-00004.safetensors | 1,719,449,504 | 350638d75e32d9f0 |
| config, generation_config, tokenizer*, vocab, merges, added_tokens, special_tokens_map, chat_template.jinja, preprocessor_config, video_preprocessor_config, model.safetensors.index.json, args.json, README.md, .gitattributes | small | sizes match the Hub |

Every file size matches the Hub API, and every shard's SHA-256 matches its Hub LFS object ID. Download: `downloads/fetch_assets.sh` (curl `-C -`, resumable, uses the token in `~/.cache/huggingface/token`).

## How the repo loads it (`lhvln/NavModel/VLMModel.py`, `My_VLM_NavModel.__init__`)

1. `Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=bfloat16).to(device)`
2. It replaces `lm_head.weight` with zeros, then reloads `lm_head.weight` from the shard named in `model.safetensors.index.json`, which is how untied lm_head weights are restored. It asserts there are no missing keys.
3. `AutoProcessor.from_pretrained(model_id, use_fast=True)`.

## Verified forward pass (`tools/check_model.py`)

Run on real Habitat views from test scene 00861:

```
LOADED in 2.4s device=cuda:0 dtype=torch.bfloat16 params=8.32B gpu_alloc=15.5GiB lm_head_nonzero=True
STEP 0: 546 ms  raw='<think></think><var></var><answer><|right|><|forward|><|forward|><|forward|><|forward|></answer><|im_end|>'
STEP 1: 262 ms  (identical output: deterministic)
PEAK_GPU 16.6GiB
```

The output is in the trained non-CoT format (empty `<think>`/`<var>`, actions in `<answer>`), which confirms that the weights, tokenizer and chat template are consistent.
