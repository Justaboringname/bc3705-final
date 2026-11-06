# research-tooling.md: software-stack facts for the BC3705 distillation protocol

Last updated: 2026-11-05 (all lookups done 2026-11-05, America/New_York)
Agent: TOOLING. Scope: Unsloth, TRL, vLLM, Qwen3 model facts, Math-Verify, lm-eval Minerva prompt, MATH-500 / GSM8K, Kaggle / Colab limits.
Raw downloads: kept in the research session's scratch folder (`tooling-raw/`), not committed.
Test scripts: `.../protocol-wf/scripts/` (mv_test.py, mv_test2.py, render_minerva.py, count_tokens.py), run in an isolated venv `.../protocol-wf/venv-eval` (Python 3.12, math-verify 0.9.0, lm-eval 0.4.13 [math]).
Every curl used `-A "Mozilla/5.0 (research-bot)"`. No email or name was sent anywhere.

Labels: VERIFIED = read in a primary source or reproduced locally. INFERRED = my arithmetic or reasoning from verified facts. UNVERIFIED = could not confirm.

---

## 0. Pin table (what the protocol should freeze)

| Item | Pin | Date / note | Source |
|---|---|---|---|
| Student base | `Qwen/Qwen3-4B-Base` @ `906bfd4b4dc7f14ee4320094d8b41684abff8539` | lastModified 2025-07-26 | `curl https://huggingface.co/api/models/Qwen/Qwen3-4B-Base` |
| Post-trained reference | `Qwen/Qwen3-4B` @ `1cfa9a7208912126459214e8b04321603b3df60c` | lastModified 2025-07-26 | `curl https://huggingface.co/api/models/Qwen/Qwen3-4B` |
| Eval set | `HuggingFaceH4/MATH-500` @ `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`; `test.jsonl` sha256 `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132` | lastModified 2025-12-15 | HF API + `shasum -a 256 test.jsonl` |
| Secondary eval | `openai/gsm8k` @ `740312add88f781978c0658806c59bc2815b9866` | lastModified 2026-03-23 | `curl https://huggingface.co/api/datasets/openai/gsm8k` |
| Trainer | `unsloth==2026.11.2`, `unsloth_zoo==2026.11.2` (latest; 1 day old) | PyPI upload 2026-11-04 | `https://pypi.org/pypi/unsloth/json` |
| Inference | `vllm==0.33.0` (latest) | PyPI upload 2026-11-02 | `https://pypi.org/pypi/vllm/json` |
| Grader | `math-verify[antlr4_11_0]==0.9.0` (pulls `latex2sympy2_extended==1.11.0`) | PyPI 2026-01-10; GitHub main `ba3d3aaff23b` | `https://pypi.org/pypi/math-verify/json` |
| Prompt reference | `lm-eval[math]==0.4.13` (git tag v0.4.13 -> commit `ddd67220430a2470529f25fd5c05a576ca1057a0`; annotated tag object `eb4678c3...`), task `minerva_math500`, task version 3.1 | PyPI 2026-08-31; `curl https://api.github.com/repos/EleutherAI/lm-evaluation-harness/git/tags/eb4678c395c2c1f157d462b8f3a09831160c861a` | `https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/v0.4.13/lm_eval/tasks/minerva_math/minerva_math_algebra.yaml` |

Joint dependency window. This is resolved from PyPI `requires_dist`. I did not install-test it.
- vllm 0.33.0 requires `torch==2.14.0`, `transformers>=5.16.1,<5.21.0`, `flashinfer-python==0.7.2.post1`, Python 3.11-3.14. Wheels are Linux only (manylinux x86_64 / aarch64).
- unsloth 2026.11.2 requires `torch>=2.4.0,<2.15.0`, `transformers>=4.52.4,<=5.17.0` (with some versions excluded), `trl>=0.18.2,<=1.15.0` (`!=0.19.0`), `datasets>=3.4.1,<5.0.0` (excluding `4.0.*`, `4.1.0`, `4.4.*`, `4.5.0`), `bitsandbytes>=0.45.5` (`!=0.46.0`, `!=0.48.0`), `peft>=0.18.0`, and `xformers` on Linux/Windows x86_64. unsloth_zoo 2026.11.2 additionally pulls `cut_cross_entropy` and `torchao>=0.13.0`.
- Intersection, if one env must hold both: torch 2.14.0, transformers 5.16.1-5.17.0, trl <=1.15.0, datasets <=4.8.5. All of these versions exist on PyPI (checked in `pypi_*.json`). INFERRED: two separate envs (train env, eval env) are simpler and safer.
- Latest PyPI versions are above Unsloth's caps: transformers 5.22.1, trl 1.17.1, datasets 5.1.0, torch 2.15.0. A bare `pip install -U` would therefore break Unsloth. My own `venv-eval` resolved datasets 5.1.0, which is fine for lm-eval but not for Unsloth.

---

## 1. Qwen3 model facts

### 1.1 Qwen3-4B-Base config.json (rev 906bfd4b...)
Source: `curl -sL https://huggingface.co/Qwen/Qwen3-4B-Base/resolve/906bfd4b4dc7f14ee4320094d8b41684abff8539/config.json`
- `vocab_size` = **151,936**. `max_position_embeddings` = **32,768**. `rope_theta` = 1,000,000. `rope_scaling` = null.
- hidden_size 2560, intermediate_size 9728, num_hidden_layers 36, num_attention_heads 32, num_key_value_heads 8, head_dim 128, tie_word_embeddings true, torch_dtype bfloat16, transformers_version 4.51.0.
- `bos_token_id` = `eos_token_id` = 151643 (`<|endoftext|>`).
- Parameters: BF16 4,022,468,096 (HF API `safetensors.total`). The card says 4.0B total and 3.6B non-embedding.
- Card (rev pinned): "Context Length: 32,768". With `transformers<4.51.0` you get `KeyError: 'qwen3'`. Source: `.../Qwen3-4B-Base/resolve/906bfd.../README.md`.
- generation_config.json: `do_sample: false`, **`max_new_tokens: 2048`**, eos 151643. See pitfall P1. Source: `.../Qwen3-4B-Base/resolve/906bfd.../generation_config.json`.
- tokenizer_config.json: eos = pad = `<|endoftext|>`, bos None, `model_max_length` 131072. 26 added tokens, ids 151643-151668, including `<|im_start|>`=151644, `<|im_end|>`=151645, `<think>`=151667, `</think>`=151668. The base tokenizer **does** ship the Qwen3 ChatML chat template, which contains `enable_thinking` and `<think>` logic. Source: `.../Qwen3-4B-Base/resolve/906bfd.../tokenizer_config.json`.
- `tokenizers` reports `get_vocab_size(with_added_tokens=True)` = 151,665. The embedding matrix has 151,936 rows, so it is padded beyond the tokenizer. Command: `venv-eval/bin/python -I scripts/count_tokens.py tok/tokenizer.json ...`.

### 1.2 Qwen3-4B (post-trained) (rev 1cfa9a72...)
Sources: config.json, generation_config.json and README.md at `https://huggingface.co/Qwen/Qwen3-4B/resolve/1cfa9a7208912126459214e8b04321603b3df60c/...`
- Same architecture as the base. `max_position_embeddings` = **40,960**. `eos_token_id` = 151645.
- generation_config: temperature 0.6, top_p 0.95, top_k 20, do_sample true, eos [151645, 151643], pad 151643.
- **Thinking mode** (`enable_thinking=True`, the default): "use `Temperature=0.6`, `TopP=0.95`, `TopK=20`, and `MinP=0` ... **DO NOT use greedy decoding**, as it can lead to performance degradation and endless repetitions." (README Best Practices.)
- **Non-thinking** (`enable_thinking=False`): Temperature=0.7, TopP=0.8, TopK=20, MinP=0.
- `presence_penalty` can be set between 0 and 2 against endless repetition. A higher value may cause language mixing.
- **Output length:** "We recommend using an output length of 32,768 tokens for most queries ... for math and programming competitions ... 38,912 tokens."
- Math prompt: include "Please reason step by step, and put your final answer within \boxed{}."
- How to toggle: `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True|False)`. Soft switches `/think` and `/no_think` work only when enable_thinking=True. With enable_thinking=False the template injects an empty `<think>\n\n</think>\n\n` (verified in the template text).
- Deployment line on the card: `vllm>=0.8.5` or `sglang>=0.4.6.post1`. The card's vLLM example uses the old flags `--enable-reasoning --reasoning-parser deepseek_r1`. vLLM 0.33.0 docs list parser `qwen3` instead (see 3.6).
- Qwen3 tech report (arXiv 2505.09388, HTML v1) eval settings: thinking T=0.6 / top-p 0.95 / top-k 20; non-thinking T=0.7 / top-p 0.8 / top-k 20 / presence penalty 1.5; max output 32,768 (38,912 for AIME). Source: `curl https://arxiv.org/html/2505.09388v1`, text search "sampling temperature".

### 1.3 Reference scores (sanity anchors, not our protocol)
Source: Qwen3 tech report HTML v1. Columns were mapped from the flattened table text, where header order equals value order.
- Table 7: **Qwen3-4B-Base MATH = 54.10, GSM8K = 87.79**. The report lists the base settings as "GSM8K (4-shot, CoT), MATH (4-shot, CoT)". These are on **full MATH, not MATH-500**, and the exact prompt is not given. Not directly comparable to our MATH-500 number.
- Table 17: Qwen3-4B (Thinking) **MATH-500 = 97.0**.
- Table 18: Qwen3-4B (Non-thinking) **MATH-500 = 84.8**.

### 1.4 Unsloth mirrors of the base (if used)
HF API, `https://huggingface.co/api/models/<id>`:
- `unsloth/Qwen3-4B-Base` @ `0573b584bc6b32adc84bb9c91bf9b71bea71fc40`. Differences from the official config.json: `pad_token_id` 151654 (`<|vision_pad|>`), `bos_token_id` None, `unsloth_fixed: true`, transformers 4.51.3. Tokenizer pad = `<|vision_pad|>`, model_max_length 32768.
- `unsloth/Qwen3-4B-Base-unsloth-bnb-4bit` @ `b2df1c74f36a88893924e1a21eeb17b8e788e75a`: "dynamic" NF4 + double-quant, compute dtype bf16. Several modules are kept unquantized: lm_head, layers 0/1/2/4/6 mlp, layers 0/1/3 self_attn.
- `unsloth/Qwen3-4B-Base-bnb-4bit` @ `4959fd9c78cf32e755866ee3b823a4134b4678df` (plain bnb-4bit).
- The Unsloth Qwen3 (4B) GRPO notebook loads `unsloth/Qwen3-4B-Base` with `use_gradient_checkpointing="unsloth"`. Source: `https://raw.githubusercontent.com/unslothai/notebooks/main/nb/Qwen3_(4B)-GRPO.ipynb`.
- INFERRED recommendation: load the official repo id at the pinned revision with `load_in_4bit=True` so the base identity is exact, and record which repo was used. If a mirror is used, record its sha.

---

## 2. Unsloth (training)

- **Qwen3 support:** "Unsloth also now supports fine-tuning and Reinforcement Learning (RL) of Qwen3 and Qwen3 MOE models". "Qwen3 (14B) fits comfortably in a Google Colab 16GB VRAM Tesla T4 GPU." The guide links a Qwen3 (4B) notebook that starts from **Qwen3-4B Base** ("Enabling reasoning in Qwen3 (Base)"). It also suggests 75% reasoning / 25% non-reasoning data to *retain* reasoning when fine-tuning a reasoning model. Our student is a base model, so that advice does not apply directly. Source: `https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune.md`.
- **GPU support (Unsloth Core):** "Minimum CUDA Capability 7.0 (V100, T4, Titan V, RTX 20 & 50, A100, H100, L40 etc)". Works on Linux and Windows. Source: `https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md`.
- **VRAM guidance (official):** the QLoRA minimums table has **3B = 3.5 GB, 7B = 5 GB, 8B = 6 GB**. There is no 4B row and no context length given. It says "these numbers are the absolute minimum" and suggests batch size 1-3 if you OOM. Same source.
- **Context-length benchmark (official):** Llama 3.1 (8B) 4-bit QLoRA, all linear layers, r=32, bs=1, padded sequences. Max context on a **12 GB GPU = 21,848 tokens with Unsloth** vs 932 for HF+FA2. On 16 GB it is 40,724. Source: `https://unsloth.ai/docs/basics/unsloth-benchmarks.md`.
  - INFERRED, not verified: Qwen3-4B QLoRA at 4,096 tokens, bs=1, on the 12 GB RTX 3060 should fit well. It is a smaller model than the 8B benchmark at about 1/5 of that context. But the vocab is larger (151,936 vs 128,256), and fp32 logits for 4,096 x 151,936 come to about 2.5 GB if materialized whole (4096*151936*4 B). Chunked CE avoids that. **Measure it** with a 5-step smoke test logging `torch.cuda.max_memory_allocated()`.
- **Fused / chunked cross-entropy:** "fused and chunked cross-entropy loss ... dynamic sequence chunking ... chunk size is chosen automatically at runtime based on available VRAM". Smaller contexts use more VRAM (fewer chunks) by design. unsloth_zoo depends on `cut_cross_entropy` (Apple CCE), per PyPI requires_dist. The benchmarks page credits "gradient checkpointing algorithm + Apple's CCE algorithm". Sources: `https://unsloth.ai/docs/blog/500k-context-length-fine-tuning.md`, `https://pypi.org/pypi/unsloth-zoo/json`.
- **Gradient checkpointing mode:** `use_gradient_checkpointing = "unsloth"` (options True / False / "unsloth"). "We recommend 'unsloth' as it reduces memory usage by an extra 30%". It offloads activations to CPU RAM and adds at most about 0.1% overhead with the CUDA-streams update. Optional `unsloth_tiled_mlp=True` in `from_pretrained`: about 1.3x step time, only useful when seq_len > hidden_size (2560). Sources: `https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide.md`, 500K blog above.
- **Hyperparameter guidance (vendor):** LR 2e-4 starting point for LoRA/QLoRA. 1-3 epochs. r 16 or 32. alpha = r or 2r. dropout 0. weight decay 0.01. warmup 5-10%. linear or cosine schedule. Target all of q,k,v,o,gate,up,down. Same LoRA guide.
- **Train on responses only:** `from unsloth.chat_templates import train_on_responses_only`, then `trainer = train_on_responses_only(trainer, instruction_part=..., response_part=...)`. It masks instruction labels to -100. The current unsloth-zoo main signature also has `force_match=True`, `last_response_only=False`, `mask_out_tokens=None` (e.g. `["</think>"]`), and **auto-detects both parts from the chat template if neither is given**. Docs examples cover Llama-3 and Gemma markers. For Qwen ChatML the markers would be `<|im_start|>user\n` and `<|im_start|>assistant\n`. That last part is INFERRED from the template: use auto-detect or check the printed parts. Sources: LoRA guide section "Training on completions only"; `https://raw.githubusercontent.com/unslothai/unsloth-zoo/main/unsloth_zoo/dataset_utils.py` (main, not tag-pinned).
- **Windows / WSL2:** Unsloth Core on Windows offers Conda (native), Docker, or WSL ("Method #3 - WSL": `wsl.exe --install Ubuntu-24.04`, then torch cu130 + `pip install unsloth`). The native-Windows example log shows "NVIDIA GeForce RTX 3060 ... Max memory: 12.0 GB. Platform: Windows" and "CUDA: 8.6 ... Bfloat16 = TRUE" with `dataset_num_proc = 1`. Warning in the doc: "vLLM does not support Windows directly but only via WSL or Linux." Source: `https://unsloth.ai/docs/get-started/install/windows-installation.md`. The README pip path for Linux/WSL is `uv pip install unsloth --torch-backend=auto` with Python 3.13. Source: `https://raw.githubusercontent.com/unslothai/unsloth/main/README.md`.
- **Mac (Yihan's M5 Max):** Unsloth docs say "Mac: Training, MLX and GGUF inference are ALL supported" for Unsloth Studio / Desktop. The same page's Unsloth Core section says "Apple/Silicon/MLX is in the works". unsloth_zoo 2026.11.2 pins `mlx==0.32.4` and `mlx-lm<=0.32.2,>=0.31.3` on darwin-arm64, and its `train_on_responses_only` dispatches to an `MLXTrainer`. So an MLX training path exists. It is a different numerics backend (no bitsandbytes NF4 QLoRA path on Mac in requires_dist). INFERRED: do not mix Mac-trained adapters into the main N-sweep.
- **Version:** PyPI latest `unsloth 2026.11.2` (2026-11-04). The release cadence is every 2-4 days: 2026.10.6 on 10-15, .7 on 10-19, .8 on 10-23, .9 on 10-26, .10 on 10-28, .11 on 10-30, 2026.11.1 on 11-03, .2 on 11-04. GitHub "v0.1.9xx-beta" releases are Studio/Desktop builds, not the pip library version. Recommendation: pin the exact pair `unsloth==X unsloth_zoo==X` that passes your smoke test and `pip freeze` it. Source: `https://pypi.org/pypi/unsloth/json`, `https://api.github.com/repos/unslothai/unsloth/releases`.

### 2.1 TRL (used under Unsloth), pinned to v1.15.0 (Unsloth's cap)
Sources: `https://raw.githubusercontent.com/huggingface/trl/v1.15.0/docs/source/sft_trainer.md` and `.../trl/trainer/sft_config.py`
- `SFTConfig.max_length` default = **1024**. Sequences are truncated unless you set 4096 (or None). See pitfall P5.
- Default `learning_rate` = 2e-5, `packing` = False, `completion_only_loss` = None. That means True by default for prompt-completion datasets: "By default, the trainer computes the loss on the completion tokens only".
- `assistant_only_loss=True` needs `{% generation %}` in the template. "For known model families (e.g. Qwen3), TRL automatically patches the template".
- "Some base models, like those from Qwen, have a predefined chat template ... it is necessary to align the EOS token with the chat template ... specify `eos_token` in [`SFTConfig`]; for example, for `Qwen/Qwen2.5-1.5B`, one should set `eos_token="<|im_end|>"`."

---

## 3. vLLM (inference / eval)

Sources: `https://raw.githubusercontent.com/vllm-project/vllm/v0.33.0/...` (tag object `3a4d82f5...`)
- **Minimum version with Qwen3:** v0.8.4 (2025-04-14) release notes: "Support Qwen3 and Qwen3MoE (#15289)". v0.8.5 (2025-04-28): "Day 0 support for Qwen3 ... fixes fp8 weight loading". The Qwen3-4B card recommends `vllm>=0.8.5`. Source: `https://api.github.com/repos/vllm-project/vllm/releases/tags/v0.8.4` and `/v0.8.5`.
- **T4 (CC 7.5):** `docs/getting_started/installation/gpu.cuda.inc.md`: "GPU: compute capability 7.5 or higher (e.g., T4, RTX20xx, A100, L4, H100, B200, etc.)". V100 (7.0) is no longer listed. Binaries are built with CUDA 12.9 by default; 12.8 and 13.0 variants exist.
- **fp16 only on T4:** `vllm/platforms/cuda.py` gives supported dtypes on CC <8.0 as [float16, float32]. bf16 raises "Bfloat16 is only supported on GPUs with compute capability of at least 8.0 ... use float16 ... --dtype=half". RTX 3060 is CC 8.6 (Unsloth Windows log), so bf16 works there.
- **Attention backend on T4:** `flash_attn.py` `supports_compute_capability` is `>= 8.0`. `flashinfer.py` is temporarily `>= 8.0` because FlashInfer "is currently broken on SM75 (Turing)" (flashinfer issue #3620). `triton_attn.py` returns True. So on T4 v0.33.0 will use **TRITON_ATTN**. This is INFERRED from the selection code, not observed in a log.
- **Tensor parallel on 2x T4:** TP is supported in general (`tensor_parallel_size=2`). Qwen3-4B has 32 Q heads and 8 KV heads, both divisible by 2. But the docs say: "if the model fits on a single GPU, distributed inference is probably unnecessary". Without NVLink they recommend pipeline parallelism over TP. Data parallel (`--data-parallel-size`) is also available. Source: `docs/serving/parallelism_scaling.md`, `docs/serving/data_parallel_deployment.md`. INFERRED: fp16 4B weights are about 8 GB on a 16 GB T4, so two independent processes (`CUDA_VISIBLE_DEVICES=0` / `=1`, each taking half the problems) is simplest. A Kaggle TP=2 run is UNVERIFIED.
- **WSL2:** "vLLM does not support Windows natively. To run vLLM on Windows, you can use the Windows Subsystem for Linux (WSL) ..." Requirements: OS Linux, Python 3.11-3.14. Source: `docs/getting_started/installation/gpu.md`. The docs note WSL assigns 50% of RAM by default (relevant to source builds only).
- **Apple Silicon:** the docs now point to **vLLM-Metal**, a community-maintained plugin using MLX that works with `mlx-community` models. So the task brief's "Mac: no vLLM" is roughly right for upstream vLLM CUDA kernels, but a Metal plugin exists. It is untested here, so do not rely on it for the protocol. Source: `docs/getting_started/installation/gpu.apple.inc.md`.
- **LoRA serving:** `LLM(..., enable_lora=True)` + `LoRARequest(name, id, path)`. `max_lora_rank` default = **16**, allowed {1, 8, 16, 32, 64, 128, 256, 320, 512}. `max_loras` default 1. So an r=32 adapter needs `max_lora_rank=32`, or merge the adapter first. Source: `docs/features/lora.md`, `vllm/config/lora.py`.
- **Thinking toggle in vLLM:** reasoning parser `qwen3`. "The reasoning feature for the Qwen3 series is enabled by default. To disable it, you must pass `enable_thinking=False` in your `chat_template_kwargs`". It can also be set server-wide with `--default-chat-template-kwargs`. Source: `docs/features/reasoning_outputs.md`.
- **Generation-config defaults:** `ModelConfig.generation_config` default "auto" loads the model's generation_config.json. "If `max_new_tokens` is specified in generation config, then it sets a server-wide limit on the number of output tokens for all requests." `--generation-config vllm` uses neutral defaults. `override_generation_config` merges overrides. In offline `LLM.generate`, the model defaults are used only when `sampling_params is None`. Source: `vllm/config/model.py` lines ~358-369 and `get_diff_sampling_param`, `vllm/entrypoints/llm.py` `get_default_sampling_params`.
- **Reproducibility:** "vLLM does not guarantee the reproducibility of the results by default, for the sake of performance." The default `seed` is 0, which sets the per-worker RNG. But a repeatable run also needs either deterministic scheduling (offline only: `VLLM_ENABLE_V1_MULTIPROCESSING=0`) or batch invariance (`VLLM_BATCH_INVARIANT=1`). Even then, "vLLM only provides reproducibility when it runs on the same hardware and the same vLLM version." **Batch invariance needs CC >= 8.0**, so on T4 only the multiprocessing=0 route exists. Source: `docs/usage/reproducibility.md`, `docs/features/batch_invariance.md`.
- **Version:** latest 0.33.0 (2026-11-02). Previous: 0.32.0 (10-18), 0.31.0 (10-05). Source: `https://pypi.org/pypi/vllm/json`.

---

## 4. Standard base-model MATH prompt (Minerva 4-shot, lm-eval `minerva_math` / `minerva_math500`)

Sources: lm-eval main commit `9fd734a220d1b7cabe626add57c96af1d2cca30f` (2026-08-28). `utils.py` is byte-identical to tag `v0.4.13` (checked with `diff`).
- Files: `https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/tasks/minerva_math/utils.py`, `minerva_math_algebra.yaml`, `minerva_math500.yaml`.
- `minerva_math500.yaml`: `include: minerva_math_algebra.yaml`, `dataset_path: HuggingFaceH4/MATH-500`, `test_split: test`, `training_split: null`.
- Template: `doc_to_text = "Problem:\n" + problem + "\n\nSolution:"`. Few-shot target = the full `solution`. `target_delimiter=" "`, `fewshot_delimiter="\n\n"`, `num_fewshot: 4`, sampler `first_n` over the 4 hard-coded examples in `list_fewshot_samples()`. The examples are the domain of sqrt(x-2)/sqrt(5-x) -> [2,5); det(AB)=24; Terrell weights -> 16; a/b = -2/3. Each solution ends with `\nFinal Answer: The final answer is $X$. I hope it is correct.`
- Generation: `until: ["Problem:"]`, `do_sample: false`, `temperature: 0` (greedy).
- Metrics: `exact_match` extracts with regex `Final Answer: The final answer is(.*?). I hope it is correct.`, applies Minerva normalization, then sympy equivalence. `math_verify` is `verify(gold=parse(doc["solution"]), target=parse(generation))`. The gold `answer` is recomputed from the last `\boxed{}` of `solution`.
- Changelog: v3.1 (28-Aug-2026) restored `\\` row separators in the two `align*` few-shot blocks and fixed tuple/interval/thousands-comma scoring. "Scores shift slightly relative to 3.0". So **report the task version (3.1)**.
- The few-shot source cited in the README is Lewkowycz et al. 2022 (Minerva), arXiv 2206.14858.
- **Rendered exactly (VERIFIED locally):** `venv-eval/bin/python -I scripts/render_minerva.py` builds `task.fewshot_context(doc0, num_fewshot=4)` for MATH-500 doc 0. The prompt starts `'Problem:\nFind the domain of the expression  $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.\n\nSolution: The expressions inside...'` and ends `'...\n\nProblem:\nConvert the point $(0,3)$ ... $0 \\le \\theta < 2 \\pi.$\n\nSolution:'`. Full text saved at `.../protocol-wf/minerva_math500_doc0_prompt.txt`.
- Token counts with the Qwen3-4B-Base tokenizer (`scripts/count_tokens.py`): 4-shot prompt for doc 0 = **690 tokens**. MATH-500 problem lengths: median 50, p95 201, max 791. MATH-500 reference solutions: median 165, p95 594, max 1,389.
- **lm-eval default `max_gen_toks` = 256** (`lm_eval/defaults.py: DEFAULT_MAX_GEN_TOKS = 256`; vllm backend `max_gen_toks: int = 256`). The minerva yaml does not override it. See pitfall P4.

---

## 5. Math-Verify (grader)

Sources: `https://github.com/huggingface/Math-Verify` README (main), `src/math_verify/parser.py` and `grader.py` at commit `ba3d3aaff23b` (2026-01-10; pyproject `version = "0.9.0"`), `https://pypi.org/pypi/math-verify/json`
- Install: `pip install math-verify[antlr4_13_2]` (or `[antlr4_11_0]` / `[antlr4_9_3]`). "We recommend always specifying the antlr4 runtime". lm-eval[math] pins `antlr4-python3-runtime==4.11` plus `math_verify[antlr4_11_0]`, so use **antlr4_11_0** if lm-eval shares the env. Import name: `math_verify`.
- API: `from math_verify import parse, verify`. Call `verify(gold, answer)`, and "Order here is important!" because it is asymmetric.
  - `parse(pred, extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()], fallback_mode="first_match", extraction_mode="any_match", parsing_timeout=5, raise_on_error=False)`.
  - `verify(gold, target, float_rounding=6, numeric_precision=15, strict=True, allow_set_relation_comp=False, timeout_seconds=5, raise_on_error=False)`.
- `\boxed` handling: `LatexExtractionConfig.boxed_match_priority` default 50. Lower is matched first: 0 = highest, -1 = disable. The `final answer is ... I hope` pattern has priority 0. "if multiple matches occur, those appearing last are chosen first". Normalization `boxed="all"` (default in the extraction config) extracts boxed content and **joins multiple nearby boxed answers with commas**. The README advises: "instructing the model to output the answer in a `\boxed{}` environment and set `boxed_match_priority` to 0". LaTeX must sit inside a math environment (`$...$`, `\[...\]`, `\boxed{}` etc.) to be extracted.
- Threading: `parse` and `verify` use `signal.alarm`. In a non-main thread they error unless `parsing_timeout=None` / `timeout_seconds=None`. Then you must enforce timeouts yourself, e.g. with a process pool.
- **Local tests (VERIFIED):** `venv-eval/bin/python -I scripts/mv_test.py` and `mv_test2.py`.
  - These all verify True: `$\frac{1}{2}$` vs `\boxed{0.5}`; the MATH-500 row 0 tuple `\left( 3, \frac{\pi}{2} \right)` vs `\boxed{(3, \frac{\pi}{2})}`; gold `$10$` vs Minerva "Final Answer: The final answer is $10$. I hope it is correct."; gold `$10$` vs plain "the answer is 10"; intervals `[2,5)`; gold `x \in [2,5)` vs pred `[2,5)`; `\text{(C)}` vs `\boxed{C}`.
  - Two boxed answers close together (`\boxed{7} wait, recheck: \boxed{10}`) parse to the set {7, 10} and verify **False**, even with `boxed="last"` and priority 0.
  - Two boxed answers more than 70 characters apart: the **last** one is used, so it verifies True if the last is right and False if the last is wrong.
  - An unclosed `\boxed{10` (truncated generation) parses to [] and scores False.
  - The gold string must be in a LaTeX env: wrap MATH-500 `answer` as `"$" + answer + "$"`, or parse the full `solution` as lm-eval does.

---

## 6. Datasets

### MATH-500 (`HuggingFaceH4/MATH-500` @ 6e4ed1a2...)
- Fields: `problem` (str), `solution` (str), `answer` (str), `subject` (str), `level` (int64), `unique_id` (str). One split `test`, 500 rows. Files: `README.md`, `eval.yaml`, `test.jsonl`. No license in the card metadata. Source: `curl https://datasets-server.huggingface.co/info?dataset=HuggingFaceH4/MATH-500`, HF API.
- Card: "a subset of 500 problems from the MATH benchmark that OpenAI created in their Let's Verify Step by Step paper" (source split in github.com/openai/prm800k).
- Local tally of `test.jsonl`. Level counts: 1:43, 2:90, 3:105, 4:128, 5:134. Subject counts: Algebra 124, Intermediate Algebra 97, Prealgebra 82, Number Theory 62, Precalculus 56, Geometry 41, Counting & Probability 38. All 500 `solution`s contain `\boxed`. Example `unique_id`: `test/precalculus/807.json`.
- The repo's `eval.yaml` (inspect-ai) uses a different 0-shot prompt ("...Therefore, the final answer is: $\boxed{ANSWER}$. I hope it is correct..."), 4 epochs, pass@1. That is not the Minerva prompt, so don't mix them.

### GSM8K (`openai/gsm8k` @ 740312ad...)
- Configs `main` and `socratic`. Fields `question`, `answer`. Splits train 7,473 / test 1,319. License MIT. The answer ends with `#### <number>` and contains `<<...>>` calculator annotations. Source: `curl https://datasets-server.huggingface.co/info?dataset=openai/gsm8k` and `/first-rows?...config=main&split=test`.

---

## 7. Compute platforms

### Kaggle
These pages are JS-rendered (curl returns an empty shell), so I read them with a browser and `document.body.innerText`. Fetched 2026-11-05.
- `https://www.kaggle.com/docs/efficient-gpu-usage`: "You can use up to a quota limit per week of GPU. The quota resets weekly and is 30 hours or sometimes higher depending on demand and resources". It also says "Interactive sessions remain active until they reach the 60 minute idle timeout limit." This page mentions only P100.
- `https://www.kaggle.com/docs/notebooks` ("At time of writing"):
  - "12 hours execution time for CPU and GPU notebook sessions and 9 hours for TPU notebook sessions".
  - "20 Gigabytes of auto-saved disk space (/kaggle/working)".
  - T4 x2 spec: "2 Nvidia Tesla T4 GPUs, 4 CPU cores, 29 Gigabytes of RAM". P100: 1 GPU, 4 cores, 29 GB.
  - "While editing a Notebook, you are provided with 20 minutes of idle time for your interactive session."
  - "Save & Run All" must finish within 12 h.
  - Images update "about every two weeks".
  - Colab Pro / Pro+ link gives +15 / +30 extra Kaggle GPU h/week (promotion).

### Colab (free)
- `https://research.google.com/colaboratory/faq.html` (WebFetch): "notebooks can run for at most 12 hours". "Colab does not publish these limits". "access to expensive resources like GPUs is heavily restricted". Runtimes time out when idle.

---

## 8. Pitfalls the protocol should pin down (each traced to a source above)

- **P1. 2,048-token cap from the base generation_config.** `Qwen3-4B-Base/generation_config.json` has `max_new_tokens: 2048`. Under vLLM `generation_config="auto"` this "sets a server-wide limit" in the server. In offline `LLM.generate` it is the default only when `sampling_params=None`. INFERRED, not checked: a merged/saved fine-tune that copies this file would inherit it. I did not check what Unsloth/PEFT merge writes. Fix: `generation_config="vllm"` or `override_generation_config={"max_new_tokens": <budget>}`, plus explicit `SamplingParams(max_tokens=...)`. Whether anything else enforces it offline when you pass your own params is UNVERIFIED; check the warning log line "Default vLLM sampling parameters have been overridden by ...".
- **P2. EOS / stop tokens depend on the training format.** Base eos = 151643 `<|endoftext|>`. ChatML turn end = 151645 `<|im_end|>`. The official base tokenizer has pad == eos, while the Unsloth mirror uses pad `<|vision_pad|>` 151654. If pad == eos and the collator masks pad positions in labels, the model may never learn to stop (INFERRED, standard HF behaviour). TRL says to set `eos_token="<|im_end|>"` for Qwen base models trained with the chat template. At eval time pass `stop_token_ids=[151645, 151643]` (and the `"Problem:"` stop string for the Minerva format). Otherwise generation runs to the length limit.
- **P3. Prompt format must match between training and eval.** Options are (a) the Minerva plain format `Problem:\n...\n\nSolution:` (matches the standard base eval) or (b) ChatML via the base tokenizer's template. The template contains the `enable_thinking` branch, which injects an empty think block when False. Pick one per experiment and keep it fixed across all N.
- **P4. lm-eval defaults truncate CoT.** `max_gen_toks=256` by default, and MATH-500 reference solutions already have p95 594 tokens. Set `--gen_kwargs max_gen_toks=<budget>` or model_args `max_gen_toks`. `exact_match` needs the literal "Final Answer: The final answer is ... I hope it is correct." line, so distilled outputs without it score 0 by construction. Use `math_verify` as the cross-condition metric. INFERRED: greedy decoding (the task default) may cause repetition loops in long distilled CoT. Qwen's "DO NOT use greedy decoding" warning is stated for the post-trained Qwen3 in thinking mode, not for a distilled base model, so this is an analogy. Log the repetition and truncation rate per condition.
- **P5. TRL `max_length` default 1024.** Set `max_length=4096` (and Unsloth `max_seq_length=4096`). Otherwise the <=4,096-token COT samples are silently cut at 1,024.
- **P6. Hardware / dtype confound.** T4 = fp16 + Triton attention + no batch invariance. RTX 3060 (CC 8.6) = bf16 capable and inside both the FLASH_ATTN (>=8.0) and FlashInfer (8.0-12.1) ranges in v0.33.0 (`sed -n 694,706p vllm_be_flashinfer.py`). Fix one eval device and dtype for every condition, and report it. On T4 offline, use `VLLM_ENABLE_V1_MULTIPROCESSING=0` for deterministic scheduling. Training dtype also differs: bf16 on the 3060, fp16 on T4/Colab.
- **P7. vLLM LoRA rank.** `max_lora_rank` defaults to 16. Set it to your r (e.g. 32) or merge adapters before eval.
- **P8. Math-Verify edge cases.** Wrap gold in `$...$`. Multiple nearby `\boxed{}` become a set and fail. Truncated `\boxed{` fails. Use `parsing_timeout=None` inside threads and enforce your own timeout.
- **P9. Dependency drift.** Unsloth caps transformers <=5.17.0, trl <=1.15.0, datasets <5.0, torch <2.15. Use separate train/eval envs and save `pip freeze` for each.

---

## 9. UNVERIFIED / conflicting items

- UNVERIFIED: Unsloth peak VRAM for Qwen3-4B QLoRA at 4,096 tokens on 12 GB. There is no official number. Neighbours: the requirements table (3B 3.5 GB, 7B 5 GB, no context given) and the 8B QLoRA benchmark (21,848 max context on 12 GB, bs=1, r=32). Needs a smoke test.
- UNVERIFIED: whether Kaggle's weekly GPU quota is charged per session-hour or per GPU-hour for "T4 x2". Kaggle's current default Python version (vLLM 0.33 needs >= 3.11). Whether vLLM 0.33 + TP=2 actually runs on Kaggle T4 x2.
- UNVERIFIED: the actual attention backend chosen on T4. Code says TRITON_ATTN; no runtime log was observed.
- UNVERIFIED: Unsloth 2026.11.2 install on WSL2 + RTX 3060. The docs show native Windows on an RTX 3060 with an older Unsloth (2026.1.4).
- CONFLICT: Kaggle idle timeout is 20 min (notebooks page) vs 60 min (efficient-gpu-usage page). The latter page mentions only P100.
- CONFLICT: Unsloth requirements page says "Mac: Training ... supported" (Studio/Desktop) but "Apple/Silicon/MLX is in the works" for Core.
- NOTE: Math-Verify GitHub tag `1.0.0` is dated 2025-02-04 and is older than PyPI 0.9.0 (2026-01-10). Pin the PyPI version and commit `ba3d3aaff23b`, not the tag name.
- NOTE: the unsloth-zoo `train_on_responses_only` signature was read from `main`, not from the 2026.11.2 tag.
- NOTE: Qwen3 report MATH 54.10 for the base is full MATH 4-shot CoT with an unspecified prompt. It is not MATH-500 and not lm-eval minerva.
- DISCLOSURE (write scope):
  - Nothing under `~/Projects` was opened or written.
  - All files were written under `.../scratchpad/protocol-wf/`: tooling-raw/, scripts/, venv-eval/, tok/, hf-cache/ (HF_HOME redirected there for the lm-eval render), minerva_math500_doc0_prompt.txt and this file.
  - pip used its default user cache outside protocol-wf while installing into venv-eval.
  - The desktop browser pane only *read* two Kaggle docs pages. There were no clicks, forms or logins.
  - No `rm` was run.
