"""Generation engines for the evaluation line (protocol §5.3, §5.8, §5.10).

Three engines share one small interface, so eval/generate.py and eval/measure_r.py never touch vLLM directly:

  VllmEngine     the real engine: vLLM 0.33.0 offline `LLM.generate`, generation_config="vllm", token-id prompts,
                 one request per sample, LoRA for students (§5.3). The only engine allowed on MATH-500.
  FakeEngine     deterministic outputs from the prompt hash and the seed, for tests. It copies vLLM's output
                 shape and stop rules (below), so the row rule of generate.py is exercised by the tests.
  HfDebugEngine  transformers on MPS or CPU, for harness debugging on DEV only (§5.10). It refuses MATH-500
                 and stamps engine "hf-debug" in every row.

vLLM, torch, transformers models and PEFT are imported inside the class that needs them, never at module level,
so this module imports on the Mac without any of them.

What a vLLM 0.33.0 output looks like (read at the v0.33.0 tag; what FakeEngine copies):
- `CompletionOutput.token_ids` contains the stop token when generation stops on the EOS or a `stop_token_ids`
  entry: `v1/core/sched/utils.py::check_stop` appends it, and `v1/engine/detokenizer.py::update` puts the id it
  skipped for detokenization back (L107-129).
- `stop_reason` is None for the EOS (checked first in `check_stop`), the token id for a `stop_token_ids` entry,
  and the string for a stop string (`v1/engine/output_processor.py` L825-830).
- On a stop-string match the tokens up to and including the one that completes the string stay in `token_ids`;
  later tokens are dropped and the text is cut before the string (`detokenizer.py` L132-153).
- `finish_reason` is one of "stop", "length", "abort", "error", "repetition" (`v1/engine/__init__.py` L37).
- The EOS is the engine tokenizer's `eos_token_id` (`renderers/base.py::get_eos_token_id`, L444-451).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

REQUIREMENTS = ROOT / "eval" / "requirements-eval.txt"
DTYPES = {"half": "float16", "float32": "float32"}     # vLLM dtype argument -> row `dtype` (§5.8)
VLLM_FINISH_REASONS = ("stop", "length", "abort", "error", "repetition")
# SamplingParams keyword arguments this code passes (names checked in vllm/sampling_params.py at v0.33.0, L285-386;
# logit_bias L409, deviation 3)
SAMPLING_KEYS = frozenset({"n", "seed", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "max_tokens",
                           "min_tokens", "stop", "stop_token_ids", "ignore_eos", "logit_bias"})
# vLLM 0.33.0's V2 model runner rejects a request with more logit_bias entries than this
# (vllm/v1/worker/gpu/sample/logit_bias.py L21, L78-85); SamplingParams.verify does not check it
MAX_LOGIT_BIAS_ENTRIES = 1024
# vLLM log lines the §5.12 checklist reads (items 2 and 5)
KV_LINE_RE = re.compile(r"KV cache size: .* tokens.*Maximum concurrency", re.S)
OVERRIDE_LINE = "sampling parameters have been overridden"
RUNNER_LINE_RE = re.compile(r"Using (V\d+) Model Runner")       # gpu_worker.py: which model runner serves the run


def vllm_pin(path: Path = REQUIREMENTS) -> str:
    """The vLLM version pinned in eval/requirements-eval.txt (§4.1). A day-1 fallback pin is edited there only."""
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"\s*vllm==([0-9][0-9A-Za-z.+-]*)\s*", line)
        if m:
            return m.group(1)
    raise ValueError(f"{path}: no 'vllm==<version>' line")

# ---------------------------------------------------------------- requests, outputs, config


@dataclass(frozen=True)
class GenRequest:
    """One request: prompt token ids (§5.2 "Token ids, not strings") and SamplingParams keyword arguments."""
    prompt_ids: tuple[int, ...]
    sampling: dict = field(hash=False, compare=True)


UNREPORTED = "unreported"      # GenOutput.logit_bias_sha256 of an engine that does not say what it submitted


@dataclass
class GenOutput:
    """The fields of vLLM's CompletionOutput that the raw rows keep (§11), plus the bias_sha256 of the logit_bias of
    the request object the engine actually submitted (deviation 3, row 4's M2); UNREPORTED from test stand-ins."""
    text: str
    token_ids: list[int]
    finish_reason: str | None
    stop_reason: int | str | None
    logit_bias_sha256: str | None = UNREPORTED


@dataclass(frozen=True)
class EngineConfig:
    """Everything that decides how the engine is built (§5.3 "Engine", "Engine memory", "LoRA ... serving", §5.8).

    group: B0 | B0z | B0m | Ref | student; it fixes the weights (C.model_for) and the LoRA and memory settings.
    max_model_len: from C.max_model_len over the whole dataset being generated (§5.3).
    dtype: "half" (fp16, the default on T4) or "float32" (only under the §5.8 fallback).
    enforce_eager, tensor_parallel_size: the Ref retries of §5.3, in that order.
    pipeline_parallel_size / tensor_parallel_size: the §5.8 fp32 fallback across both T4s.
    gpu_memory_utilization: None keeps vLLM's default (0.92) for every group but Ref, as on Kaggle. A value is for
    a GPU whose display already holds memory (the lab RTX 3060, INTERFACES reading 47); it only sizes the KV cache.
    Ref always uses C.REF_GPU_MEMORY_UTILIZATION (§5.3)."""
    group: str
    max_model_len: int
    dtype: str = "half"
    lora_dir: str | None = None
    lora_name: str | None = None
    enforce_eager: bool = False
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    gpu_memory_utilization: float | None = None

    def __post_init__(self):
        C._check_group(self.group)
        if self.dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {tuple(DTYPES)}, got {self.dtype!r}")
        if (self.group == "student") != (self.lora_dir is not None):
            raise ValueError("a LoRA adapter directory is given for students, and only for students (§5.3)")
        if self.tensor_parallel_size < 1 or self.pipeline_parallel_size < 1:
            raise ValueError("parallel sizes must be >= 1")
        if self.gpu_memory_utilization is not None:
            if self.group == "Ref":
                raise ValueError("Ref's gpu_memory_utilization is fixed by §5.3; do not override it")
            if not 0.5 <= self.gpu_memory_utilization <= 0.95:
                raise ValueError(f"gpu_memory_utilization must be in [0.5, 0.95], got {self.gpu_memory_utilization}")

    @property
    def row_dtype(self) -> str:
        return DTYPES[self.dtype]

    def llm_kwargs(self) -> dict:
        """The exact keyword arguments of `vllm.LLM(...)` (§5.3). EngineArgs names checked in
        vllm/engine/arg_utils.py and LLM.__init__ in vllm/entrypoints/llm.py at v0.33.0."""
        model, revision = C.model_for(self.group)
        kw = {"model": model, "revision": revision, "tokenizer_revision": revision, **C.ENGINE_KWARGS,
              "max_model_len": self.max_model_len}
        kw["dtype"] = self.dtype
        if self.group == "student":
            kw.update(C.LORA_KWARGS)                          # max_lora_rank 64: the default 16 is too small (P7)
        if self.group == "Ref":
            kw["gpu_memory_utilization"] = C.REF_GPU_MEMORY_UTILIZATION
        elif self.gpu_memory_utilization is not None:
            kw["gpu_memory_utilization"] = self.gpu_memory_utilization
        if self.enforce_eager:
            kw["enforce_eager"] = True
        if self.tensor_parallel_size > 1:
            kw["tensor_parallel_size"] = self.tensor_parallel_size
        if self.pipeline_parallel_size > 1:
            kw["pipeline_parallel_size"] = self.pipeline_parallel_size
        return kw


def check_sampling(sampling: dict) -> None:
    """Every request is one sample: n = 1 (§5.3 "Seeds"), and only the keyword names this code verified."""
    unknown = set(sampling) - SAMPLING_KEYS
    if unknown:
        raise ValueError(f"unknown SamplingParams keys {sorted(unknown)}")
    if sampling.get("n", 1) != 1:
        raise ValueError("one request per sample: n must be 1 (§5.3)")
    if not isinstance(sampling.get("max_tokens"), int):
        raise ValueError("max_tokens must be given as an int")
    lb = sampling.get("logit_bias")
    if lb is not None:
        if not isinstance(lb, dict) or not lb:
            raise ValueError("logit_bias must be a non-empty dict {token id: bias}, or absent")
        if len(lb) > MAX_LOGIT_BIAS_ENTRIES:
            raise ValueError(f"logit_bias has {len(lb)} entries; vLLM 0.33.0's V2 runner accepts at most "
                             f"{MAX_LOGIT_BIAS_ENTRIES}")
        if not all(isinstance(k, int) and not isinstance(k, bool) for k in lb):
            raise ValueError("logit_bias keys must be int token ids")


def model_runner(lines) -> str | None:
    """"V1" or "V2" from vLLM's "Using V2 Model Runner" log line, None if absent."""
    for ln in lines:
        m = RUNNER_LINE_RE.search(ln)
        if m:
            return m.group(1)
    return None


class Engine:
    """The interface generate.py uses. Subclasses set name, row_dtype, device_name, eos_token_id, max_model_len."""
    name: str = "engine"
    row_dtype: str = "none"
    device_name: str = "none"
    eos_token_id: int | None = None
    max_model_len: int = 0
    is_real: bool = False                  # only the vLLM engine may generate on MATH-500 (guard iii)
    cap_check: bool = True                 # run the §5.3 output-cap assertion (4,096 tokens) on this engine

    def get_tokenizer(self):
        raise NotImplementedError

    def generate(self, requests: list[GenRequest]) -> list[GenOutput]:
        raise NotImplementedError

    def sampling_view(self, sampling: dict) -> dict:
        """The SamplingParams the engine builds from these keyword arguments, as plain values (§5.12 items 4 and 8).
        `logit_bias_sha256` is computed from the built object's logit_bias, because vLLM's repr leaves it out."""
        check_sampling(sampling)
        return {"repr": repr(sorted(sampling.items())), **{k: sampling.get(k) for k in sorted(SAMPLING_KEYS)},
                "logit_bias_sha256": C.bias_sha256(sampling.get("logit_bias"))}

    def log_lines(self) -> list[str]:
        return []

    def kv_cache_info(self) -> dict:
        """§5.12 item 5. Engines without a KV cache report "n/a"."""
        return {"applicable": False}

    def info(self) -> dict:
        return {"engine": self.name, "dtype": self.row_dtype, "device": self.device_name,
                "eos_token_id": self.eos_token_id, "max_model_len": self.max_model_len}

# ---------------------------------------------------------------- stdout capture (vLLM log lines)


class LineTee(io.TextIOBase):
    """Writes through to a stream and keeps the lines vLLM logs. vLLM's "vllm" logger writes to sys.stdout
    (VLLM_LOGGING_STREAM, vllm/envs.py L863) with propagate=False and is re-configured inside LLM(), so a logging
    handler could be dropped; replacing sys.stdout before `import vllm` catches the lines either way."""

    KEEP = re.compile(r"KV cache size|Maximum concurrency|overridden|attention backend|Using .*backend|"
                      r"Model Runner|max_model_len|WARNING|ERROR", re.I)

    def __init__(self, stream, tail: int = 400):
        super().__init__()
        self._stream = stream
        self._partial = ""
        self.kept: list[str] = []
        self.tail: deque[str] = deque(maxlen=tail)

    def write(self, s: str) -> int:
        self._stream.write(s)
        self._partial += s
        *lines, self._partial = self._partial.split("\n")
        for line in lines:
            self.tail.append(line)
            if self.KEEP.search(line) and len(self.kept) < 2000:
                self.kept.append(line)
        return len(s)

    def flush(self) -> None:
        self._stream.flush()

    def fileno(self) -> int:
        return self._stream.fileno()

    def isatty(self) -> bool:
        return self._stream.isatty()

    @property
    def encoding(self):
        return getattr(self._stream, "encoding", "utf-8")


def install_stdout_tee() -> LineTee:
    if not isinstance(sys.stdout, LineTee):
        sys.stdout = LineTee(sys.stdout)
    return sys.stdout

# ---------------------------------------------------------------- vLLM


class VllmEngine(Engine):
    """vLLM 0.33.0 offline engine (§5.3). Built only on Kaggle T4; never constructed in the unit tests."""
    is_real = True

    def __init__(self, cfg: EngineConfig, *, cuda_visible_devices: str | None = None,
                 expect_version: str | None = None):
        os.environ.update(C.ENGINE_ENV)                       # VLLM_ENABLE_V1_MULTIPROCESSING=0 (§5.3 determinism)
        if cuda_visible_devices is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        self.cfg = cfg
        self.tee = install_stdout_tee()
        import vllm
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        want = expect_version or vllm_pin()
        if vllm.__version__ != want:
            raise ValueError(f"vllm {vllm.__version__} is installed, eval/requirements-eval.txt pins {want} (§4.1)")
        self.version = vllm.__version__
        self.name = f"vllm=={self.version}"
        self.row_dtype = cfg.row_dtype
        self.llm = LLM(**cfg.llm_kwargs())
        got = self.llm.llm_engine.model_config.max_model_len
        if got != cfg.max_model_len:
            raise ValueError(f"vLLM runs with max_model_len {got}, {cfg.max_model_len} was asked for (§5.3)")
        self.max_model_len = got
        self.lora = LoRARequest(cfg.lora_name or "adapter", 1, cfg.lora_dir) if cfg.lora_dir else None
        self.eos_token_id = self.llm.get_tokenizer().eos_token_id
        import torch
        n = torch.cuda.device_count()
        self.device_name = " + ".join(torch.cuda.get_device_name(i) for i in range(n)) if n else "none"
        self.torch_version = torch.__version__
        self.cuda_version = torch.version.cuda

    def get_tokenizer(self):
        return self.llm.get_tokenizer()

    def sampling_view(self, sampling: dict) -> dict:
        from vllm import SamplingParams
        check_sampling(sampling)
        sp = SamplingParams(**sampling)
        return {"repr": repr(sp), **{k: getattr(sp, k) for k in sorted(SAMPLING_KEYS)},
                "logit_bias_sha256": C.bias_sha256(getattr(sp, "logit_bias", None))}

    def generate(self, requests: list[GenRequest]) -> list[GenOutput]:
        from vllm import SamplingParams, TokensPrompt
        for r in requests:
            check_sampling(r.sampling)
        prompts = [TokensPrompt(prompt_token_ids=list(r.prompt_ids)) for r in requests]
        params = [SamplingParams(**r.sampling) for r in requests]      # a fresh object per request
        # no progress bar: a 12 h session would fill the log with it; generate.py logs each shard instead
        outs = self.llm.generate(prompts, params, use_tqdm=False, lora_request=self.lora)
        if len(outs) != len(requests):
            raise ValueError(f"vLLM returned {len(outs)} outputs for {len(requests)} requests")
        res = []
        for o, sp in zip(outs, params):
            if len(o.outputs) != 1:
                raise ValueError(f"request {o.request_id}: {len(o.outputs)} completions, expected 1 (n = 1)")
            c = o.outputs[0]
            res.append(GenOutput(c.text, list(c.token_ids), c.finish_reason, c.stop_reason,
                                 C.bias_sha256(getattr(sp, "logit_bias", None))))   # the object submitted
        return res

    def log_lines(self) -> list[str]:
        return list(self.tee.kept)

    def kv_cache_info(self) -> dict:
        """The "KV cache size: N tokens, Maximum concurrency for M tokens per request: Xx" line
        (v1/core/kv_cache_utils.py L1147-1153) and the values the same function stores in cache_config.
        Whether the in-process engine core shares this cache_config object is UNVERIFIED, so both are kept."""
        cc = self.llm.llm_engine.vllm_config.cache_config
        return {"applicable": True,
                "log_lines": [ln for ln in self.tee.kept if KV_LINE_RE.search(ln)],
                "kv_cache_size_tokens": getattr(cc, "kv_cache_size_tokens", None),
                "kv_cache_max_concurrency": getattr(cc, "kv_cache_max_concurrency", None)}

    def info(self) -> dict:
        return {**super().info(), "vllm": self.version, "torch": self.torch_version, "cuda": self.cuda_version,
                "llm_kwargs": self.cfg.llm_kwargs(), "lora": bool(self.lora),
                "model_runner": model_runner(self.tee.kept),
                "env": {k: os.environ.get(k) for k in (*C.ENGINE_ENV, "CUDA_VISIBLE_DEVICES")}}

# ---------------------------------------------------------------- fake (tests)

FAKE_STOP_STRING_IDS = (1001, 1002)     # the "tokens" that complete a stop string in a fake output


def fake_output(req: GenRequest, max_model_len: int, eos_id: int) -> GenOutput:
    """A deterministic stand-in for vLLM's output: the same (prompt ids, seed) always gives the same output.
    It obeys max_tokens, min_tokens, ignore_eos, stop_token_ids, stop strings and max_model_len the way
    vLLM 0.33.0 does (module docstring): one of an EOS stop, a stop-token stop, a stop-string stop or a length stop."""
    s = req.sampling
    check_sampling(s)
    sha = C.bias_sha256(s.get("logit_bias"))
    key = hashlib.sha256(json.dumps([list(req.prompt_ids), s.get("seed")]).encode()).hexdigest()
    rng = random.Random(int(key[:16], 16))
    cap = min(s["max_tokens"], max_model_len - len(req.prompt_ids))
    if cap < 1:
        raise ValueError(f"prompt of {len(req.prompt_ids)} tokens leaves no room under max_model_len {max_model_len}")
    min_tokens = s.get("min_tokens", 0) or 0
    stops = list(s.get("stop") or [])
    end_ids = list(dict.fromkeys(list(s.get("stop_token_ids") or []) + ([] if s.get("ignore_eos") else [eos_id])))
    body = lambda n: [rng.randrange(100, 150_000) for _ in range(n)]
    text = lambda ids: f"fake {key[:12]} {len(ids)} tokens"
    mode = rng.randrange(8)
    if mode <= 4 and end_ids and cap - 1 >= min_tokens:
        ids = body(rng.randint(min_tokens, min(cap - 1, min_tokens + 40)))
        end = rng.choice(end_ids)
        reason = None if (end == eos_id and not s.get("ignore_eos")) else end
        return GenOutput(text(ids), ids + [end], "stop", reason, sha)
    if mode <= 6 and stops and cap - len(FAKE_STOP_STRING_IDS) > min_tokens:
        ids = body(rng.randint(min_tokens + 1, min(cap - len(FAKE_STOP_STRING_IDS), min_tokens + 40)))
        return GenOutput(text(ids), ids + list(FAKE_STOP_STRING_IDS), "stop", rng.choice(stops), sha)
    ids = body(cap)
    return GenOutput(text(ids), ids, "length", None, sha)


class FakeEngine(Engine):
    """Deterministic engine for the tests (and DEV dry runs): text and ids from sha256(prompt ids, seed).
    `crash_after_calls` makes generate() raise after that many calls, to test resume."""
    name = "fake"

    def __init__(self, cfg: EngineConfig, tokenizer=None, *, eos_token_id: int | None = None,
                 crash_after_calls: int | None = None):
        self.cfg = cfg
        self.tok = tokenizer
        self.max_model_len = cfg.max_model_len
        self.row_dtype = "none"
        self.device_name = "none"
        if eos_token_id is None:
            eos_token_id = getattr(tokenizer, "eos_token_id", None) or C.STOP_TOKEN_IDS[cfg.group][0]
        self.eos_token_id = eos_token_id
        self.crash_after_calls = crash_after_calls
        self.calls = 0
        self.seen: list[GenRequest] = []

    def get_tokenizer(self):
        return self.tok

    def generate(self, requests: list[GenRequest]) -> list[GenOutput]:
        self.calls += 1
        if self.crash_after_calls is not None and self.calls > self.crash_after_calls:
            raise RuntimeError(f"fake engine: simulated crash on call {self.calls}")
        self.seen += requests
        return [fake_output(r, self.max_model_len, self.eos_token_id) for r in requests]

# ---------------------------------------------------------------- transformers (DEV debugging only)


def hf_postprocess(new_ids: list[int], tok, *, stop_strings, end_ids, eos_id: int, cap: int) -> GenOutput:
    """Turn transformers' generated ids into a vLLM-shaped output: a final EOS or stop id stays in token_ids and is
    left out of the text; a stop string ends the text before it and keeps the ids up to the one completing it;
    otherwise "length". Text is decoded with skip_special_tokens=True, vLLM's default (sampling_params.py L380)."""
    if new_ids and new_ids[-1] in end_ids:
        last = new_ids[-1]
        return GenOutput(tok.decode(new_ids[:-1], skip_special_tokens=True), list(new_ids), "stop",
                         None if last == eos_id else last)
    full = tok.decode(new_ids, skip_special_tokens=True)
    for n in range(1, len(new_ids) + 1) if any(s in full for s in stop_strings) else ():
        text = tok.decode(new_ids[:n], skip_special_tokens=True)   # first token whose text completes a stop string
        hits = [(text.find(s), s) for s in stop_strings if s in text]
        if hits:
            at, s = min(hits)
            return GenOutput(text[:at], list(new_ids[:n]), "stop", s)
    reason = "length" if len(new_ids) >= cap else "stop"
    return GenOutput(full, list(new_ids), reason, None)


class HfDebugEngine(Engine):
    """transformers on MPS (or CPU) for harness debugging on DEV only (§5.10). Never used for a reported run:
    it refuses MATH-500 before torch is imported, and every row says engine "hf-debug". The §5.3 output-cap
    assertion is about vLLM's generation_config, so it is not run here (4,096 tokens in fp32 on MPS is slow)."""
    name = "hf-debug"
    cap_check = False

    def __init__(self, cfg: EngineConfig, *, dataset: str, device: str | None = None, torch_dtype: str = "float32"):
        if dataset != "dev":
            raise ValueError(f"the hf-debug engine is for DEV harness debugging only (§5.10), not {dataset!r}")
        if cfg.tensor_parallel_size > 1 or cfg.pipeline_parallel_size > 1:
            raise ValueError("the hf-debug engine runs on one device")
        import torch
        from transformers import AutoModelForCausalLM
        self.torch = torch
        self.cfg = cfg
        self.tok = C.load_tokenizer(C.tokenizer_kind(cfg.group))
        self.device_name = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.row_dtype = torch_dtype
        model_id, revision = C.model_for(cfg.group)
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=getattr(torch, torch_dtype))
        if cfg.lora_dir:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, cfg.lora_dir)
        self.model = model.to(self.device_name).eval()
        self.eos_token_id = self.tok.eos_token_id
        self.max_model_len = cfg.max_model_len

    def get_tokenizer(self):
        return self.tok

    def generate(self, requests: list[GenRequest]) -> list[GenOutput]:
        torch = self.torch
        outs = []
        for r in requests:
            s = r.sampling
            check_sampling(s)
            cap = min(s["max_tokens"], self.max_model_len - len(r.prompt_ids))
            end_ids = list(dict.fromkeys(list(s.get("stop_token_ids") or []) +
                                         ([] if s.get("ignore_eos") else [self.eos_token_id])))
            # ignore_eos: forbid the end ids until the cap, so the output has exactly `cap` tokens
            min_new = cap if s.get("ignore_eos") else (s.get("min_tokens") or 0)
            kw = {"do_sample": True, "temperature": s.get("temperature", 1.0), "top_p": s.get("top_p", 1.0),
                  "top_k": s.get("top_k", 0) or None, "max_new_tokens": cap, "min_new_tokens": min_new,
                  "eos_token_id": end_ids or [self.eos_token_id], "pad_token_id": C.PAD_ID}
            if s.get("min_p"):
                kw["min_p"] = s["min_p"]
            if s.get("logit_bias"):        # deviation 3: added to the logits before the temperature/top-k/top-p warpers
                kw["sequence_bias"] = {(int(t),): float(b) for t, b in s["logit_bias"].items()}
            if s.get("stop"):
                kw.update(stop_strings=list(s["stop"]), tokenizer=self.tok)
            torch.manual_seed(s.get("seed") or 0)
            ids = torch.tensor([list(r.prompt_ids)], device=self.device_name)
            with torch.no_grad():
                out = self.model.generate(ids, attention_mask=torch.ones_like(ids), **kw)
            new = out[0, ids.shape[1]:].tolist()
            out = hf_postprocess(new, self.tok, stop_strings=list(s.get("stop") or []), end_ids=end_ids,
                                 eos_id=self.eos_token_id, cap=cap)
            out.logit_bias_sha256 = C.bias_sha256(s.get("logit_bias"))
            outs.append(out)
        return outs

# ---------------------------------------------------------------- factory

BACKENDS = ("vllm", "fake", "hf-debug")


def make_engine(backend: str, cfg: EngineConfig, *, dataset: str, tokenizer=None,
                cuda_visible_devices: str | None = None) -> Engine:
    """Build an engine. Guard (iii) is checked again here: only vLLM generates on MATH-500 (§5.10)."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    C.check_backend(backend, dataset)
    if backend == "vllm":
        return VllmEngine(cfg, cuda_visible_devices=cuda_visible_devices)
    if backend == "hf-debug":
        return HfDebugEngine(cfg, dataset=dataset)
    return FakeEngine(cfg, tokenizer)
