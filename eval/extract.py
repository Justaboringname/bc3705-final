"""Answer extraction, parse status and the Math-Verify calls (protocol §5.6 steps 1-4, §5.10, §5.12 item 6).

Step 1, region (C.REGION):
  "after_think" (B0z, students, Ref): the text after the last `</think>`; the whole output if there is none
                (primary rule). The strict variant scores 0 when there is no `</think>`.
  "whole"       (B0, B0m): the whole output. The strict variant does not apply, so correct_strict = correct
                (eval/INTERFACES.md, Protocol question 5).
Step 2, answer (C.EXTRACTION):
  "last_boxed"  the last brace-balanced `\\boxed{...}` in the region, found by prep's own matcher
                (prep/common.py::last_boxed_span, the same matcher as the answer filter and C1k). Math-Verify gets
                only the string `\\boxed{X}`.
  "math_verify_default" (B0m): Math-Verify's default extraction on the whole output with
                boxed_match_priority=0, i.e. parse(output, [LatexExtractionConfig(boxed_match_priority=0),
                ExprExtractionConfig()]).
Step 3, scoring: verify(parse(g), parse("\\boxed{X}")), gold first, with Math-Verify's 5-second timeouts. It must
  run in the main thread of a process (signal.alarm); eval/score.py runs `grade` in worker processes through
  `worker_loop`. Math-Verify is imported only inside the functions that call it.
Step 4, parse_status: ok, no_box, unbalanced, parse_fail, timeout. Anything other than ok with verify == True
  scores 0. Definitions used here (the protocol names the statuses but does not define them):
  no_box      the region contains no `\\boxed{`;
  unbalanced  the region contains `\\boxed{` but no brace-balanced `\\boxed{...}` (e.g. a cut-off `\\boxed{10`);
  parse_fail  Math-Verify's parse() of the prediction returned nothing (an empty list), e.g. `\\boxed{}`;
              for B0m, parse() of the whole output returned nothing;
  timeout     a Math-Verify timeout happened while parsing the prediction or the gold or inside verify(), or
              the worker had to be killed (eval/score.py's hard limit);
  ok          otherwise.

All values checked against the installed math-verify 0.9.0 (src/math_verify/parser.py, grader.py, utils.py).
"""
from __future__ import annotations

import contextlib
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

THINK_CLOSE = "</think>"
BOXED_OPEN = C.P.BOXED                  # "\\boxed{", the token prep's matcher looks for

# Math-Verify 0.9.0 defaults, passed explicitly so a test can shorten them (parse: parsing_timeout=5,
# verify: timeout_seconds=5). Both are enforced with signal.alarm, so only in a process's main thread.
PARSE_TIMEOUT = 5
VERIFY_TIMEOUT = 5
# How Math-Verify 0.9.0 reports a timeout when raise_on_error=False: it logs a warning and returns [] / False.
MV_LOGGERS = ("math_verify.parser", "math_verify.grader")
TIMEOUT_MESSAGES = ("Timeout during parsing", "Timeout during comparison")

MODES = ("boxed", "b0m")                # how the prediction string is handed to parse()

# ---------------------------------------------------------------- step 1: region


def after_last_think(text: str) -> str | None:
    """The text after the last `</think>`, or None if the output has none (§5.6 step 1)."""
    i = text.rfind(THINK_CLOSE)
    return None if i == -1 else text[i + len(THINK_CLOSE):]


def primary_region(text: str, group: str) -> str:
    """§5.6 step 1, primary rule: after the last `</think>` for B0z, students and Ref, or the whole output if there
    is none; the whole output for B0 and B0m."""
    if C.REGION[group] == "whole":
        return text
    after = after_last_think(text)
    return text if after is None else after


def strict_region(text: str, group: str) -> str | None:
    """§5.6 step 1, strict variant: None (scores 0) when a template group's output has no `</think>`. For the
    whole-output groups (B0, B0m) it is the primary region (Protocol question 5)."""
    if C.REGION[group] == "whole":
        return text
    return after_last_think(text)

# ---------------------------------------------------------------- step 2: the last brace-balanced \boxed{}


def last_boxed(region: str) -> tuple[str, str] | None:
    """(`\\boxed{X}`, X) for the last brace-balanced `\\boxed{...}` in the region, or None (§5.6 step 2).
    The matcher is prep/common.py::last_boxed_span, so a cut-off last box falls back to an earlier complete one."""
    span = C.P.last_boxed_span(region)
    if span is None:
        return None
    s = region[span[0]:span[1]]
    return s, s[len(BOXED_OPEN):-1]


def later_open_box(region: str) -> bool:
    """True if a `\\boxed{` starts after the end of the box step 2 chose, i.e. the matcher fell back to an earlier box
    because the later one is not brace-balanced by its count. That happens for a box cut off at the length cap, and
    also for a LaTeX-balanced final box with an escaped brace, e.g. \\boxed{\\left\\{ x>0 \\right.}: prep's matcher
    counts \\{ and \\} as grouping braces. The literal reading ("our own brace matcher", the same as prep's) is kept;
    eval/score.py reports how often this happens (the "box_fallback" count; Protocol question)."""
    span = C.P.last_boxed_span(region)
    return span is not None and region.find(BOXED_OPEN, span[1]) != -1


def box_status(region: str) -> str | None:
    """"no_box" or "unbalanced" when step 2 finds no complete box, else None (Math-Verify decides the rest)."""
    if last_boxed(region) is not None:
        return None
    return "unbalanced" if BOXED_OPEN in region else "no_box"


@dataclass(frozen=True)
class Extraction:
    """What steps 1-2 found in one output. `status` is set when no Math-Verify call is needed (no_box, unbalanced);
    otherwise `mode` and `pred` say what to hand to parse()."""
    group: str
    has_close_think: bool          # the output text contains `</think>`
    region: str                    # the primary region
    strict_zero: bool              # the strict variant scores this output 0 (template group, no `</think>`)
    boxed: bool                    # step 2 found a complete \boxed{} in the region (the boxed-answer rate, §6.2)
    answer: str | None             # X of the last complete \boxed{X}; None for B0m and when there is none
    status: str | None             # "no_box" | "unbalanced" | None (= ask Math-Verify)
    mode: str | None               # "boxed" | "b0m" | None (no Math-Verify call)
    pred: str | None               # the string handed to parse(): "\\boxed{X}" or, for B0m, the whole output


def extract(output_text: str, group: str) -> Extraction:
    """§5.6 steps 1-2 for one output of a group."""
    if group not in C.GROUPS:
        raise ValueError(f"unknown group {group!r}; one of {C.GROUPS}")
    region = primary_region(output_text, group)
    has_think = THINK_CLOSE in output_text
    strict_zero = strict_region(output_text, group) is None
    found = last_boxed(region)
    if C.EXTRACTION[group] == "math_verify_default":
        return Extraction(group, has_think, region, strict_zero, found is not None, None, None, "b0m", output_text)
    if found is None:
        return Extraction(group, has_think, region, strict_zero, False, None, box_status(region), None, None)
    return Extraction(group, has_think, region, strict_zero, True, found[1], None, "boxed", found[0])

# ---------------------------------------------------------------- steps 3-4: Math-Verify


@dataclass(frozen=True)
class GradeItem:
    """One Math-Verify job. gold None = parse the prediction only (score-free health mode, §8)."""
    mode: str                      # "boxed" | "b0m"
    pred: str
    gold: str | None = None


@dataclass(frozen=True)
class GradeResult:
    status: str                    # "ok" | "parse_fail" | "timeout"
    verified: bool                 # verify(parse(gold), parse(pred)); False when it was not run
    extracted: str | None = None   # what parse() extracted from the prediction, as a string (used for B0m)
    gold_parsed: bool | None = None   # parse(gold) returned something; None when it was not run
    note: str | None = None        # "hard_timeout" | "worker_died" when eval/score.py had to kill the worker


class _TimeoutCounter(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.n = 0

    def emit(self, record):
        if record.getMessage().startswith(TIMEOUT_MESSAGES):
            self.n += 1


@contextlib.contextmanager
def count_timeouts():
    """Count Math-Verify timeouts without changing what parse() and verify() return. With raise_on_error=False,
    Math-Verify 0.9.0 turns a timeout into [] (parse) or False for that comparison (verify) and logs a warning;
    this handler counts those warnings. It also keeps them off stderr."""
    if logging.root.manager.disable >= logging.WARNING:
        raise ValueError("logging is disabled at WARNING level, so Math-Verify timeouts could not be detected")
    h = _TimeoutCounter()
    saved = []
    for name in MV_LOGGERS:
        lg = logging.getLogger(name)
        saved.append((lg, lg.level))
        if lg.getEffectiveLevel() > logging.WARNING:
            lg.setLevel(logging.WARNING)
        lg.addHandler(h)
    try:
        yield h
    finally:
        for lg, level in saved:
            lg.removeHandler(h)
            lg.setLevel(level)


def extraction_config(mode: str):
    """The extraction_config handed to parse() for the prediction. "boxed": Math-Verify's default
    [LatexExtractionConfig(), ExprExtractionConfig()] on "\\boxed{X}". "b0m": the default with
    boxed_match_priority=0 (§5.6 step 2; LatexExtractionConfig.boxed_match_priority, default 50, in 0.9.0)."""
    from math_verify import ExprExtractionConfig, LatexExtractionConfig
    if mode == "boxed":
        return [LatexExtractionConfig(), ExprExtractionConfig()]
    if mode == "b0m":
        return [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]
    raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def _as_text(parsed: list) -> str | None:
    """A string for what parse() extracted: the matched text Math-Verify keeps as its fallback string if there is
    one (stable across processes), else str() of the first parsed object."""
    if not parsed:
        return None
    for x in parsed:
        if isinstance(x, str):
            return x
    return str(parsed[0])


def grade(item: GradeItem) -> GradeResult:
    """§5.6 steps 3-4 for one prediction. Must run in the main thread of its process (Math-Verify's signal-based
    5-second timeouts). Every other argument is Math-Verify 0.9.0's default."""
    from math_verify import parse, verify
    with count_timeouts() as t:
        pred = parse(item.pred, extraction_config=extraction_config(item.mode), parsing_timeout=PARSE_TIMEOUT)
        extracted = _as_text(pred)
        if t.n:
            return GradeResult("timeout", False, extracted)
        if not pred:
            return GradeResult("parse_fail", False, None)
        if item.gold is None:
            return GradeResult("ok", False, extracted)
        gold = parse(item.gold, parsing_timeout=PARSE_TIMEOUT)
        ok = bool(gold) and bool(verify(gold, pred, timeout_seconds=VERIFY_TIMEOUT))
        if t.n:
            return GradeResult("timeout", False, extracted, bool(gold))
        return GradeResult("ok", ok, extracted, bool(gold))


def outcome(ex: Extraction, res: GradeResult | None) -> dict:
    """The score-row fields of §5.6 for one output: extracted_answer, parse_status, correct (primary rule),
    correct_strict (strict variant) and boxed. `res` is None exactly when `ex.status` is already set."""
    if (ex.status is None) == (res is None):
        raise ValueError("a Math-Verify result is needed exactly when extraction found something to parse")
    status = ex.status if res is None else res.status
    correct = int(res is not None and status == "ok" and res.verified)
    answer = ex.answer if ex.mode != "b0m" else (res.extracted if res is not None else None)
    return {"extracted_answer": answer, "parse_status": status, "correct": correct,
            "correct_strict": 0 if ex.strict_zero else correct, "boxed": ex.boxed}


def grade_item_for(ex: Extraction, gold: str | None) -> GradeItem | None:
    """The Math-Verify job an extraction needs, or None (no_box, unbalanced)."""
    if ex.mode is None:
        return None
    return GradeItem(ex.mode, ex.pred, gold)

# ---------------------------------------------------------------- worker processes (used by eval/score.py)


def worker_loop(conn, fn=grade) -> None:
    """Body of one scoring worker process: receive (index, item), send back (index, True, fn(item)) or
    (index, False, error text). fn runs in this process's main thread, as Math-Verify's timeouts need.
    A None message ends the loop."""
    for name in MV_LOGGERS:                 # timeouts are counted by count_timeouts, not printed
        logging.getLogger(name).propagate = False
    while True:
        msg = conn.recv()
        if msg is None:
            return
        i, item = msg
        try:
            out = (i, True, fn(item))
        except Exception as e:  # noqa: BLE001  (reported to the parent, which stops)
            out = (i, False, f"{type(e).__name__}: {e}")
        conn.send(out)
