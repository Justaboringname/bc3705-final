"""Task fine-tuning smoke test (gate-1 follow-up, option 1).

Question: if we fine-tune the original SmolLM2-360M on the synthetic variable-tracking task for
about 20 minutes, does two-hop accuracy on order 1 reach 80%+? And after fine-tuning, is order 1
easier than order 2 (the comparison the project is about)?

This is the TASK fine-tuning stage, so the loss is on the answer tokens only. The plan's
"plain LM loss, no distillation" rule applies to the architecture-conversion stage (A1-A3
continued training), not to this step.

What the script does:
1. Evaluates the model BEFORE fine-tuning with the same harness it uses afterwards, and prints a
   sanity line (one-hop at the shortest length should be well above chance; the gate-1 Colab
   run saw about 0.9 in v1). If the sanity check fails, don't trust the rest.
2. On CUDA, compares fp16 against fp32 scoring on a few items (gate-1 v2 used fp16 on a T4 and
   its one-hop scores dropped).
3. Fine-tunes with fp32 master weights + fp16 autocast + GradScaler on CUDA, stopping on a
   wall-clock limit, and logs tokens/s.
4. Evaluates AFTER fine-tuning twice: zero-shot (same format as training and within the training
   lengths; the 80% gate uses this one) and with the same in-context example as the
   before-eval (like-for-like comparison). Reports, per length: two-hop and one-hop accuracy for
   both orders with 95% intervals, and the paired order-1 minus order-2 difference.

Training lengths must cover the evaluation lengths (plan rule 2); the script refuses otherwise.
Use --model to run the same test on converted checkpoints (A2, A3) later.

Colab (T4) example:
    python training/task_finetune_test.py --model HuggingFaceTB/SmolLM2-360M --max-minutes 20
Local smoke test (tiny, just checks the code runs):
    python training/task_finetune_test.py --model HuggingFaceTB/SmolLM2-135M --train-lengths 128,256 \
        --eval-lengths 128,256 --max-steps 3 --grad-accum 2 --n-eval 6 --n-eval-onehop 4 --tag smoke
"""

import argparse
import copy
import json
import math
import os
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "eval"))
import vartrack as vt  # noqa: E402

EVAL_SEED_BASE = 10_000_000   # eval items use seeds >= this; training uses a separate RNG
FP16_CHECK_SEED_BASE = 20_000_000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M")
    p.add_argument("--train-lengths", default="256,512,1024,2048")
    p.add_argument("--eval-lengths", default="256,512,1024,2048")
    p.add_argument("--max-minutes", type=float, default=20.0, help="wall-clock limit for training")
    p.add_argument("--max-steps", type=int, default=0, help="optimizer-step limit (0 = none)")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=30, help="linear warmup, in optimizer steps")
    p.add_argument("--grad-accum", type=int, default=8, help="sequences per optimizer step")
    p.add_argument("--two-hop-frac", type=float, default=0.7, help="share of two-hop training items")
    p.add_argument("--n-eval", type=int, default=200, help="two-hop item pairs per length (each pair = order 1 + order 2)")
    p.add_argument("--n-eval-onehop", type=int, default=50, help="one-hop item pairs per length")
    p.add_argument("--eval-shots", type=int, default=1, help="in-context examples at eval (gate-1 v1 used 1)")
    p.add_argument("--eval-dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    p.add_argument("--fp16-check", type=int, default=40, help="items for the fp16-vs-fp32 check (CUDA/MPS only; 0 = skip)")
    p.add_argument("--skip-before", action="store_true", help="skip the before-fine-tuning eval (not recommended)")
    p.add_argument("--eval-only", action="store_true", help="run only the before-fine-tuning eval (harness check)")
    p.add_argument("--mps-fp32", action="store_true", help="on Apple GPUs, train in fp32 instead of bf16 autocast")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--tag", default="", help="name for output files (default: derived from model and time limit)")
    p.add_argument("--out-dir", default=os.path.join(REPO, "results"))
    p.add_argument("--save-dir", default="", help="save the fine-tuned model here (optional)")
    return p.parse_args()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


@torch.inference_mode()
def logits_at(model, prefix_ids, device):
    ids = torch.tensor([prefix_ids], device=device)
    return model(input_ids=ids, use_cache=False).logits[0, -1]


def eval_seed(hop, length, i):
    """Deterministic, collision-free seed per eval item (same items before and after fine-tuning)."""
    return EVAL_SEED_BASE + (hop * 100_000 + length) * 10_000 + i


def evaluate(model, tok, args, device, phase, raw_f, n_shots):
    """Score every eval cell. Same seeds before and after fine-tuning, so the items are identical."""
    model.eval()
    lengths = [int(x) for x in args.eval_lengths.split(",")]
    cells, diffs = {}, {}
    t0 = time.time()
    for hop, n_pairs in ((2, args.n_eval), (1, args.n_eval_onehop)):
        for L in lengths:
            per_order = {1: [], 2: []}
            for i in range(n_pairs):
                seed = eval_seed(hop, L, i)
                pair = vt.make_pair(tok, seed, hop, L, n_shots=n_shots)
                for order in (1, 2):
                    item = pair[order]
                    prefix, cand_tok, target = vt.candidate_split(tok, item)
                    r = vt.score(logits_at(model, prefix, device), cand_tok, target)
                    per_order[order].append(r["correct"])
                    if device.type == "mps" and i % 25 == 0:
                        torch.mps.empty_cache()
                    if raw_f:
                        raw_f.write(json.dumps({"phase": phase, **{k: item[k] for k in (
                            "seed", "order", "hop", "target_len", "test_tokens", "shot_tokens", "target")},
                            **r}) + "\n")
            for order in (1, 2):
                xs = per_order[order]
                k, n = sum(xs), len(xs)
                lo, hi = wilson(k, n)
                cells[f"hop{hop}_order{order}_len{L}"] = {"n": n, "acc": k / n if n else float("nan"), "lo": lo, "hi": hi}
            d = [a - b for a, b in zip(per_order[1], per_order[2])]
            if d:
                m = sum(d) / len(d)
                sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
                half = 1.96 * sd / math.sqrt(len(d))
                diffs[f"hop{hop}_len{L}"] = {"n": len(d), "diff": m, "lo": m - half, "hi": m + half}
    print(f"[{phase}] eval took {time.time() - t0:.0f}s")
    return {"cells": cells, "order1_minus_order2": diffs}


def print_table(res, lengths, title):
    print(f"\n## {title}")
    print("| length | two-hop (1) | two-hop (2) | (1) - (2), paired 95% CI | one-hop (1) | one-hop (2) |")
    print("|---|---|---|---|---|---|")
    c, d = res["cells"], res["order1_minus_order2"]
    fmt = lambda x: f"{x['acc']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}]"
    for L in lengths:
        dd = d.get(f"hop2_len{L}")
        ds = f"{dd['diff']:+.2f} [{dd['lo']:+.2f}, {dd['hi']:+.2f}]" if dd else "-"
        print(f"| {L} | {fmt(c[f'hop2_order1_len{L}'])} | {fmt(c[f'hop2_order2_len{L}'])} | {ds} | "
              f"{fmt(c[f'hop1_order1_len{L}'])} | {fmt(c[f'hop1_order2_len{L}'])} |")


@torch.inference_mode()
def fp16_check(model, tok, args, device):
    """Compare a pure-fp16 copy of the model (as gate-1 v2 likely ran it) with fp32 on the same items."""
    m16 = copy.deepcopy(model).half().eval()
    agree, correct32, correct16, max_gap, nonfinite, n = 0, 0, 0, 0.0, 0, 0
    L = max(int(x) for x in args.eval_lengths.split(","))
    for i in range(args.fp16_check):
        item = vt.make_pair(tok, FP16_CHECK_SEED_BASE + i, 1 + (i % 2), L, n_shots=args.eval_shots)[1 + (i // 2) % 2]
        prefix, cand_tok, target = vt.candidate_split(tok, item)
        r32 = vt.score(logits_at(model, prefix, device), cand_tok, target)
        l16 = logits_at(m16, prefix, device)
        nonfinite += int(not torch.isfinite(l16).all().item())
        r16 = vt.score(l16, cand_tok, target)
        agree += r32["pred"] == r16["pred"]
        correct32 += r32["correct"]
        correct16 += r16["correct"]
        max_gap = max(max_gap, max(abs(a - b) for a, b in zip(r32["cand_logprobs"], r16["cand_logprobs"])))
        n += 1
    del m16
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"items": n, "length": L, "same_prediction": agree / n, "acc_fp32": correct32 / n,
            "acc_fp16": correct16 / n, "items_with_nonfinite_fp16_logits": nonfinite,
            "max_abs_logprob_gap": max_gap}


def train(model, tok, args, device):
    lengths = [int(x) for x in args.train_lengths.split(",")]
    rng = random.Random(args.seed)
    noise_tokens = vt.n_tokens(tok, vt.NOISE + " ")
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    # On Apple GPUs (MPS), variable-length sequences make the caching allocator grow until the Mac
    # swaps (measured: ~350 tok/s). Gradient checkpointing + bf16 autocast + emptying the cache each
    # step keeps peak memory near 11 GB at ~1.7k tok/s for SmolLM2-360M on an M5 Max.
    mps_bf16 = device.type == "mps" and not args.mps_fp32
    if device.type in ("cuda", "mps"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    t0, step, tokens, loss_acc, since_log, log = time.time(), 0, 0, 0.0, 0, []
    while True:
        elapsed = time.time() - t0
        if elapsed > args.max_minutes * 60 or (args.max_steps and step >= args.max_steps):
            break
        lr = args.lr * min(1.0, (step + 1) / max(1, args.warmup))
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(args.grad_accum):
            ids, labels = vt.make_train_example(tok, rng, lengths, args.two_hop_frac, noise_tokens)
            ids_t = torch.tensor([ids], device=device)
            lab_t = torch.tensor([labels], device=device)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    loss = model(input_ids=ids_t, labels=lab_t).loss / args.grad_accum
                scaler.scale(loss).backward()
            elif mps_bf16:
                with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                    loss = model(input_ids=ids_t, labels=lab_t).loss / args.grad_accum
                loss.backward()
            else:
                loss = model(input_ids=ids_t, labels=lab_t).loss / args.grad_accum
                loss.backward()
            loss_acc += loss.item()
            tokens += len(ids)
        if use_amp:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if use_amp:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        if device.type == "mps":
            torch.mps.empty_cache()
        step += 1
        since_log += 1
        if step % args.log_every == 0 or step == 1:
            el = time.time() - t0
            mean_loss = loss_acc / since_log
            print(f"step {step:5d}  loss {mean_loss:.4f}  lr {lr:.2e}  {tokens / el:,.0f} tok/s  {el / 60:.1f} min")
            log.append({"step": step, "loss": mean_loss, "elapsed_s": el, "tokens": tokens})
            loss_acc, since_log = 0.0, 0
    el = time.time() - t0
    model.config.use_cache = True
    if device.type in ("cuda", "mps"):
        model.gradient_checkpointing_disable()
    if device.type == "mps":
        torch.mps.empty_cache()
    return {"steps": step, "tokens": tokens, "seconds": el, "tokens_per_s": tokens / el if el else 0.0, "log": log}


def main():
    args = parse_args()
    train_L = [int(x) for x in args.train_lengths.split(",")]
    eval_L = [int(x) for x in args.eval_lengths.split(",")]
    if max(eval_L) > max(train_L):
        sys.exit(f"Training lengths {train_L} must cover eval lengths {eval_L} (plan rule 2).")
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    tag = args.tag or f"{args.model.split('/')[-1]}-ft{int(args.max_minutes)}m-seed{args.seed}"
    os.makedirs(os.path.join(args.out_dir, "raw"), exist_ok=True)
    raw_path = os.path.join(args.out_dir, "raw", f"{tag}-items.jsonl")
    summary_path = os.path.join(args.out_dir, f"{tag}-summary.json")
    print(f"model {args.model}  device {device}  tag {tag}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).float().to(device)  # fp32 master weights
    summary = {"args": vars(args), "device": str(device)}

    with open(raw_path, "w") as raw_f:
        if device.type in ("cuda", "mps") and args.fp16_check:
            summary["fp16_check"] = fp16_check(model, tok, args, device)
            print("fp16 vs fp32 check:", summary["fp16_check"])

        eval_dtype = DTYPES[args.eval_dtype]

        def run_eval(phase, n_shots):
            if eval_dtype == torch.float32 or device.type != "cuda":
                return evaluate(model, tok, args, device, phase, raw_f, n_shots)
            with torch.autocast(device_type="cuda", dtype=eval_dtype):
                return evaluate(model, tok, args, device, phase, raw_f, n_shots)

        if not args.skip_before:
            summary["before"] = run_eval("before", args.eval_shots)
            print_table(summary["before"], eval_L, f"Before fine-tuning ({args.eval_shots}-shot)")
            short = min(eval_L)
            one = [summary["before"]["cells"][f"hop1_order{o}_len{short}"]["acc"] for o in (1, 2)]
            print(f"\nSanity: one-hop at {short} tokens before fine-tuning = {one[0]:.2f} (order 1), {one[1]:.2f} (order 2). "
                  "Chance is 0.25; gate-1 v1 saw about 0.9. If this is near chance, check the harness "
                  "before trusting anything below.")

        if args.eval_only:
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"\n--eval-only: stopping before training.\nsummary: {summary_path}\nper-item records: {raw_path}")
            return

        summary["train"] = train(model, tok, args, device)
        t = summary["train"]
        print(f"\ntrained {t['steps']} steps, {t['tokens']:,} tokens in {t['seconds'] / 60:.1f} min "
              f"({t['tokens_per_s']:,.0f} tok/s)")

        # Zero-shot matches the training format and stays within the training lengths: the gate uses it.
        summary["after_0shot"] = run_eval("after_0shot", 0)
        print_table(summary["after_0shot"], eval_L, "After fine-tuning (0-shot, same format as training; gate uses this)")
        if args.eval_shots:
            # Same prompts as the before-eval, for a like-for-like comparison. These prompts are longer
            # than the training items (the example adds ~170 tokens) and have a shape never trained on.
            summary["after"] = run_eval("after", args.eval_shots)
            print_table(summary["after"], eval_L, f"After fine-tuning ({args.eval_shots}-shot, comparable to the before table)")

    c, d = summary["after_0shot"]["cells"], summary["after_0shot"]["order1_minus_order2"]
    gate = all(c[f"hop2_order1_len{L}"]["acc"] >= 0.8 for L in eval_L)
    summary["gate_order1_two_hop_ge_0.8_all_lengths"] = gate
    print(f"\nGate (0-shot order-1 two-hop >= 0.80 at every eval length): {'PASS' if gate else 'FAIL'}")
    print("Order 1 easier than order 2 (paired CI above 0) at: "
          + (", ".join(str(L) for L in eval_L if d[f"hop2_len{L}"]["lo"] > 0) or "no length"))

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nsummary: {summary_path}\nper-item records: {raw_path}")

    if args.save_dir:
        model.save_pretrained(args.save_dir)
        tok.save_pretrained(args.save_dir)
        print(f"saved model to {args.save_dir}")


if __name__ == "__main__":
    main()
