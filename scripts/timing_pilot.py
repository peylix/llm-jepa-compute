"""Measure per-step training cost of baseline vs. LLM-JEPA and extrapolate full runs.

Runs a few optimizer steps of each training configuration at the paper's
global batch (128 by default), then times evaluate.py generation on a subset
of the test set. Run from the repo root on any GPU machine:

    python scripts/timing_pilot.py --dataset synth
    python scripts/timing_pilot.py --configs regular,jepa_additive_mask --steps 12

Results go to results/timing/<dataset>-<timestamp>.json.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa_hpml.env import collect_run_info  # noqa: E402
from jepa_hpml.upstream import DATASETS_DIR, UPSTREAM_DIR  # noqa: E402

JEPA_ARGS = ["--last_token", "-2", "--lbd", "1.0", "--predictors", "1"]
CONFIGS = {
    "regular": ["--regular"],
    "jepa_3pass": JEPA_ARGS,
    "jepa_additive_mask": [*JEPA_ARGS, "--additive_mask"],
}


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument(
        "--force-right-padding",
        action="store_true",
        help="Pass through to jepa_hpml.train; needed for left-padding mirrors.",
    )
    p.add_argument("--dataset", default="synth", help="synth, turk, gsm8k or spider.")
    p.add_argument(
        "--configs",
        default=",".join(CONFIGS),
        help="Comma-separated subset of: " + ", ".join(CONFIGS),
    )
    p.add_argument(
        "--lora", action="store_true", help="Time LoRA instead of full fine-tuning."
    )
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument(
        "--grad-accum",
        type=int,
        default=32,
        help="Default 32 gives the paper's global batch of 128 on one GPU.",
    )
    p.add_argument(
        "--epochs", type=int, default=4, help="Epochs of the run being extrapolated."
    )
    p.add_argument(
        "--steps", type=int, default=8, help="Optimizer steps per configuration."
    )
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument(
        "--eval-examples",
        type=int,
        default=100,
        help="Test examples to generate for eval timing; 0 skips eval.",
    )
    p.add_argument(
        "--work-dir",
        default="/tmp/jepa-timing",
        help="Scratch space for fine-tuning output and eval files.",
    )
    p.add_argument(
        "--out", help="Result JSON (default: results/timing/<dataset>-<time>.json)."
    )
    return p.parse_args()


def run(cmd, cwd=REPO_ROOT, markers=()):
    """Run a command, streaming its output.

    Returns the exit code and, for each of ``markers`` that appeared in the
    output, the ``time.perf_counter()`` of its first appearance.
    """
    print(f"\n$ {' '.join(cmd)}", flush=True)
    # Unbuffered, so each line (and its marker time) arrives when printed.
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    seen = {}
    for line in proc.stdout:
        print(line, end="", flush=True)
        for m in markers:
            if m not in seen and m in line:
                seen[m] = time.perf_counter()
    return proc.wait(), seen


def count_lines(path):
    with open(path) as f:
        return sum(1 for _ in f)


def time_training(args, name, work_dir):
    timing_file = work_dir / f"timing_{name}.json"
    cmd = [
        sys.executable,
        "-m",
        "jepa_hpml.train",
        "--timing-out",
        str(timing_file),
        "--max-steps",
        str(args.steps),
        "--warmup-steps",
        str(args.warmup_steps),
        "--no-save",
        "--exit-after-train",
    ]
    if args.force_right_padding:
        cmd.append("--force-right-padding")
    cmd += [
        "--",
        "--train_file",
        str(DATASETS_DIR / f"{args.dataset}_train.jsonl"),
        "--output_dir",
        str(work_dir / f"ft_{name}"),
        "--model_name",
        args.model,
        "--learning_rate",
        "1e-5",
        "--num_epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
        "--grad_accum",
        str(args.grad_accum),
        "--finetune_seed",
        "82",
        *CONFIGS[name],
    ]
    if args.lora:
        cmd.append("--lora")
    if run(cmd)[0] != 0 or not timing_file.exists():
        return {"error": f"training exited without writing {timing_file.name}"}

    timing = json.loads(timing_file.read_text())["timing"]
    if "step_s" not in timing:
        return {"error": "no timed steps; increase --steps", **timing}
    # Cost is proportional to micro-batches, so extrapolate on those rather
    # than on the Trainer's rounded step count.
    n_train = count_lines(DATASETS_DIR / f"{args.dataset}_train.jsonl")
    full_steps = args.epochs * (n_train // args.batch_size) / args.grad_accum
    timing["full_run_steps"] = round(full_steps, 1)
    timing["full_run_train_h"] = round(timing["step_s"] * full_steps / 3600, 3)
    return timing


def time_eval(args, work_dir):
    # evaluate.py picks the scoring rule from the input file name
    # (e.g. input_file.startswith("gsm8k")), so run it from the datasets
    # directory with a bare file name. It only generates and scores under
    # --split_tune_untune.
    test_file = f"{args.dataset}_test.jsonl"
    cmd = [
        sys.executable,
        str(UPSTREAM_DIR / "evaluate.py"),
        "--model_name",
        args.model,
        "--original_model_name",
        args.model,
        "--input_file",
        test_file,
        "--output_file",
        str(work_dir / "eval.jsonl"),
        "--max_examples",
        str(args.eval_examples),
        "--nosplit_data",
        "--no_skip_existing",
        "--split_tune_untune",
        "--spider_path",
        str(UPSTREAM_DIR / "spider_data" / "database"),
    ]
    # evaluate.py prints the first marker after loading the model and data,
    # and the second once generation is done.
    start, end = "examples from", "Success Rate:"
    t0 = time.perf_counter()
    code, seen = run(cmd, cwd=DATASETS_DIR, markers=(start, end))
    total = time.perf_counter() - t0
    if start not in seen or end not in seen:
        return {"error": f"evaluate.py exited with {code} before finishing generation"}
    per_example = (seen[end] - seen[start]) / args.eval_examples
    n_test = count_lines(DATASETS_DIR / test_file)
    return {
        "examples": args.eval_examples,
        # evaluate.py crashes in np.quantile after generating when no example
        # is correct (typical for an untuned model), so the exit code can be
        # nonzero even though generation finished.
        "exit_code": code,
        "load_s": round(seen[start] - t0, 1),
        "s_per_example": round(per_example, 3),
        "full_test_examples": n_test,
        "full_test_h": round((seen[start] - t0 + per_example * n_test) / 3600, 3),
        "total_s": round(total, 1),
        "note": "untuned model; generation length may differ from a fine-tuned one",
    }


def main():
    args = parse_args()
    names = args.configs.split(",")
    unknown = set(names) - set(CONFIGS)
    if unknown:
        sys.exit(f"unknown configs: {', '.join(sorted(unknown))}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = (
        Path(args.out)
        if args.out
        else REPO_ROOT / "results" / "timing" / f"{args.dataset}-{stamp}.json"
    )
    work_dir = Path(args.work_dir) / stamp
    work_dir.mkdir(parents=True, exist_ok=True)

    results = {"run_info": collect_run_info(), "settings": vars(args), "train": {}}
    for name in names:
        results["train"][name] = time_training(args, name, work_dir)
        print(f"\n[result] {name}: {json.dumps(results['train'][name])}", flush=True)
    if args.eval_examples > 0:
        results["eval"] = time_eval(args, work_dir)
        print(f"\n[result] eval: {json.dumps(results['eval'])}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))

    print("\n===== SUMMARY =====")
    base = results["train"].get("regular", {}).get("step_s")
    for name, r in results["train"].items():
        if "step_s" in r:
            rel = f"{r['step_s'] / base:.2f}x" if base else "-"
            print(
                f"{name:20s} {r['step_s']:7.2f} s/step  {rel:>6s}  "
                f"{r['peak_mem_gb']:5.1f} GB  full run {r['full_run_train_h']:.2f} h"
            )
        else:
            print(f"{name:20s} ERROR: {r['error']}")
    if "error" in results.get("eval", {}):
        print(f"{'eval':20s} ERROR: {results['eval']['error']}")
    elif "eval" in results:
        e = results["eval"]
        print(
            f"{'eval':20s} {e['s_per_example']:7.2f} s/example  "
            f"full test {e['full_test_h']:.2f} h  (exit {e['exit_code']})"
        )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
