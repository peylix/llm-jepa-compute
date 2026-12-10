"""Live Demo Short-Run Training Benchmark on Identical Real SYNTH Micro-Batches.

Fulfills Proposal Demo Deliverable #3 (``next_steps_after_review.md`` §6.2):
  - Skips the slow FP32 correctness gate checks for interactive presentation speed.
  - Loads identical initial weights and identical real ``synth_train.jsonl`` micro-batches
    (``micro_batch=4``, ``grad_accum=32``, effective batch 128).
  - Runs 1 warmup + 2–3 timed full optimizer updates (forward + backward + grad clip + AdamW)
    sequentially across baseline and optimized configurations:
      * ``ntp`` (standard NTP baseline, S=512)
      * ``ntp_active_lm_head`` (M1*, fair NTP for H2b)
      * ``jepa_packed`` (B1 official 2-seq packed JEPA baseline, S=512)
      * ``jepa_packed_h2b_active_lm_head`` (Strict Protocol Winner H2b, S=512)
      * ``ntp_h1_h2b`` (optional Post-Gate fair NTP with tail trim + active lm_head)
      * ``jepa_packed_h1_h2b`` (optional Post-Gate H1+H2b stacked candidate)
  - Prints live per-update latency, meantrimmed sequence length, effective tokens/s,
    speedup vs B1, fair JEPA/NTP cost ratio, and peak allocated/reserved GPU memory.

Usage:
  # Live demo on A100 (or any CUDA GPU with --allow-non-a100):
  python scripts/demo_short_bench.py --out-dir results/demo

  # Fast local CPU smoke verification:
  .venv/bin/python scripts/demo_short_bench.py --smoke-cpu --out-dir /tmp/demo_smoke
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa_hpml.env import collect_run_info  # noqa: E402
from jepa_hpml.optimizations import (  # noqa: E402
    forward_jepa_packed_h2,
    forward_ntp_active_lm_head,
    forward_ntp_h1_h2b,
)
from jepa_hpml.upstream import DATASETS_DIR, import_upstream  # noqa: E402
from scripts.part_b1_profile import (  # noqa: E402
    build_model_and_tokenizer,
    clone_batch_to_device,
    prepare_synth_dataset_and_stats,
    sync_device,
)
from scripts.part_b2_validate_and_bench import build_official_b1_inputs  # noqa: E402

DEFAULT_CONFIGS = [
    "ntp",
    "ntp_active_lm_head",
    "jepa_packed",
    "jepa_packed_h2b_active_lm_head",
    "ntp_h1_h2b",
    "jepa_packed_h1_h2b",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default="unsloth/Llama-3.2-1B-Instruct")
    p.add_argument("--train-file", default=str(DATASETS_DIR / "synth_train.jsonl"))
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=82)
    p.add_argument("--predictors", type=int, default=1)
    p.add_argument("--lbd", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--last-token", type=int, default=-2)
    p.add_argument("--align-to", type=int, default=16)
    p.add_argument("--warmup-updates", type=int, default=1)
    p.add_argument("--timed-updates", type=int, default=3)
    p.add_argument("--fixed-date", default="03 Dec 2026")
    p.add_argument(
        "--skip-h1",
        action="store_true",
        help="Skip Post-Gate H1+H2b tail-trimmed configs and run only S=512 strict-protocol configs.",
    )
    p.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "demo"))
    p.add_argument("--smoke-cpu", action="store_true")
    p.add_argument("--allow-non-a100", action="store_true")
    return p.parse_args()


def run_demo_micro_step(
    model: torch.nn.Module,
    batch_gpu: dict[str, torch.Tensor],
    cfg_name: str,
    args: argparse.Namespace,
    model_dtype: torch.dtype,
) -> tuple[float, float, int]:
    """Execute one forward + backward micro-step and return (lm_loss, jepa_loss, seq_len_used)."""
    if cfg_name == "ntp":
        out = model(
            input_ids=batch_gpu["input_ids"],
            labels=batch_gpu["labels"],
            attention_mask=batch_gpu["attention_mask"],
        )
        (out.loss / args.grad_accum).backward()
        return float(out.loss.detach().cpu()), 0.0, args.max_length

    if cfg_name == "ntp_active_lm_head":
        lm_loss, _ = forward_ntp_active_lm_head(model, batch_gpu)
        (lm_loss / args.grad_accum).backward()
        return float(lm_loss.detach().cpu()), 0.0, args.max_length

    if cfg_name == "ntp_h1_h2b":
        lm_loss, _, s_trim = forward_ntp_h1_h2b(
            model, batch_gpu, align_to=args.align_to
        )
        (lm_loss / args.grad_accum).backward()
        return float(lm_loss.detach().cpu()), 0.0, int(s_trim)

    if cfg_name == "jepa_packed":
        bsz = batch_gpu["input_ids"].shape[0]
        llm_in, idx_u, idx_a = build_official_b1_inputs(
            batch_gpu, args.last_token, model_dtype
        )
        out = model(**llm_in, output_hidden_states=True)
        lm_loss = out.loss
        aux_h = out.hidden_states[-1][bsz : bsz * 2]
        u_emb = aux_h[range(bsz), idx_u, :]
        a_emb = aux_h[range(bsz), idx_a, :]
        jepa_loss = 1.0 - torch.mean(F.cosine_similarity(u_emb, a_emb, dim=-1))
        total_loss = (args.gamma * lm_loss + args.lbd * jepa_loss) / args.grad_accum
        total_loss.backward()
        return (
            float(lm_loss.detach().cpu()),
            float(jepa_loss.detach().cpu()),
            args.max_length,
        )

    if cfg_name in ("jepa_packed_h2b_active_lm_head", "jepa_packed_h1_h2b"):
        res = forward_jepa_packed_h2(
            model,
            batch_gpu,
            last_token=args.last_token,
            lbd=args.lbd,
            gamma=args.gamma,
            active_lm_head_only=True,
            trim_tail=(cfg_name == "jepa_packed_h1_h2b"),
            align_to=args.align_to,
            mask_dtype=model_dtype,
        )
        (res["total_loss"] / args.grad_accum).backward()
        return (
            float(res["lm_loss"].detach().cpu()),
            float(res["jepa_loss"].detach().cpu()),
            int(res["s_trim"]),
        )

    raise ValueError(f"Unknown config: {cfg_name}")


def run_one_update(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    micro_batches: list[dict[str, torch.Tensor]],
    start_idx: int,
    cfg_name: str,
    args: argparse.Namespace,
    device: torch.device,
    model_dtype: torch.dtype,
) -> dict[str, float]:
    optimizer.zero_grad(set_to_none=True)
    sync_device(device)
    t0 = time.perf_counter()

    lm_sum = 0.0
    jepa_sum = 0.0
    s_lens: list[int] = []
    n_mb = len(micro_batches)
    clone_layout = "ntp" if cfg_name.startswith("ntp") else "jepa_packed"

    for k in range(args.grad_accum):
        mb_cpu = micro_batches[(start_idx + k) % n_mb]
        bgpu = clone_batch_to_device(mb_cpu, device, clone_layout)
        lm_v, jepa_v, s_used = run_demo_micro_step(
            model, bgpu, cfg_name, args, model_dtype
        )
        lm_sum += lm_v
        jepa_sum += jepa_v
        s_lens.append(s_used)
        del bgpu

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    sync_device(device)
    dt = time.perf_counter() - t0
    return {
        "wall_s": dt,
        "mean_lm_loss": lm_sum / args.grad_accum,
        "mean_jepa_loss": jepa_sum / args.grad_accum,
        "mean_s_trim": statistics.fmean(s_lens),
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    if args.smoke_cpu:
        device = torch.device("cpu")
        model_dtype = torch.float32
        args.grad_accum = 4
        args.warmup_updates = 1
        args.timed_updates = 2
        if not torch.cuda.is_available():
            torch.cuda.current_device = lambda: 0  # type: ignore[assignment]
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required unless --smoke-cpu is set.")
        device = torch.device("cuda:0")
        model_dtype = torch.bfloat16
        gpu_name = torch.cuda.get_device_name(0)
        if "A100" not in gpu_name and not args.allow_non_a100:
            raise RuntimeError(
                f"Expected A100 GPU (got {gpu_name}). Pass --allow-non-a100 for live demo on another GPU."
            )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    configs = [c for c in DEFAULT_CONFIGS if not (args.skip_h1 and "h1" in c)]

    print(
        f"=== LLM-JEPA Live Short-Run Demo | model={args.model} | "
        f"micro_batch={args.batch_size} x grad_accum={args.grad_accum} | "
        f"warmup={args.warmup_updates}, timed={args.timed_updates} ===",
        flush=True,
    )

    args.updates_per_block = args.timed_updates
    finetune_mod = import_upstream("finetune")
    model, tokenizer = build_model_and_tokenizer(
        args, finetune_mod, device, model_dtype
    )
    init_state_cpu = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    micro_batches, dataset_stats = prepare_synth_dataset_and_stats(
        args, finetune_mod, tokenizer
    )

    eff_tokens_ntp = (
        dataset_stats["main_ntp_view"]["mean"] * args.batch_size * args.grad_accum
    )
    eff_tokens_jepa = (
        (
            dataset_stats["main_ntp_view"]["mean"]
            + dataset_stats["packed_aux_active_mask_span"]["mean"]
        )
        * args.batch_size
        * args.grad_accum
    )

    summary_by_cfg: dict[str, dict[str, Any]] = {}
    for cfg in configs:
        print(
            f"\n--- Running [{cfg}] on identical initial weights & SYNTH batches ---",
            flush=True,
        )
        model.load_state_dict(init_state_cpu)
        model.to(device=device, dtype=model_dtype)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        for w in range(args.warmup_updates):
            w_rec = run_one_update(
                model,
                optimizer,
                micro_batches,
                w * args.grad_accum,
                cfg,
                args,
                device,
                model_dtype,
            )
            print(
                f"  [warmup {w + 1}/{args.warmup_updates}] {w_rec['wall_s']:.3f}s",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        times: list[float] = []
        s_trims: list[float] = []
        last_lm = 0.0
        last_jepa = 0.0
        for u in range(args.timed_updates):
            start_mb = (args.warmup_updates + u) * args.grad_accum
            rec = run_one_update(
                model,
                optimizer,
                micro_batches,
                start_mb,
                cfg,
                args,
                device,
                model_dtype,
            )
            times.append(rec["wall_s"])
            s_trims.append(rec["mean_s_trim"])
            last_lm = rec["mean_lm_loss"]
            last_jepa = rec["mean_jepa_loss"]
            eff_tok = eff_tokens_ntp if cfg.startswith("ntp") else eff_tokens_jepa
            pk_now = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            print(
                f"  [update {u + 1}/{args.timed_updates}] {rec['wall_s']:.3f}s | "
                f"eff_tok/s={eff_tok / rec['wall_s']:,.1f} | mean_S={rec['mean_s_trim']:.1f} | "
                f"peak_alloc={pk_now:.2f} GiB | lm={last_lm:.4f} jepa={last_jepa:.4f}",
                flush=True,
            )

        peak_alloc = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        peak_res = (
            torch.cuda.max_memory_reserved(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        mean_s = statistics.fmean(times)
        std_s = statistics.stdev(times) if len(times) > 1 else 0.0
        eff_tok = eff_tokens_ntp if cfg.startswith("ntp") else eff_tokens_jepa
        summary_by_cfg[cfg] = {
            "n_timed_updates": len(times),
            "mean_step_s": round(mean_s, 4),
            "std_step_s": round(std_s, 4),
            "mean_s_trim": round(statistics.fmean(s_trims), 1),
            "effective_tokens_per_s": round(eff_tok / mean_s, 1),
            "projected_252_updates_min": round(mean_s * 252.0 / 60.0, 2),
            "peak_allocated_gib": round(peak_alloc, 3),
            "peak_reserved_gib": round(peak_res, 3),
            "last_mean_lm_loss": round(last_lm, 5),
            "last_mean_jepa_loss": round(last_jepa, 5),
        }
        del optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    b1_s = summary_by_cfg["jepa_packed"]["mean_step_s"]
    fair_ntp_map = {
        "ntp": "ntp",
        "ntp_active_lm_head": "ntp_active_lm_head",
        "ntp_h1_h2b": "ntp_h1_h2b",
        "jepa_packed": "ntp",
        "jepa_packed_h2b_active_lm_head": "ntp_active_lm_head",
        "jepa_packed_h1_h2b": "ntp_h1_h2b",
    }

    print("\n================ DEMO SUMMARY TABLE ================")
    print(
        f"{'Configuration':32s} | {'Step (s)':>10s} | {'vs B1':>9s} | "
        f"{'Fair Ratio':>10s} | {'Eff tok/s':>10s} | {'Peak GiB':>8s} | {'Mean S':>6s}"
    )
    print("-" * 102)
    for cfg in configs:
        row = summary_by_cfg[cfg]
        ms = row["mean_step_s"]
        vs_b1_pct = 100.0 * (ms - b1_s) / b1_s
        fair_key = fair_ntp_map[cfg]
        fair_ratio = ms / summary_by_cfg[fair_key]["mean_step_s"]
        row["change_vs_b1_pct"] = round(vs_b1_pct, 2)
        row["fair_ntp_baseline"] = fair_key
        row["fair_jepa_to_ntp_ratio"] = round(fair_ratio, 3)
        print(
            f"{cfg:32s} | {ms:10.3f} | {vs_b1_pct:+8.2f}% | "
            f"{fair_ratio:9.3f}x | {row['effective_tokens_per_s']:10.1f} | "
            f"{row['peak_allocated_gib']:8.2f} | {row['mean_s_trim']:6.1f}"
        )

    payload = {
        "stage": "Demo Deliverable #3 — Live Short-Run Baseline vs Optimized Training",
        "mode": "smoke_cpu" if args.smoke_cpu else "cuda_demo",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_info": collect_run_info(),
        "settings": vars(args),
        "total_wall_s": round(time.perf_counter() - t_start, 3),
        "results": summary_by_cfg,
    }
    out_path = out_dir / "demo_short_bench_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[Done] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
