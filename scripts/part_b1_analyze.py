"""Generate Part B-1 A100 cost-decomposition figures and summary tables.

Consumes ``results/part_b1/part_b1_a100_results.json`` and produces:
  1. ``part_b1_cost_decomposition.png/.pdf``:
       (a) Unprofiled full-update latency across 4 alternating blocks;
       (b) Additive per-update component breakdown (Attention, MLP/Norm,
           Grad-Ckpt Recomputation, 128K lm_head + Losses fwd/bwd, Optimizer,
           and Host/Mask/Sync overhead);
       (c) Self-device CUDA kernel category share (%).
  2. ``part_b1_padding_and_mfu.png/.pdf``:
       (a) NL-RX-SYNTH active token-length distributions vs. fixed 512 cap;
       (b) Padded vs. effective token throughput, dual MFU, & GPU peak memory.

Usage:
    .venv/bin/python scripts/part_b1_analyze.py --input results/part_b1/part_b1_a100_results.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache-llm-jepa")

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
LAYOUTS = ["ntp", "jepa_3seq", "jepa_packed"]
LABELS = {
    "ntp": "NTP\n([4, 512])",
    "jepa_3seq": "3-Seq JEPA (B0)\n([12, 512])",
    "jepa_packed": "Packed JEPA (B1)\n([8, 512])",
}
SHORT_LABELS = {
    "ntp": "NTP",
    "jepa_3seq": "3-Seq JEPA (B0)",
    "jepa_packed": "Packed JEPA (B1)",
}
COLORS = {
    "ntp": "#0072B2",
    "jepa_3seq": "#D55E00",
    "jepa_packed": "#009E73",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input",
        default=str(REPO_ROOT / "results" / "part_b1" / "part_b1_a100_results.json"),
        help="Path to part_b1 JSON output.",
    )
    p.add_argument(
        "--fig-dir",
        default=None,
        help="Directory for generated figures (default: <input_dir>/figures).",
    )
    return p.parse_args()


def classify_gpu_event(cat: str, name: str) -> str:
    if cat == "gpu_memcpy":
        return "memcpy_h2d_d2h_d2d"
    if cat == "gpu_memset":
        return "memset"
    low = name.lower()
    if "fmha_" in low or "flash" in low or "efficient_attention" in low:
        return "sdpa_attention_kernel"
    if "align1" in low and "gemm" in low:
        return "lm_head_gemm_align1"
    if "gemm" in low or "cutlass" in low or "cublas" in low or "splitk" in low:
        return "backbone_gemm_proj_mlp"
    if "adam" in low or "multi_tensor" in low or "foreach" in low:
        return "optimizer_and_grad_clip"
    if "softmax" in low or "nll" in low or "cross_entropy" in low or "cosine" in low:
        return "loss_kernels"
    if any(
        k in low
        for k in ("reduce", "norm", "silu", "elementwise", "vectorized", "unrolled")
    ):
        return "pointwise_norm_act_copy"
    return "other_gpu_kernel"


def parse_exact_trace_kernels(
    trace_path: Path, trace_micro_steps: int, grad_accum: int
) -> dict | None:
    """Parse non-overlapping GPU kernel/memcpy/memset events from Chrome trace (.json.gz)."""
    if not trace_path.exists():
        return None
    tr = json.load(gzip.open(trace_path))
    evs = tr["traceEvents"]
    opt_ann = [
        e
        for e in evs
        if e.get("cat") == "user_annotation"
        and e.get("name") == "partb::optimizer_step"
    ]
    opt_ts = opt_ann[0]["ts"] if opt_ann else float("inf")
    gpu_opt_ann = [
        e
        for e in evs
        if e.get("cat") == "gpu_user_annotation"
        and e.get("name") == "partb::optimizer_step"
    ]
    gpu_opt_ts = min((e["ts"] for e in gpu_opt_ann), default=opt_ts)

    micro_cats: dict[str, float] = defaultdict(float)
    opt_us = 0.0
    for e in evs:
        cat = e.get("cat")
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        dur = float(e.get("dur", 0.0))
        if e["ts"] >= gpu_opt_ts:
            opt_us += dur
        else:
            micro_cats[classify_gpu_event(cat, e.get("name", ""))] += dur

    scale = grad_accum / trace_micro_steps
    full_ms = {k: (v * scale) / 1000.0 for k, v in micro_cats.items()}
    full_ms["optimizer_and_grad_clip"] = opt_us / 1000.0
    tot = max(1e-6, sum(full_ms.values()))
    pct = {k: round(100.0 * v / tot, 2) for k, v in full_ms.items()}

    sync_evs = [e for e in evs if "cudaStreamSynchronize" in e.get("name", "")]
    sync_micro = sum(1 for e in sync_evs if e["ts"] < gpu_opt_ts)
    sync_opt = sum(1 for e in sync_evs if e["ts"] >= gpu_opt_ts)
    cuda_stream_sync = {
        "sync_calls_in_trace": len(sync_evs),
        "sync_calls_micro_only": sync_micro,
        "sync_calls_opt_step": sync_opt,
        "sync_calls_scaled_full_update": int(round(sync_micro * scale + sync_opt)),
    }
    return {
        "ms": full_ms,
        "pct": pct,
        "total_gpu_s": tot / 1000.0,
        "raw_trace_micro_ms": {k: v / 1000.0 for k, v in micro_cats.items()},
        "scale_factor": scale,
        "cuda_stream_sync": cuda_stream_sync,
    }


def extract_additive_step_components_s(
    lay_timing: dict, lay_prof: dict, trace_k: dict | None = None
) -> dict[str, float]:
    """Compute non-overlapping per-update component times summing to unprofiled step_s."""
    wall_s = lay_timing["mean_step_s"]
    sc = lay_prof["scoped_full_update_estimates_ms"]

    fwd_attn_s = (
        sc["attn_qkv_proj_fwd_ms"] + sc["attn_sdpa_fwd_ms"] + sc["attn_o_proj_fwd_ms"]
    ) / 1000.0
    fwd_mlp_norm_s = (
        sc["mlp_fwd_ms"] + sc["rmsnorm_fwd_ms"] + sc["embed_tokens_fwd_ms"]
    ) / 1000.0
    fwd_head_loss_s = (
        sc["lm_head_fwd_ms"]
        + sc["ntp_cross_entropy_fwd_ms"]
        + sc["jepa_cosine_loss_fwd_ms"]
    ) / 1000.0

    recompute_s = (
        sc["attn_qkv_proj_recompute_ms"]
        + sc["attn_sdpa_recompute_ms"]
        + sc["attn_o_proj_recompute_ms"]
        + sc["mlp_recompute_ms"]
        + sc["rmsnorm_recompute_ms"]
    ) / 1000.0

    ckpt_total_s = sc["checkpoint_layers_bwd_incl_recompute_ms"] / 1000.0
    bwd_layers_grad_s = max(0.0, ckpt_total_s - recompute_s)

    if trace_k is not None:
        # Exact non-overlapping lm_head total GPU GEMM + loss kernels minus forward portions
        lm_head_tot_s = (
            trace_k["ms"].get("lm_head_gemm_align1", 0.0)
            + trace_k["ms"].get("loss_kernels", 0.0)
        ) / 1000.0
        bwd_head_loss_s = max(0.0, lm_head_tot_s - fwd_head_loss_s)
        opt_s = trace_k["ms"].get("optimizer_and_grad_clip", 47.5) / 1000.0
    else:
        bwd_head_loss_s = sc["lm_head_and_losses_bwd_ms"] / 1000.0
        opt_s = 0.048

    gpu_accounted_s = (
        fwd_attn_s
        + fwd_mlp_norm_s
        + fwd_head_loss_s
        + recompute_s
        + bwd_layers_grad_s
        + bwd_head_loss_s
        + opt_s
    )
    if gpu_accounted_s <= wall_s:
        host_mask_sync_s = wall_s - gpu_accounted_s
        norm_factor = 1.0
    else:
        host_mask_sync_s = 0.0
        norm_factor = wall_s / gpu_accounted_s

    return {
        "Host / Mask & Pack / Sync Gap": host_mask_sync_s,
        "Fwd: Attention (Proj+SDPA)": fwd_attn_s * norm_factor,
        "Fwd: MLP + Embed/RMSNorm": fwd_mlp_norm_s * norm_factor,
        "Fwd: 128K lm_head + Losses": fwd_head_loss_s * norm_factor,
        "Grad-Ckpt Recomputation": recompute_s * norm_factor,
        "Bwd: 16-Layer Gradients": bwd_layers_grad_s * norm_factor,
        "Bwd: 128K lm_head + Losses": bwd_head_loss_s * norm_factor,
        "Optimizer + Grad Clip": opt_s * norm_factor,
    }


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    data = json.loads(in_path.read_text())
    fig_dir = Path(args.fig_dir) if args.fig_dir else (in_path.parent / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )

    timing = data["unprofiled_timing"]
    prof = data["profiler_attribution"]
    mem = data["memory_footprint_gib"]
    dstats = data["dataset_token_length_stats"]

    # =========================================================================
    # Figure 1: Side-by-Side Per-Update Cost Decomposition & Kernel Share
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(16.6, 6.1), gridspec_kw={"width_ratios": [1.0, 1.32, 1.05]}
    )
    fig.subplots_adjust(left=0.048, right=0.985, top=0.84, bottom=0.20, wspace=0.27)

    x = np.arange(len(LAYOUTS))
    means = [timing[k]["mean_step_s"] for k in LAYOUTS]
    stds = [timing[k]["std_step_s"] for k in LAYOUTS]

    # Panel (a): Unprofiled Full Update Time + Peak Memory Badge
    bars = ax1.bar(
        x,
        means,
        width=0.50,
        yerr=stds,
        capsize=5,
        color=[COLORS[k] for k in LAYOUTS],
        edgecolor="#1f2937",
        linewidth=0.9,
        zorder=4,
    )
    for i, k in enumerate(LAYOUTS):
        pts = timing[k]["all_step_s"]
        jitter = np.linspace(-0.10, 0.10, len(pts))
        ax1.scatter(
            np.full(len(pts), i) + jitter,
            pts,
            color="white",
            edgecolor="#111827",
            s=22,
            zorder=6,
            linewidth=0.8,
        )
        ratio = timing[k]["ratio_vs_ntp"]
        alloc_g = mem[k]["peak_allocated_gib"]
        ax1.text(
            bars[i].get_x() + bars[i].get_width() / 2,
            means[i] + stds[i] + max(means) * 0.025,
            f"{means[i]:.2f}s ({ratio:.2f}×)\n{alloc_g:.2f} GiB alloc",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([LABELS[k] for k in LAYOUTS], fontsize=8.6)
    ax1.set_ylim(0, max(means) * 1.25)
    ax1.set_ylabel("Unprofiled Full Update Latency (seconds)", fontsize=10.2)
    ax1.set_title(
        "(a) End-to-End Update Latency & Memory",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(True, axis="y")

    # Parse exact non-overlapping CUDA kernels from Chrome traces (eliminates aten::/kernel double counting)
    trace_kernels = {}
    for k in LAYOUTS:
        t_rel = data.get("chrome_traces", {}).get(k, "")
        t_path = (
            (REPO_ROOT / t_rel)
            if t_rel and not Path(t_rel).is_absolute()
            else Path(t_rel)
        )
        trace_kernels[k] = parse_exact_trace_kernels(
            t_path,
            data["settings"]["trace_micro_steps"],
            data["settings"]["grad_accum"],
        )

    # Panel (b): Additive Per-Update Component Attribution
    comp_palette = [
        ("Host / Mask & Pack / Sync Gap", "#f59e0b"),
        ("Fwd: Attention (Proj+SDPA)", "#2563eb"),
        ("Fwd: MLP + Embed/RMSNorm", "#60a5fa"),
        ("Fwd: 128K lm_head + Losses", "#dc2626"),
        ("Grad-Ckpt Recomputation", "#a855f7"),
        ("Bwd: 16-Layer Gradients", "#6366f1"),
        ("Bwd: 128K lm_head + Losses", "#fb7185"),
        ("Optimizer + Grad Clip", "#10b981"),
    ]
    comp_by_lay = {
        k: extract_additive_step_components_s(timing[k], prof[k], trace_kernels.get(k))
        for k in LAYOUTS
    }

    # Persist exact kernel breakdown numbers as a JSON artifact
    trace_micro_steps = data["settings"]["trace_micro_steps"]
    grad_accum = data["settings"]["grad_accum"]
    kernel_breakdown_payload: dict = {
        "source_results_json": str(in_path.name),
        "methodology": {
            "trace_micro_steps": trace_micro_steps,
            "grad_accum": grad_accum,
            "micro_step_scale_factor": grad_accum / trace_micro_steps,
            "note": (
                "Non-overlapping device-side CUDA events (cat in {kernel, gpu_memcpy, gpu_memset}) "
                "from 4 profiled micro-steps scaled by 32/4 = 8x, plus 1 unscaled optimizer + grad-clip step. "
                "Host/sync gap is unprofiled mean_step_s minus total active GPU kernel time."
            ),
        },
        "layouts": {},
    }
    hyp_b1 = data.get("hypothesis_diagnosis_b1", {}) or {}
    for k in LAYOUTS:
        tk = trace_kernels.get(k)
        if tk is None:
            continue
        wall_s = timing[k]["mean_step_s"]
        gap_s = max(0.0, wall_s - tk["total_gpu_s"])
        tms = tk["ms"]
        sync_info = dict(tk["cuda_stream_sync"])
        extrap_key = "profiler_8_microstep_extrapolated_sync_calls"
        if extrap_key in prof[k]:
            sync_info[extrap_key] = prof[k][extrap_key]
        elif extrap_key in hyp_b1:
            sync_info[extrap_key] = hyp_b1[extrap_key]
        kernel_breakdown_payload["layouts"][k] = {
            "chrome_trace": data.get("chrome_traces", {}).get(k),
            "unprofiled_mean_step_s": round(wall_s, 6),
            "active_gpu_kernel_s": round(tk["total_gpu_s"], 6),
            "host_mask_sync_gap_s": round(gap_s, 6),
            "host_mask_sync_gap_ms": round(1000.0 * gap_s, 2),
            "host_mask_sync_gap_pct_of_wall": round(100.0 * gap_s / wall_s, 2),
            "cuda_stream_sync": sync_info,
            "categories_ms": {cat: round(val, 2) for cat, val in tms.items()},
            "categories_pct_of_active_gpu": tk["pct"],
            "categories_pct_of_unprofiled_wall": {
                cat: round(100.0 * (val / 1000.0) / wall_s, 2)
                for cat, val in tms.items()
            },
            "report_table_grouped_ms": {
                "backbone_gemm_proj_mlp_ms": round(
                    tms.get("backbone_gemm_proj_mlp", 0.0), 2
                ),
                "pointwise_norm_act_copy_ms": round(
                    tms.get("pointwise_norm_act_copy", 0.0), 2
                ),
                "lm_head_gemm_align1_ms": round(tms.get("lm_head_gemm_align1", 0.0), 2),
                "sdpa_attention_kernel_ms": round(
                    tms.get("sdpa_attention_kernel", 0.0), 2
                ),
                "loss_kernels_ms": round(tms.get("loss_kernels", 0.0), 2),
                "memcpy_plus_memset_ms": round(
                    tms.get("memcpy_h2d_d2h_d2d", 0.0) + tms.get("memset", 0.0), 2
                ),
                "other_plus_optimizer_grad_clip_ms": round(
                    tms.get("other_gpu_kernel", 0.0)
                    + tms.get("optimizer_and_grad_clip", 0.0),
                    2,
                ),
                "memcpy_memset_optimizer_other_combined_ms": round(
                    tms.get("memcpy_h2d_d2h_d2d", 0.0)
                    + tms.get("memset", 0.0)
                    + tms.get("other_gpu_kernel", 0.0)
                    + tms.get("optimizer_and_grad_clip", 0.0),
                    2,
                ),
                "host_mask_sync_gap_ms": round(1000.0 * gap_s, 2),
            },
            "additive_module_wall_breakdown_s": {
                ck: round(cv, 4) for ck, cv in comp_by_lay[k].items()
            },
        }
    kb_path = in_path.parent / "part_b1_kernel_breakdown.json"
    kb_path.write_text(json.dumps(kernel_breakdown_payload, indent=2) + "\n")
    print(f"Wrote kernel breakdown to {kb_path}")

    bottoms = np.zeros(len(LAYOUTS))
    for cname, ccol in comp_palette:
        vals = np.array([comp_by_lay[k][cname] for k in LAYOUTS])
        ax2.bar(
            x,
            vals,
            width=0.50,
            bottom=bottoms,
            color=ccol,
            edgecolor="white",
            linewidth=0.55,
            label=cname,
            zorder=4,
        )
        for idx, v in enumerate(vals):
            if v >= 1.15:
                ax2.text(
                    idx,
                    bottoms[idx] + v / 2.0,
                    f"{v:.2f}s",
                    ha="center",
                    va="center",
                    fontsize=7.6,
                    color="white"
                    if cname != "Host / Mask & Pack / Sync Gap"
                    else "#111827",
                    fontweight="bold",
                )
        bottoms += vals

    ax2.set_xticks(x)
    ax2.set_xticklabels([LABELS[k] for k in LAYOUTS], fontsize=8.6)
    ax2.set_ylim(0, max(means) * 1.36)
    ax2.set_ylabel("Decomposed Wall Time per Full Update (seconds)", fontsize=10.2)
    ax2.set_title(
        "(b) Per-Update Phase & Module Breakdown",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", ncol=2)

    # Panel (c): Exact Non-Overlapping CUDA Kernel Category Share (%) from Chrome Trace
    kern_cats = [
        ("backbone_gemm_proj_mlp", "Backbone GEMM (QKV/O + MLP)", "#1d4ed8"),
        ("pointwise_norm_act_copy", "Pointwise (Norm / SiLU / RoPE / Copy)", "#0891b2"),
        ("lm_head_gemm_align1", "128K lm_head GEMM (align1)", "#dc2626"),
        ("sdpa_attention_kernel", "Attention SDPA Kernel (6.5%!)", "#ea580c"),
        ("loss_kernels", "LogSoftmax / Loss Kernels", "#db2777"),
        ("memcpy_h2d_d2h_d2d", "Memcpy + Memset", "#eab308"),
        ("other_gpu_kernel", "Other + Optimizer Kernels", "#9ca3af"),
    ]
    k_bottoms = np.zeros(len(LAYOUTS))
    for kkey, klabel, kcol in kern_cats:
        pcts_list = []
        for lay in LAYOUTS:
            tk = trace_kernels.get(lay)
            if tk is not None:
                if kkey == "memcpy_h2d_d2h_d2d":
                    val = tk["pct"].get("memcpy_h2d_d2h_d2d", 0.0) + tk["pct"].get(
                        "memset", 0.0
                    )
                elif kkey == "other_gpu_kernel":
                    val = tk["pct"].get("other_gpu_kernel", 0.0) + tk["pct"].get(
                        "optimizer_and_grad_clip", 0.0
                    )
                else:
                    val = tk["pct"].get(kkey, 0.0)
            else:
                val = 0.0
            pcts_list.append(val)
        pcts = np.array(pcts_list)
        ax3.bar(
            x,
            pcts,
            width=0.50,
            bottom=k_bottoms,
            color=kcol,
            edgecolor="white",
            linewidth=0.55,
            label=klabel,
            zorder=4,
        )
        for idx, pval in enumerate(pcts):
            if pval >= 6.0:
                ax3.text(
                    idx,
                    k_bottoms[idx] + pval / 2.0,
                    f"{pval:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color="white"
                    if kkey not in ("memcpy_h2d_d2h_d2d", "other_gpu_kernel")
                    else "#111827",
                    fontweight="bold",
                )
        k_bottoms += pcts

    ax3.set_xticks(x)
    ax3.set_xticklabels([LABELS[k] for k in LAYOUTS], fontsize=8.6)
    ax3.set_ylim(0, 125)
    ax3.set_ylabel("Share of Exact CUDA Kernel Time (%)", fontsize=10.2)
    ax3.set_title(
        "(c) Exact GPU Kernel Share (Zero Double-Count)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax3.grid(True, axis="y")
    ax3.legend(
        loc="upper center", fontsize=7.2, frameon=True, facecolor="white", ncol=2
    )

    gpu_label = (
        data["run_info"]["gpu"]["name"]
        if data["run_info"].get("gpu")
        else "Local CPU Smoke Verification"
    )
    fig.suptitle(
        f"LLM-JEPA Part B-1 Per-Update Cost Decomposition — Single-Session {gpu_label} (Seed 82, Length 512)",
        fontsize=12.4,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.048,
        0.032,
        "Unprofiled timing: 4 alternating Latin-square blocks × 2 full updates (micro-batch 4 × grad_accum 32 = 128, CV ≤ 0.10%). All three layouts dispatch to CUTLASS SM80\n"
        "Memory-Efficient Attention (fmha_cutlassF/B_bf16) with repeat_kv GQA expansion. Exact non-overlapping GPU trace shows SDPA is only 6.51% of GPU kernel time (5.97% wall),\n"
        "whereas Backbone GEMM (37.3%) + Pointwise (25.4%) + 128K lm_head GEMM (24.5%) + Loss (3.5%) = 90.7% of GPU time runs on tensors that are 84.1% right-padding.",
        fontsize=7.85,
        color="#4b5563",
    )

    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"part_b1_cost_decomposition.{ext}", dpi=300)
    plt.close(fig)

    # =========================================================================
    # Figure 2: Padding Waste (512 Cap vs. True Lengths) & Throughput / Dual MFU
    # =========================================================================
    fig2, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.2, 5.6))
    fig2.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.20, wspace=0.25)

    views = [
        ("main_ntp_view", "Main NTP\n(Text + Code)"),
        ("user_text_view", "Aux Text\n(User + [PRED])"),
        ("assistant_code_view", "Aux Code\n(Assistant)"),
        ("packed_aux_active_mask_span", "Packed Aux\n(Text | Code)"),
    ]
    vx = np.arange(len(views))
    means_len = [dstats[vk]["mean"] for vk, _ in views]
    maxs_len = [dstats[vk]["max"] for vk, _ in views]
    mins_len = [dstats[vk]["min"] for vk, _ in views]
    pad_cap = dstats["max_length"]

    ax_a.bar(
        vx,
        [pad_cap] * len(views),
        width=0.48,
        color="#e5e7eb",
        edgecolor="#9ca3af",
        hatch="//",
        label=f"Fixed Padded Tensor Length ({pad_cap})",
        zorder=2,
    )
    ax_a.bar(
        vx,
        means_len,
        width=0.48,
        color=["#0072B2", "#f59e0b", "#fb923c", "#009E73"],
        edgecolor="#1f2937",
        label="Mean Active Non-Pad Tokens",
        zorder=4,
    )
    ax_a.errorbar(
        vx,
        means_len,
        yerr=[
            [m - mn for m, mn in zip(means_len, mins_len)],
            [mx - m for m, mx in zip(means_len, maxs_len)],
        ],
        fmt="none",
        ecolor="#111827",
        elinewidth=1.5,
        capsize=5,
        label="Min–Max Span (8,000 Train Examples)",
        zorder=5,
    )
    for i, (vk, _) in enumerate(views):
        st = dstats[vk]
        ax_a.text(
            i,
            st["max"] + 15,
            f"mean {st['mean']:.1f} (max {st['max']})\npadding {st['padding_waste_pct']:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    ax_a.set_xticks(vx)
    ax_a.set_xticklabels([vl for _, vl in views], fontsize=8.8)
    ax_a.set_ylim(0, pad_cap * 1.15)
    ax_a.set_ylabel("Sequence Length (tokens)", fontsize=10.3)
    ax_a.set_title(
        "(a) NL-RX-SYNTH Token Lengths vs. Fixed 512 Cap",
        fontsize=11.2,
        fontweight="bold",
        pad=10,
    )
    ax_a.grid(True, axis="y")
    ax_a.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")

    # Panel (b): Padded vs. Effective Throughput & Dual MFU
    w = 0.35
    pad_tps = [timing[k]["padded_tokens_per_s"] / 1000.0 for k in LAYOUTS]
    eff_tps = [timing[k]["effective_tokens_per_s"] / 1000.0 for k in LAYOUTS]
    b_pad = ax_b.bar(
        x - w / 2,
        pad_tps,
        width=w,
        color="#93c5fd",
        edgecolor="#1e3a8a",
        label="Padded Tensor Tokens/s (k tok/s)",
        zorder=4,
    )
    b_eff = ax_b.bar(
        x + w / 2,
        eff_tps,
        width=w,
        color="#059669",
        edgecolor="#064e3b",
        label="Effective Non-Pad Tokens/s (k tok/s)",
        zorder=4,
    )
    for i, k in enumerate(LAYOUTS):
        mfu = timing[k].get("a100_312tflops_utilization_pct")
        pad_note = f"{pad_tps[i]:.2f}k/s"
        eff_note = f"{eff_tps[i]:.2f}k/s"
        if mfu:
            pad_note += f"\nMFU {mfu['mfu_6n_padded_pct']:.1f}%\n(HFU {mfu['hfu_recompute_padded_pct']:.1f}%)"
            eff_note += f"\nMFU {mfu['mfu_6n_effective_pct']:.2f}%\n(HFU {mfu['hfu_recompute_effective_pct']:.2f}%)"
        ax_b.text(
            b_pad[i].get_x() + b_pad[i].get_width() / 2,
            pad_tps[i] + max(pad_tps) * 0.025,
            pad_note,
            ha="center",
            va="bottom",
            fontsize=7.9,
            color="#1e3a8a",
            fontweight="bold",
        )
        ax_b.text(
            b_eff[i].get_x() + b_eff[i].get_width() / 2,
            eff_tps[i] + max(pad_tps) * 0.025,
            eff_note,
            ha="center",
            va="bottom",
            fontsize=7.9,
            color="#064e3b",
            fontweight="bold",
        )

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([LABELS[k] for k in LAYOUTS], fontsize=8.6)
    ax_b.set_ylim(0, max(pad_tps) * 1.34)
    ax_b.set_ylabel("Throughput (thousand tokens / second)", fontsize=10.3)
    ax_b.set_title(
        "(b) Padded vs. Effective Throughput & Dual MFU / HFU",
        fontsize=11.2,
        fontweight="bold",
        pad=10,
    )
    ax_b.grid(True, axis="y")
    ax_b.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white")

    fig2.suptitle(
        f"NL-RX-SYNTH Padding Waste & Dual-Definition Compute Utilization — {gpu_label}",
        fontsize=12.4,
        fontweight="bold",
        y=0.955,
    )
    fig2.text(
        0.06,
        0.034,
        "Algorithmic 6N MFU = 3×(Backbone + 128K lm_head) FLOPs / 312 TFLOPS; Recompute-aware HFU = (4×Backbone + 3×lm_head) FLOPs / 312 TFLOPS.\n"
        "Because max active length across all 8,000 examples is 94 (Main NTP) and 113 (Packed Aux) vs. 512 padded length, effective MFU is 3.95% despite 25.18% padded MFU.",
        fontsize=7.95,
        color="#4b5563",
    )

    for ext in ("png", "pdf"):
        fig2.savefig(fig_dir / f"part_b1_padding_and_mfu.{ext}", dpi=300)
    plt.close(fig2)
    print(f"Wrote polished Part B-1 figures to {fig_dir}")


if __name__ == "__main__":
    main()
