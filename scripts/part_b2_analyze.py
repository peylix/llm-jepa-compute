"""Part B-2 Final Analysis: Correctness Gate Summary, Ablation Plots, McNemar/DFA Validation & Frontier.

Consumes:
  - Stage 1 Part A summary: ``results/part_a/stage1_part_a_summary.json``
  - Stage 2 Part B-1 summary: ``results/part_b1/part_b1_a100_results.json``
  - Stage 3a H1 gate: ``results/part_b2/part_b2_gate_h1_job54612.json``
  - Stage 3a H2 gate & benchmark: ``results/part_b2/part_b2_h2_a100_gate_results.json``
  - Stage 3b full 4-epoch train + 2,000-example eval (optional until Stage 3b completes):
      ``results/part_b2/full_jepa_packed_h2b_active_lm_head/{run_summary.json,predictions.jsonl}``
      ``results/part_b2/full_ntp_active_lm_head/{run_summary.json,predictions.jsonl}``

Outputs:
  - ``results/part_b2/part_b2_full_analysis.json``
  - ``results/part_b2/figures/part_b2_correctness_gates.{png,pdf}``
  - ``results/part_b2/figures/part_b2_ablation_and_memory.{png,pdf}``
  - ``results/part_b2/figures/part_b2_accuracy_time_memory_frontier.{png,pdf}`` (when Stage 3b data present)
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache-llm-jepa")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa_hpml.regex_dfa import (  # noqa: E402
    RegexComplexityError,
    RegexSyntaxError,
    compile_regex_dfa,
    equivalent_with_witness,
)

PART_A_DIR = REPO_ROOT / "part-a-predictions"
RESULTS_A = REPO_ROOT / "results" / "part_a" / "stage1_part_a_summary.json"
RESULTS_B2 = REPO_ROOT / "results" / "part_b2"
FIG_DIR = RESULTS_B2 / "figures"


def setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


def paired_mcnemar(a: list[bool], b: list[bool]) -> dict[str, Any]:
    assert len(a) == len(b)
    n = len(a)
    n11 = sum(x and y for x, y in zip(a, b))
    n10 = sum(x and (not y) for x, y in zip(a, b))
    n01 = sum((not x) and y for x, y in zip(a, b))
    n00 = sum((not x) and (not y) for x, y in zip(a, b))
    disc = n10 + n01
    diff_pp = 100.0 * (sum(a) - sum(b)) / n
    # Paired Wald SE for difference of proportions
    se_pp = 100.0 * math.sqrt(max(0.0, (n10 + n01) - ((n10 - n01) ** 2) / n)) / n
    ci_lo = diff_pp - 1.959963984540054 * se_pp
    ci_hi = diff_pp + 1.959963984540054 * se_pp
    exact_p = float(binomtest(min(n10, n01), disc, 0.5).pvalue) if disc > 0 else 1.0
    return {
        "n": n,
        "a_pct": round(100.0 * sum(a) / n, 2),
        "b_pct": round(100.0 * sum(b) / n, 2),
        "diff_pp": round(diff_pp, 2),
        "paired_se_pp": round(se_pp, 2),
        "ci95_pp": [round(ci_lo, 2), round(ci_hi, 2)],
        "both_correct": n11,
        "a_only_b": n10,
        "b_only_c": n01,
        "both_wrong": n00,
        "discordant": disc,
        "mcnemar_exact_p": round(exact_p, 6),
    }


def evaluate_predictions_dfa(records: list[dict[str, Any]]) -> dict[str, Any]:
    em_flags: list[bool] = []
    dfa_flags: list[bool] = []
    valid_syntax = 0
    non_em_dfa_eq = 0
    for rec in records:
        pred = rec["prediction"]
        tgt = rec["target"]
        em = bool(pred == tgt)
        em_flags.append(em)
        if em:
            dfa_flags.append(True)
            valid_syntax += 1
        else:
            try:
                p_dfa = compile_regex_dfa(pred, "brics_delim")
                t_dfa = compile_regex_dfa(tgt, "brics_delim")
                valid_syntax += 1
                eq, _ = equivalent_with_witness(p_dfa, t_dfa)
            except (RegexSyntaxError, RegexComplexityError):
                eq = False
            dfa_flags.append(bool(eq))
            if eq:
                non_em_dfa_eq += 1
    n = len(records)
    em_k = sum(em_flags)
    dfa_k = sum(dfa_flags)
    return {
        "n": n,
        "em_correct": em_k,
        "em_pct": round(100.0 * em_k / n, 2),
        "em_wilson95_pct": [round(x, 2) for x in wilson_ci(em_k, n)],
        "dfa_correct": dfa_k,
        "dfa_pct": round(100.0 * dfa_k / n, 2),
        "dfa_wilson95_pct": [round(x, 2) for x in wilson_ci(dfa_k, n)],
        "non_em_dfa_equiv": non_em_dfa_eq,
        "valid_syntax_count": valid_syntax,
        "em_flags": em_flags,
        "dfa_flags": dfa_flags,
    }


def plot_correctness_gates(h1_data: dict[str, Any], h2_data: dict[str, Any]) -> None:
    setup_mpl()
    h1_fp32 = h1_data["gate2_numerical"]["by_dtype"]["fp32"][
        "jepa_packed_tail_trim_vs_b1"
    ]
    h1_bf16 = h1_data["gate2_numerical"]["by_dtype"]["bf16"][
        "jepa_packed_tail_trim_vs_b1"
    ]
    h1_ntp_bf16 = h1_data["gate2_numerical"]["by_dtype"]["bf16"]["ntp_tail_trim_vs_ntp"]
    h1_128_bf16 = h2_data["gate2_numerical"]["h1_align128_bf16_diagnostic"]

    h2_fp32 = h2_data["gate2_numerical"]["by_dtype"]["fp32"]
    h2_bf16 = h2_data["gate2_numerical"]["by_dtype"]["bf16"]

    def max_metric(d: dict[str, Any], key: str) -> float:
        return max(float(v[key]) for v in d.values())

    labels = [
        "H1\nTail-Trim\n(align=16)",
        "H1\nTail-Trim\n(align=128)",
        "NTP\nTail-Trim\n(vanilla)",
        "H2a\nAux-Hidden\n(JEPA-only)",
        "H2b\nActive Head\n(JEPA)",
        "NTP\nActive Head\n(Fair Ctrl)",
    ]
    bf16_hidden = [
        100.0 * max_metric(h1_bf16, "active_hidden_rel_l2"),
        100.0 * float(h1_128_bf16["active_hidden_rel_l2"]),
        100.0 * max_metric(h1_ntp_bf16, "active_hidden_rel_l2"),
        100.0
        * max_metric(h2_bf16["jepa_h2a_aux_hidden_only_vs_b1"], "active_hidden_rel_l2"),
        100.0
        * max_metric(h2_bf16["jepa_h2b_active_lm_head_vs_b1"], "active_hidden_rel_l2"),
        100.0
        * max_metric(h2_bf16["ntp_active_lm_head_vs_ntp"], "active_hidden_rel_l2"),
    ]
    bf16_grad = [
        100.0 * max_metric(h1_bf16, "grad_rel_l2"),
        100.0 * float(h1_128_bf16["grad_rel_l2"]),
        100.0 * max_metric(h1_ntp_bf16, "grad_rel_l2"),
        100.0 * max_metric(h2_bf16["jepa_h2a_aux_hidden_only_vs_b1"], "grad_rel_l2"),
        100.0 * max_metric(h2_bf16["jepa_h2b_active_lm_head_vs_b1"], "grad_rel_l2"),
        100.0 * max_metric(h2_bf16["ntp_active_lm_head_vs_ntp"], "grad_rel_l2"),
    ]
    colors = ["#d62728", "#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#17becf"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.arange(len(labels))

    b1 = ax1.bar(
        x, bf16_hidden, color=colors, width=0.62, edgecolor="#222222", linewidth=0.7
    )
    ax1.axhline(
        2.0,
        color="#c00000",
        linestyle="--",
        linewidth=1.4,
        label="Pre-registered BF16 Gate (2.0%)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylabel("Worst-Case BF16 Active Hidden Rel. L2 (%)")
    ax1.set_title("A. BF16 Hidden-State Drift (FP32 <= 0.0008% for ALL)")
    ax1.set_ylim(0, 3.55)
    for bar, val in zip(b1, bf16_hidden):
        txt = "0.00%" if val < 1e-4 else f"{val:.2f}%"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.08,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax1.legend(loc="upper right", frameon=True)

    b2 = ax2.bar(
        x, bf16_grad, color=colors, width=0.62, edgecolor="#222222", linewidth=0.7
    )
    ax2.axhline(
        5.0,
        color="#c00000",
        linestyle="--",
        linewidth=1.4,
        label="Pre-registered BF16 Gate (5.0%)",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylabel("Worst-Case BF16 Gradient Rel. L2 (%)")
    ax2.set_title("B. BF16 Gradient Drift (FP32 <= 0.004% for ALL)")
    ax2.set_ylim(0, 6.8)
    for bar, val in zip(b2, bf16_grad):
        status = "FAIL" if val > 5.0 else "PASS"
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.14,
            f"{val:.2f}%\n({status})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    ax2.legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Part B-2 Correctness Gate on A100-40GB: Why Tail Trimming Trips BF16 While H2a/H2b Pass Cleanly",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"part_b2_correctness_gates.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_ablation_and_memory(h2_data: dict[str, Any]) -> None:
    setup_mpl()
    t = h2_data["gate3_unprofiled_timing"]
    m = h2_data["gate3_memory_footprint_gib"]

    order = [
        ("ntp", "NTP\n(Baseline)", "#7f7f7f"),
        ("ntp_active_lm_head", "NTP +\nActive lm_head\n(Fair Ctrl)", "#17becf"),
        ("jepa_packed", "B1 Packed\nJEPA\n(Official)", "#d62728"),
        ("jepa_packed_vec_mask", "B1 +\nVec GPU Mask\n(Ablation)", "#ff7f0e"),
        ("jepa_packed_h2a_aux_hidden_only", "H2a\nAux-Hidden\n(JEPA-only)", "#2ca02c"),
        (
            "jepa_packed_h2b_active_lm_head",
            "H2b\nActive lm_head\n(Promoted)",
            "#1f77b4",
        ),
    ]

    x = np.arange(len(order))
    means = [t[k]["mean_s"] for k, _, _ in order]
    stds = [t[k]["std_s"] for k, _, _ in order]
    allocs = [m[k]["peak_allocated_gib"] for k, _, _ in order]
    resvs = [m[k]["peak_reserved_gib"] for k, _, _ in order]
    labels = [lbl for _, lbl, _ in order]
    colors = [col for _, _, col in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    bars = ax1.bar(
        x,
        means,
        yerr=stds,
        capsize=3,
        color=colors,
        width=0.62,
        edgecolor="#222222",
        linewidth=0.7,
    )
    ax1.axhline(
        t["jepa_packed"]["mean_s"] * 0.90,
        color="#c00000",
        linestyle="--",
        linewidth=1.2,
        label="10% Promotion Gate vs B1 (11.32s)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Full Optimizer Update Time (s)")
    ax1.set_title("A. Single-Session A100 Update Latency (4 Alternating Blocks)")
    ax1.set_ylim(0, 16.2)
    for bar, (k, _, _) in zip(bars, order):
        val = t[k]["mean_s"]
        if k == "ntp":
            sub = "1.00×"
        elif k == "ntp_active_lm_head":
            sub = f"−{100 * (1 - val / t['ntp']['mean_s']):.1f}% NTP"
        elif k == "jepa_packed":
            sub = "2.09× NTP"
        else:
            sub = f"{t[k]['change_vs_b1_pct']:+.1f}% B1"
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.25,
            f"{val:.2f}s\n({sub})",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax1.legend(loc="upper right", frameon=True)

    w = 0.36
    b_a = ax2.bar(
        x - w / 2,
        allocs,
        width=w,
        color=colors,
        edgecolor="#222222",
        linewidth=0.7,
        label="Peak Allocated (GiB)",
    )
    b_r = ax2.bar(
        x + w / 2,
        resvs,
        width=w,
        color=colors,
        alpha=0.45,
        edgecolor="#222222",
        linewidth=0.7,
        hatch="//",
        label="Peak Reserved (GiB)",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel("Peak GPU Memory Footprint (GiB)")
    ax2.set_title("B. Peak A100 VRAM: H2b Drops Below Baseline NTP")
    ax2.set_ylim(0, 21.0)
    for bar, val in zip(b_a, allocs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.25,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle(
        "Part B-2 Ablation & Memory Footprint on Single A100-SXM4-40GB (NL-RX-SYNTH, CV <= 0.20%)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"part_b2_ablation_and_memory.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_frontier(points: list[dict[str, Any]]) -> None:
    setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0))

    handles = []
    labels = []
    for ax, metric_key, title in [
        (ax1, "em_pct", "A. Exact-Match Accuracy vs. Training Time"),
        (ax2, "dfa_pct", "B. Extended-Regex DFA Equivalence vs. Training Time"),
    ]:
        for pt in points:
            sz = 55 + (pt["peak_alloc_gib"] - 10.0) * 28.0
            sc = ax.scatter(
                pt["train_min"],
                pt[metric_key],
                s=max(75, sz),
                color=pt["color"],
                marker=pt["marker"],
                edgecolor="#111111",
                linewidth=1.0,
                zorder=5,
                label=f"{pt['label']} ({pt['peak_alloc_gib']:.2f} GiB)",
            )
            if ax is ax1:
                handles.append(sc)
                labels.append(f"{pt['label']} ({pt['peak_alloc_gib']:.2f} GiB)")
            dx, dy = pt.get(f"offset_{metric_key}", pt.get("offset", (1.2, 0.8)))
            ax.annotate(
                f"{pt['short']}\n{pt[metric_key]:.2f}% | {pt['train_min']:.1f}m",
                xy=(pt["train_min"], pt[metric_key]),
                xytext=(pt["train_min"] + dx, pt[metric_key] + dy),
                fontsize=8.0,
                fontweight="bold" if pt.get("highlight") else "normal",
                arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.7}
                if abs(dx) > 2.5 or abs(dy) > 1.5
                else None,
            )

        m4 = next(p for p in points if p["id"] == "M4_jepa_packed")
        h2b = next(p for p in points if p["id"] == "M4_h2b")
        ax.annotate(
            "",
            xy=(h2b["train_min"], h2b[metric_key]),
            xytext=(m4["train_min"], m4[metric_key]),
            arrowprops={"arrowstyle": "->", "color": "#1f77b4", "lw": 2.0, "ls": "--"},
            zorder=4,
        )

        ax.set_xlabel(
            "4-Epoch Training Time Excluding Checkpoint Save (minutes, single A100)"
        )
        ax.set_ylabel("Test Accuracy on 2,000 NL-RX-SYNTH Examples (%)")
        ax.set_title(title)
        ax.set_xlim(14, 85)
        ax.set_ylim(
            42 if metric_key == "em_pct" else 76, 76 if metric_key == "em_pct" else 93.5
        )

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.08),
        frameon=True,
        fontsize=8.3,
    )
    fig.suptitle(
        "Accuracy–Time–Memory Pareto Frontier (Llama-3.2-1B-Instruct, NL-RX-SYNTH, seed 82; Marker Size = Peak VRAM)",
        fontsize=12.0,
        fontweight="bold",
        y=1.00,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    for ext in ("png", "pdf"):
        fig.savefig(
            FIG_DIR / f"part_b2_accuracy_time_memory_frontier.{ext}",
            bbox_inches="tight",
        )
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    h1_data = json.loads((RESULTS_B2 / "part_b2_gate_h1_job54612.json").read_text())
    h2_data = json.loads((RESULTS_B2 / "part_b2_h2_a100_gate_results.json").read_text())
    part_a_summary = json.loads(RESULTS_A.read_text())

    plot_correctness_gates(h1_data, h2_data)
    plot_ablation_and_memory(h2_data)
    print("Generated correctness gate and ablation/memory figures.")

    jepa_h2b_dir = RESULTS_B2 / "full_jepa_packed_h2b_active_lm_head"
    ntp_act_dir = RESULTS_B2 / "full_ntp_active_lm_head"

    out: dict[str, Any] = {
        "stage3a_h1_gate": h1_data["promotion_decision"],
        "stage3a_h2_gate": h2_data["promotion_decision"],
        "stage3a_h2_timing": h2_data["gate3_unprofiled_timing"],
        "stage3a_h2_memory": h2_data["gate3_memory_footprint_gib"],
        "stage3b_available": False,
    }

    if (jepa_h2b_dir / "predictions.jsonl").exists() and (
        ntp_act_dir / "predictions.jsonl"
    ).exists():
        print(
            "Found Stage 3b predictions — running full DFA equivalence & paired McNemar analysis..."
        )
        h2b_sum = json.loads((jepa_h2b_dir / "run_summary.json").read_text())
        ntp_sum = json.loads((ntp_act_dir / "run_summary.json").read_text())

        eval_map: dict[str, dict[str, Any]] = {}
        for mname in ("M1_ntp", "M2_ntp_longer", "M3_jepa_3seq", "M4_jepa_packed"):
            eval_map[mname] = evaluate_predictions_dfa(
                load_jsonl(PART_A_DIR / mname / "predictions.jsonl")
            )
        eval_map["M4_h2b_active_lm_head"] = evaluate_predictions_dfa(
            load_jsonl(jepa_h2b_dir / "predictions.jsonl")
        )
        eval_map["M1_ntp_active_lm_head"] = evaluate_predictions_dfa(
            load_jsonl(ntp_act_dir / "predictions.jsonl")
        )

        comparisons = [
            ("M4_h2b_active_lm_head", "M4_jepa_packed"),
            ("M4_h2b_active_lm_head", "M3_jepa_3seq"),
            ("M1_ntp_active_lm_head", "M1_ntp"),
            ("M4_h2b_active_lm_head", "M1_ntp_active_lm_head"),
            ("M4_h2b_active_lm_head", "M1_ntp"),
        ]
        mcnemar_res: dict[str, Any] = {}
        for a, b in comparisons:
            key = f"{a}_vs_{b}"
            mcnemar_res[key] = {
                "em": paired_mcnemar(eval_map[a]["em_flags"], eval_map[b]["em_flags"]),
                "dfa": paired_mcnemar(
                    eval_map[a]["dfa_flags"], eval_map[b]["dfa_flags"]
                ),
            }

        # Strip per-example flag arrays for compact summary JSON
        compact_eval = {
            k: {fk: fv for fk, fv in v.items() if fk not in ("em_flags", "dfa_flags")}
            for k, v in eval_map.items()
        }

        h2b_min = h2b_sum["training"]["train_wall_no_save_min"]
        ntp_min = ntp_sum["training"]["train_wall_no_save_min"]
        h2b_alloc = h2b_sum["training"]["peak_allocated_gib"]
        ntp_alloc = ntp_sum["training"]["peak_allocated_gib"]

        out["stage3b_available"] = True
        out["stage3b_training"] = {
            "M4_h2b_active_lm_head": {
                "train_wall_no_save_min": h2b_min,
                "sec_per_update": h2b_sum["training"]["sec_per_update"],
                "peak_allocated_gib": h2b_alloc,
                "peak_reserved_gib": h2b_sum["training"]["peak_reserved_gib"],
                "speedup_vs_M4_jepa_packed_pct": round(
                    100.0 * (55.18 - h2b_min) / 55.18, 2
                ),
                "speedup_vs_M3_jepa_3seq_pct": round(
                    100.0 * (73.39 - h2b_min) / 73.39, 2
                ),
                "memory_saved_vs_M4_gib": round(15.44 - h2b_alloc, 2),
            },
            "M1_ntp_active_lm_head": {
                "train_wall_no_save_min": ntp_min,
                "sec_per_update": ntp_sum["training"]["sec_per_update"],
                "peak_allocated_gib": ntp_alloc,
                "peak_reserved_gib": ntp_sum["training"]["peak_reserved_gib"],
                "speedup_vs_M1_ntp_pct": round(100.0 * (25.55 - ntp_min) / 25.55, 2),
            },
            "fair_4epoch_time_ratio_h2b_vs_ntp_active": round(h2b_min / ntp_min, 4),
            "baseline_4epoch_time_ratio_M4_vs_M1": round(55.18 / 25.55, 4),
            "baseline_4epoch_time_ratio_M3_vs_M1": round(73.39 / 25.55, 4),
        }
        out["stage3b_accuracy_and_dfa"] = compact_eval
        out["stage3b_paired_mcnemar"] = mcnemar_res

        points = [
            {
                "id": "M1_ntp",
                "short": "M1 NTP",
                "label": "M1 NTP (4 ep)",
                "train_min": 25.55,
                "peak_alloc_gib": 12.32,
                "em_pct": compact_eval["M1_ntp"]["em_pct"],
                "dfa_pct": compact_eval["M1_ntp"]["dfa_pct"],
                "color": "#7f7f7f",
                "marker": "o",
                "offset_em_pct": (2.5, 1.2),
                "offset_dfa_pct": (3.2, -2.0),
            },
            {
                "id": "M1_active",
                "short": "M1* NTP (H2b Fair)",
                "label": "M1* NTP Active lm_head",
                "train_min": ntp_min,
                "peak_alloc_gib": ntp_alloc,
                "em_pct": compact_eval["M1_ntp_active_lm_head"]["em_pct"],
                "dfa_pct": compact_eval["M1_ntp_active_lm_head"]["dfa_pct"],
                "color": "#17becf",
                "marker": "D",
                "offset_em_pct": (4.0, -2.2),
                "offset_dfa_pct": (-4.5, -4.5),
            },
            {
                "id": "M2_ntp_longer",
                "short": "M2 NTP-Long (11.5 ep)",
                "label": "M2 NTP Time-Matched",
                "train_min": 73.40,
                "peak_alloc_gib": 12.32,
                "em_pct": compact_eval["M2_ntp_longer"]["em_pct"],
                "dfa_pct": compact_eval["M2_ntp_longer"]["dfa_pct"],
                "color": "#8c564b",
                "marker": "s",
                "offset_em_pct": (-16.0, 2.2),
                "offset_dfa_pct": (-16.0, 1.8),
            },
            {
                "id": "M3_jepa_3seq",
                "short": "M3 JEPA 3-Seq (B0)",
                "label": "M3 JEPA 3-Seq (B0)",
                "train_min": 73.39,
                "peak_alloc_gib": 18.54,
                "em_pct": compact_eval["M3_jepa_3seq"]["em_pct"],
                "dfa_pct": compact_eval["M3_jepa_3seq"]["dfa_pct"],
                "color": "#ff7f0e",
                "marker": "^",
                "offset_em_pct": (-12.0, 2.2),
                "offset_dfa_pct": (-12.0, 1.7),
            },
            {
                "id": "M4_jepa_packed",
                "short": "M4 JEPA Packed (B1)",
                "label": "M4 JEPA Packed (B1)",
                "train_min": 55.18,
                "peak_alloc_gib": 15.44,
                "em_pct": compact_eval["M4_jepa_packed"]["em_pct"],
                "dfa_pct": compact_eval["M4_jepa_packed"]["dfa_pct"],
                "color": "#d62728",
                "marker": "P",
                "offset_em_pct": (2.2, -3.5),
                "offset_dfa_pct": (2.2, -2.5),
            },
            {
                "id": "M4_h2b",
                "short": "B2_H2b JEPA (Ours)",
                "label": "B2_H2b Packed JEPA (Ours)",
                "train_min": h2b_min,
                "peak_alloc_gib": h2b_alloc,
                "em_pct": compact_eval["M4_h2b_active_lm_head"]["em_pct"],
                "dfa_pct": compact_eval["M4_h2b_active_lm_head"]["dfa_pct"],
                "color": "#1f77b4",
                "marker": "*",
                "highlight": True,
                "offset_em_pct": (-14.0, 3.2),
                "offset_dfa_pct": (-14.0, 2.2),
            },
        ]
        plot_frontier(points)
        print("Generated Accuracy–Time–Memory Pareto Frontier figure.")

    out_path = RESULTS_B2 / "part_b2_full_analysis.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
