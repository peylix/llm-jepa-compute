"""Comprehensive Post-Review Analysis & Publication Figure Suite (Tasks 1–6).

Evaluates all historical Part A runs, Part B-2 Dec 3 runs, and all follow-up runs
(Task 1 same-day unoptimized controls, Task 2 Post-Gate H1 / H1+H2b, Task 3 seed 23,
Task 4 --supervise-eot and the --lbd 0.0 mechanism control) on:
  - Official Exact Match (EM) + 95% Wilson CI
  - Extended Regex DFA Semantic Equivalence (brics_delim) + 95% Wilson CI
  - Prefix Match (prediction.startswith(target)) & Extra-Tail-Only count
  - Paired Exact McNemar tests (EM, DFA, and Prefix Match)
  - Single-session A100 Post-Gate speed & memory ablation (Job 65158)
  - Live short demo benchmark on A100 (Job 68710), if present

Outputs:
  - ``results/final/review_followup_summary.json``
  - ``results/final/figures/fig1_accuracy_time_pareto.{png,pdf}``
  - ``results/final/figures/fig2_eot_supervision_breakdown.{png,pdf}``
  - ``results/final/figures/fig3_postgate_h1_speed_and_accuracy.{png,pdf}``
  - ``results/final/figures/fig4_multiseed_consistency.{png,pdf}``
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
RESULTS_B2 = REPO_ROOT / "results" / "part_b2"
OUT_DIR = REPO_ROOT / "results" / "final"
FIG_DIR = OUT_DIR / "figures"

# Historical Part A timing/memory metadata from progress.md & STAGE1_REPORT.zh-CN.md
PART_A_META = {
    "M1_ntp": {
        "train_min": 25.55,
        "peak_alloc_gib": 12.32,
        "peak_res_gib": 15.47,
        "mean_s": 512.0,
        "seed": 82,
        "date": "18 Oct 2026",
    },
    "M2_ntp_longer": {
        "train_min": 73.40,
        "peak_alloc_gib": 12.32,
        "peak_res_gib": 15.47,
        "mean_s": 512.0,
        "seed": 82,
        "date": "18 Oct 2026",
    },
    "M3_jepa_3seq": {
        "train_min": 73.39,
        "peak_alloc_gib": 18.54,
        "peak_res_gib": 19.84,
        "mean_s": 512.0,
        "seed": 82,
        "date": "18 Oct 2026",
    },
    "M4_jepa_packed": {
        "train_min": 55.18,
        "peak_alloc_gib": 15.44,
        "peak_res_gib": 17.90,
        "mean_s": 512.0,
        "seed": 82,
        "date": "21 Oct 2026",
    },
}

B2_RUNS = {
    "B2_H2b_dec03": "full_jepa_packed_h2b_active_lm_head",
    "M1star_dec03": "full_ntp_active_lm_head",
    "sameday_ntp": "sameday_ntp",
    "sameday_jepa_packed": "sameday_jepa_packed",
    "postgate_jepa_h1": "postgate_jepa_h1",
    "postgate_ntp_h1": "postgate_ntp_h1",
    "postgate_jepa_h1_h2b": "postgate_jepa_h1_h2b",
    "postgate_ntp_h1_h2b": "postgate_ntp_h1_h2b",
    "eot_ntp_active": "eot_ntp_active_lm_head",
    "eot_jepa_h2b": "eot_jepa_h2b",
    "seed23_jepa_h2b": "seed23_jepa_h2b",
    "seed23_ntp_active": "seed23_ntp_active",
    "seed23_jepa_h1": "seed23_jepa_h1",
    "seed23_ntp_h1": "seed23_ntp_h1",
    "lbd0_jepa_h2b": "lbd0_jepa_h2b",
}

DEMO_RESULTS = REPO_ROOT / "results" / "demo" / "demo_short_bench_results.json"


def setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.2,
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


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [
        round(100.0 * max(0.0, center - half), 2),
        round(100.0 * min(1.0, center + half), 2),
    ]


def paired_mcnemar(a: list[bool], b: list[bool]) -> dict[str, Any]:
    assert len(a) == len(b)
    n = len(a)
    n11 = sum(x and y for x, y in zip(a, b))
    n10 = sum(x and (not y) for x, y in zip(a, b))
    n01 = sum((not x) and y for x, y in zip(a, b))
    n00 = sum((not x) and (not y) for x, y in zip(a, b))
    disc = n10 + n01
    diff_pp = 100.0 * (sum(a) - sum(b)) / n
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
        "mcnemar_exact_p": exact_p,
    }


def evaluate_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    em_flags: list[bool] = []
    dfa_flags: list[bool] = []
    prefix_flags: list[bool] = []
    extra_tail_only = 0
    valid_syntax = 0
    non_em_dfa_eq = 0

    for rec in records:
        pred = rec["prediction"]
        tgt = rec["target"]
        em = bool(pred == tgt)
        pref = bool(pred.startswith(tgt))
        em_flags.append(em)
        prefix_flags.append(pref)
        if pref and not em:
            extra_tail_only += 1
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
    pref_k = sum(prefix_flags)
    return {
        "n": n,
        "em_correct": em_k,
        "em_pct": round(100.0 * em_k / n, 2),
        "em_wilson95_pct": wilson_ci(em_k, n),
        "dfa_correct": dfa_k,
        "dfa_pct": round(100.0 * dfa_k / n, 2),
        "dfa_wilson95_pct": wilson_ci(dfa_k, n),
        "prefix_correct": pref_k,
        "prefix_pct": round(100.0 * pref_k / n, 2),
        "extra_tail_only": extra_tail_only,
        "non_em_dfa_equiv": non_em_dfa_eq,
        "valid_syntax_count": valid_syntax,
        "valid_syntax_pct": round(100.0 * valid_syntax / n, 2),
        "em_flags": em_flags,
        "dfa_flags": dfa_flags,
        "prefix_flags": prefix_flags,
    }


def plot_fig1_pareto(runs: dict[str, dict[str, Any]]) -> None:
    setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.9), sharey=False)

    # Explicit data-coordinate label positions (tx, ty, ha) per panel: index 4 = EM, index 5 = DFA
    specs = [
        (
            "M1_ntp",
            "M1 NTP (Oct)",
            "#7f7f7f",
            "o",
            (31.5, 55.2, "left"),
            (29.5, 82.5, "left"),
        ),
        (
            "M2_ntp_longer",
            "M2 NTP 2.9× (Oct)",
            "#bcbd22",
            "s",
            (73.0, 55.5, "center"),
            (73.0, 81.8, "center"),
        ),
        (
            "M3_jepa_3seq",
            "M3 JEPA 3-seq (Oct)",
            "#8c564b",
            "^",
            (73.0, 76.2, "center"),
            (74.0, 91.8, "center"),
        ),
        (
            "M4_jepa_packed",
            "M4 JEPA B1 (Oct)",
            "#d62728",
            "D",
            (54.5, 75.5, "center"),
            (57.2, 91.8, "center"),
        ),
        (
            "sameday_ntp",
            "NTP Unopt (Dec 3)",
            "#555555",
            "o",
            (31.5, 48.2, "left"),
            (29.5, 85.8, "left"),
        ),
        (
            "sameday_jepa_packed",
            "JEPA B1 Unopt (Dec 3)",
            "#e31a1c",
            "D",
            (55.5, 48.8, "center"),
            (56.5, 83.2, "center"),
        ),
        (
            "M1star_dec03",
            "M1* NTP (H2b ctrl)",
            "#17becf",
            "o",
            (16.0, 43.2, "center"),
            (18.5, 79.8, "center"),
        ),
        (
            "B2_H2b_dec03",
            "H2b JEPA (Strict Win)",
            "#1f77b4",
            "*",
            (36.5, 70.8, "left"),
            (37.5, 88.3, "left"),
        ),
        (
            "postgate_ntp_h1",
            "NTP H1 Trim",
            "#9edae5",
            "v",
            (-1.8, 54.0, "left"),
            (-1.8, 82.2, "left"),
        ),
        (
            "postgate_jepa_h1",
            "JEPA H1 (Post-Gate)",
            "#2ca02c",
            "v",
            (-1.8, 60.2, "left"),
            (-1.8, 86.2, "left"),
        ),
        (
            "postgate_jepa_h1_h2b",
            "JEPA H1+H2b",
            "#006400",
            "P",
            (-1.8, 70.5, "left"),
            (-1.8, 90.2, "left"),
        ),
        (
            "eot_ntp_active",
            "NTP + EOT Sup.",
            "#9467bd",
            "X",
            (18.0, 89.8, "center"),
            (17.5, 92.3, "center"),
        ),
        (
            "eot_jepa_h2b",
            "JEPA H2b + EOT Sup.",
            "#6a3d9a",
            "X",
            (38.5, 84.5, "left"),
            (36.8, 92.2, "center"),
        ),
    ]

    for ax, metric_key, title, ylim, off_idx in [
        (
            ax1,
            "em_pct",
            "A. Exact Match (EM) vs. 4-Epoch Training Time (Seed 82)",
            (41, 93),
            4,
        ),
        (
            ax2,
            "dfa_pct",
            "B. Extended Regex DFA Equivalence vs. Training Time (Seed 82)",
            (76.5, 93.8),
            5,
        ),
    ]:
        for item in specs:
            key, lbl, col, mk = item[:4]
            tx, ty, ha = item[off_idx]
            if key not in runs:
                continue
            r = runs[key]
            x = r["train_min"]
            y = r[metric_key]
            sz = 135 if mk == "*" else (95 if mk in ("X", "P") else 68)
            ax.scatter(
                x,
                y,
                c=col,
                marker=mk,
                s=sz,
                edgecolors="#111111",
                linewidths=0.7,
                zorder=4,
            )
            ax.annotate(
                f"{lbl}\n({x:.1f}m, {y:.1f}%)",
                xy=(x, y),
                xytext=(tx, ty),
                textcoords="data",
                ha=ha,
                va="center",
                fontsize=7.2,
                color="#1a1a1a",
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor="white",
                    edgecolor="#dddddd",
                    lw=0.5,
                    alpha=0.88,
                ),
                arrowprops=dict(
                    arrowstyle="-", color="#888888", lw=0.65, shrinkA=0, shrinkB=4
                ),
                zorder=6,
            )

        # Draw arrows showing key optimization trajectories
        if "sameday_jepa_packed" in runs and "B2_H2b_dec03" in runs:
            a, b = runs["sameday_jepa_packed"], runs["B2_H2b_dec03"]
            ax.annotate(
                "",
                xy=(b["train_min"], b[metric_key]),
                xytext=(a["train_min"], a[metric_key]),
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.6, ls="--"),
            )
        if "B2_H2b_dec03" in runs and "postgate_jepa_h1_h2b" in runs:
            a, b = runs["B2_H2b_dec03"], runs["postgate_jepa_h1_h2b"]
            ax.annotate(
                "",
                xy=(b["train_min"], b[metric_key]),
                xytext=(a["train_min"], a[metric_key]),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.6, ls=":"),
            )
        if "M1star_dec03" in runs and "eot_ntp_active" in runs:
            a, b = runs["M1star_dec03"], runs["eot_ntp_active"]
            ax.annotate(
                "",
                xy=(b["train_min"], b[metric_key]),
                xytext=(a["train_min"], a[metric_key]),
                arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.8),
            )

        ax.set_xlabel("4-Epoch Training Wall Time Excluding Saves (min, A100-40GB)")
        ax.set_ylabel("Accuracy on NL-RX-SYNTH Test Set (%, n = 2,000)")
        ax.set_title(title)
        ax.set_xlim(-3, 85)
        ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80])
        ax.set_ylim(*ylim)

    fig.suptitle(
        "NL-RX-SYNTH Accuracy–Time Landscape: System Optimization (H2b, H1) vs. EOT Supervision Discovery",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    plt.subplots_adjust(wspace=0.18)  # after tight_layout so it is not overridden
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_accuracy_time_pareto.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_eot(runs: dict[str, dict[str, Any]]) -> None:
    if "eot_ntp_active" not in runs or "eot_jepa_h2b" not in runs:
        return
    setup_mpl()
    order = [
        ("sameday_ntp", "NTP Unopt\n(No EOT)"),
        ("M1star_dec03", "NTP M1*\n(No EOT)"),
        ("lbd0_jepa_h2b", "JEPA Path\nlbd=0\n(No EOT)"),
        ("B2_H2b_dec03", "JEPA H2b\nlbd=1\n(No EOT)"),
        ("eot_ntp_active", "NTP M1*\n+ EOT Sup."),
        ("eot_jepa_h2b", "JEPA H2b\n+ EOT Sup."),
    ]
    col_map = {
        "sameday_ntp": "#7f7f7f",
        "M1star_dec03": "#17becf",
        "lbd0_jepa_h2b": "#d95f02",
        "B2_H2b_dec03": "#1f77b4",
        "eot_ntp_active": "#9467bd",
        "eot_jepa_h2b": "#6a3d9a",
    }
    order = [(k, lbl) for k, lbl in order if k in runs]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    x = np.arange(len(order))
    w = 0.25

    em_v = [runs[k]["em_pct"] for k, _ in order]
    dfa_v = [runs[k]["dfa_pct"] for k, _ in order]
    pref_v = [runs[k]["prefix_pct"] for k, _ in order]

    b1 = ax1.bar(
        x - w,
        em_v,
        width=w,
        color="#1f77b4",
        edgecolor="#222",
        lw=0.6,
        label="Exact Match (EM)",
    )
    b2 = ax1.bar(
        x,
        dfa_v,
        width=w,
        color="#2ca02c",
        edgecolor="#222",
        lw=0.6,
        label="DFA Semantic Equiv.",
    )
    b3 = ax1.bar(
        x + w,
        pref_v,
        width=w,
        color="#ff7f0e",
        edgecolor="#222",
        lw=0.6,
        label="Prefix Match (startswith)",
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=7.8)
    ax1.set_ylabel("Accuracy (%, n = 2,000)")
    ax1.set_ylim(0, 108)
    ax1.set_title("A. EM, DFA Equivalence, and Prefix Match (Fixed Date, Seed 82)")
    ax1.legend(loc="upper left", ncol=3, frameon=True, fontsize=7.8)

    tails = [runs[k]["extra_tail_only"] for k, _ in order]
    # cols = ["#7f7f7f", "#17becf", "#ff7f0e", "#1f77b4", "#9467bd", "#6a3d9a"] when all 6 runs are present
    cols = [col_map[k] for k, _ in order]
    bt = ax2.bar(x, tails, width=0.55, color=cols, edgecolor="#222", lw=0.7)
    for bar, val in zip(bt, tails):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 12,
            f"{val}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=7.4)
    ax2.set_ylabel("Examples with Correct Prefix + Extra Tail (out of 2,000)")
    ax2.set_ylim(0, max(tails) * 1.18)
    ax2.set_title("B. Generation Termination Failures (Extra-Tail-Only)")

    fig.suptitle(
        "Mechanism Verification: lbd=0 Control Isolates JEPA Cosine Loss, and <|eot_id|> Supervision Closes the Gap",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            FIG_DIR / f"fig2_eot_supervision_breakdown.{ext}", bbox_inches="tight"
        )
    plt.close(fig)


def plot_fig3_postgate_h1(
    bench: dict[str, Any], runs: dict[str, dict[str, Any]]
) -> None:
    setup_mpl()
    t = bench["gate3_unprofiled_timing"]
    m = bench["gate3_memory_footprint_gib"]

    order = [
        ("ntp", "NTP\nS=512", "#7f7f7f"),
        ("ntp_tail_trim", "NTP H1\nS~86", "#9edae5"),
        ("ntp_h1_h2b", "NTP H1+H2b\nS~86", "#17becf"),
        ("jepa_packed", "JEPA B1\nS=512", "#d62728"),
        ("jepa_packed_vec_mask_512", "B1+VecMask\nS=512", "#ff7f0e"),
        ("jepa_packed_h2b_active_lm_head", "JEPA H2b\n(Strict Win)", "#1f77b4"),
        ("jepa_packed_tail_trim", "JEPA H1\n(Post-Gate)", "#2ca02c"),
        ("jepa_packed_h1_h2b", "JEPA H1+H2b\n(Post-Gate)", "#006400"),
    ]
    x = np.arange(len(order))
    means = [t[k]["mean_step_s"] for k, _, _ in order]
    stds = [t[k]["std_step_s"] for k, _, _ in order]
    colors = [c for _, _, c in order]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    bars = ax1.bar(
        x,
        means,
        yerr=stds,
        capsize=3,
        color=colors,
        width=0.62,
        edgecolor="#222",
        lw=0.7,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.8)
    ax1.set_ylabel("Full Optimizer Update Time (s, 32 micro-steps)")
    ax1.set_ylim(0, 15.2)
    ax1.set_title("A. Single-Session A100 Step Time (Job 65158, 4 Alternating Blocks)")
    for bar, (k, _, _) in zip(bars, order):
        val = t[k]["mean_step_s"]
        red = t[k]["time_reduction_vs_b1_512_pct"]
        tag = (
            "B1 base"
            if k == "jepa_packed"
            else (f"-{red:.1f}%" if red > 0 else f"{red:+.1f}%")
        )
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.28,
            f"{val:.2f}s\n({tag})",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
        )

    # Right panel: Full 4-epoch EM & DFA comparing untrimmed vs trimmed (Seed 82, fixed date)
    acc_keys = [
        ("sameday_jepa_packed", "JEPA B1\n(Unopt)"),
        ("B2_H2b_dec03", "JEPA H2b\n(Strict Win)"),
        ("postgate_jepa_h1", "JEPA H1\n(15.0m)"),
        ("postgate_jepa_h1_h2b", "JEPA H1+H2b\n(15.2m)"),
        ("sameday_ntp", "NTP\n(Unopt)"),
        ("postgate_ntp_h1", "NTP H1\n(14.0m)"),
        ("postgate_ntp_h1_h2b", "NTP H1+H2b\n(15.0m)"),
    ]
    acc_keys = [(k, lbl) for k, lbl in acc_keys if k in runs]
    x2 = np.arange(len(acc_keys))
    w2 = 0.35
    em2 = [runs[k]["em_pct"] for k, _ in acc_keys]
    dfa2 = [runs[k]["dfa_pct"] for k, _ in acc_keys]
    be = ax2.bar(
        x2 - w2 / 2,
        em2,
        width=w2,
        color="#1f77b4",
        edgecolor="#222",
        lw=0.6,
        label="EM (%)",
    )
    bd = ax2.bar(
        x2 + w2 / 2,
        dfa2,
        width=w2,
        color="#2ca02c",
        edgecolor="#222",
        lw=0.6,
        label="DFA Equiv. (%)",
    )
    for bars_g in (be, bd):
        for bar in bars_g:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.7,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in acc_keys], fontsize=7.6)
    ax2.set_ylabel("Test Accuracy (%, n = 2,000, Seed 82)")
    ax2.set_ylim(40, 102)
    ax2.set_title("B. Post-Gate 4-Epoch Test Accuracy (No Degradation Observed)")
    ax2.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.0)

    fig.suptitle(
        "Task 2 Post-Gate Study: Tail Trimming Step Latency (micro_batch=4, 1.08× Step / 1.07× Train Ratio) and End-to-End Accuracy",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(
            FIG_DIR / f"fig3_postgate_h1_speed_and_accuracy.{ext}", bbox_inches="tight"
        )
    plt.close(fig)


def plot_fig4_multiseed(runs: dict[str, dict[str, Any]]) -> None:
    req = [
        "B2_H2b_dec03",
        "M1star_dec03",
        "seed23_jepa_h2b",
        "seed23_ntp_active",
        "postgate_jepa_h1",
        "postgate_ntp_h1",
        "seed23_jepa_h1",
        "seed23_ntp_h1",
    ]
    if not all(k in runs for k in req):
        return
    setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))

    pairs = []
    if "sameday_jepa_packed" in runs and "sameday_ntp" in runs:
        pairs.append(
            (
                "Unopt B1 vs NTP\n(Seed 82)",
                "sameday_jepa_packed",
                "sameday_ntp",
                "#7f7f7f",
            )
        )
    pairs += [
        ("H2b vs M1*\n(Seed 82)", "B2_H2b_dec03", "M1star_dec03", "#1f77b4"),
        ("H2b vs M1*\n(Seed 23)", "seed23_jepa_h2b", "seed23_ntp_active", "#4e9af1"),
        ("H1 vs NTP-H1\n(Seed 82)", "postgate_jepa_h1", "postgate_ntp_h1", "#2ca02c"),
        ("H1 vs NTP-H1\n(Seed 23)", "seed23_jepa_h1", "seed23_ntp_h1", "#66c266"),
    ]
    x = np.arange(len(pairs))
    em_d = [runs[a]["em_pct"] - runs[b]["em_pct"] for _, a, b, _ in pairs]
    dfa_d = [runs[a]["dfa_pct"] - runs[b]["dfa_pct"] for _, a, b, _ in pairs]
    cols = [c for _, _, _, c in pairs]

    b1 = ax1.bar(x, em_d, color=cols, width=0.55, edgecolor="#222", lw=0.7)
    ax1.axhline(0, color="#333", lw=0.8)
    for bar, (lbl, a, b, _), val in zip(b1, pairs, em_d):
        y, va = (val + 0.5, "bottom") if val >= 0 else (val - 0.5, "top")
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{val:+.2f} pp\n({runs[a]['em_pct']:.1f} vs {runs[b]['em_pct']:.1f})",
            ha="center",
            va=va,
            fontsize=7.8,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([p[0] for p in pairs], fontsize=8.5)
    ax1.set_ylabel("JEPA − NTP Exact Match Delta (pp)")
    ax1.set_ylim(min(0, min(em_d) - 2.0), max(em_d) * 1.28)
    ax1.set_title("A. Per-Pair Exact Match Delta (JEPA − NTP)")

    b2 = ax2.bar(x, dfa_d, color=cols, width=0.55, edgecolor="#222", lw=0.7)
    ax2.axhline(0, color="#333", lw=0.8)
    for bar, (lbl, a, b, _), val in zip(b2, pairs, dfa_d):
        y, va = (val + 0.15, "bottom") if val >= 0 else (val - 0.18, "top")
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{val:+.2f} pp\n({runs[a]['dfa_pct']:.1f} vs {runs[b]['dfa_pct']:.1f})",
            ha="center",
            va=va,
            fontsize=7.8,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([p[0] for p in pairs], fontsize=8.5)
    ax2.set_ylabel("JEPA − NTP DFA Equivalence Delta (pp)")
    ax2.set_ylim(-1.1, max(dfa_d) * 1.42 + 0.5)
    ax2.set_title("B. Per-Pair DFA Equivalence Delta (JEPA − NTP)")

    fig.suptitle(
        "Same-Script Paired JEPA − NTP Deltas Across Configurations and Seeds (Default Masking, No EOT Supervision)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig4_multiseed_consistency.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    runs: dict[str, dict[str, Any]] = {}
    flags: dict[str, dict[str, list[bool]]] = {}

    # 1. Load Part A historical predictions
    for name, meta in PART_A_META.items():
        p_path = PART_A_DIR / name / "predictions.jsonl"
        if p_path.exists():
            res = evaluate_predictions(load_jsonl(p_path))
            flags[name] = {
                k: res.pop(k) for k in ("em_flags", "dfa_flags", "prefix_flags")
            }
            runs[name] = {
                **meta,
                **res,
                "source": "Part A (historical)",
                "supervise_eot": False,
            }

    # 2. Load Part B-2 & follow-up runs
    for name, subdir in B2_RUNS.items():
        dpath = RESULTS_B2 / subdir
        pred_path = dpath / "predictions.jsonl"
        sum_path = dpath / "run_summary.json"
        if not pred_path.exists() or not sum_path.exists():
            continue
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        res = evaluate_predictions(load_jsonl(pred_path))
        flags[name] = {k: res.pop(k) for k in ("em_flags", "dfa_flags", "prefix_flags")}
        runs[name] = {
            "mode": summary.get("mode"),
            "train_min": summary["training"]["train_wall_no_save_min"],
            "sec_per_update": summary["training"]["sec_per_update"],
            "peak_alloc_gib": summary["training"]["peak_allocated_gib"],
            "peak_res_gib": summary["training"]["peak_reserved_gib"],
            "mean_s": summary["training"]["s_trim_stats"]["mean_s_trim"],
            "eval_wall_s": summary["evaluation"]["eval_wall_s"],
            "total_gpu_hours": summary["gpu_time_ledger"]["total_gpu_hours"],
            "seed": summary["settings"]["seed"],
            "fixed_date": summary["settings"].get(
                "fixed_date", "03 Dec 2026 (implicit)"
            ),
            "supervise_eot": bool(summary["settings"].get("supervise_eot", False)),
            "lbd": float(summary["settings"].get("lbd", 1.0)),
            **res,
        }

    # 3. Paired McNemar tests
    pair_specs = [
        # Headline Dec 3 comparison & historical Part A pairs
        ("B2_H2b_dec03", "M1star_dec03"),
        ("M4_jepa_packed", "M1_ntp"),
        ("M3_jepa_3seq", "M1_ntp"),
        # Task 1: Same-day controlled isolation
        ("M1star_dec03", "sameday_ntp"),
        ("B2_H2b_dec03", "sameday_jepa_packed"),
        ("sameday_jepa_packed", "sameday_ntp"),
        ("sameday_ntp", "M1_ntp"),
        ("sameday_jepa_packed", "M4_jepa_packed"),
        # Task 2: Post-Gate H1 & H1+H2b BF16 shape-drift sensitivity
        ("postgate_jepa_h1", "sameday_jepa_packed"),
        ("postgate_jepa_h1", "B2_H2b_dec03"),
        ("postgate_jepa_h1_h2b", "sameday_jepa_packed"),
        ("postgate_jepa_h1_h2b", "B2_H2b_dec03"),
        ("postgate_ntp_h1", "sameday_ntp"),
        ("postgate_ntp_h1", "M1star_dec03"),
        ("postgate_ntp_h1_h2b", "sameday_ntp"),
        ("postgate_ntp_h1_h2b", "M1star_dec03"),
        ("postgate_jepa_h1", "postgate_ntp_h1"),
        ("postgate_jepa_h1_h2b", "postgate_ntp_h1_h2b"),
        # Task 3: Seed 23 replication
        ("seed23_jepa_h2b", "seed23_ntp_active"),
        ("seed23_jepa_h1", "seed23_ntp_h1"),
        ("seed23_jepa_h1", "seed23_jepa_h2b"),
        ("seed23_ntp_h1", "seed23_ntp_active"),
        # Task 4: <|eot_id|> supervision
        ("eot_ntp_active", "M1star_dec03"),
        ("eot_ntp_active", "sameday_ntp"),
        ("eot_jepa_h2b", "B2_H2b_dec03"),
        ("eot_jepa_h2b", "eot_ntp_active"),
        # Task 4 mechanism control: --lbd 0.0 (same H2b path, JEPA cosine term disabled)
        ("lbd0_jepa_h2b", "M1star_dec03"),
        ("B2_H2b_dec03", "lbd0_jepa_h2b"),
        ("sameday_jepa_packed", "lbd0_jepa_h2b"),
    ]
    mcnemar: dict[str, Any] = {}
    for a, b in pair_specs:
        if a in flags and b in flags:
            mcnemar[f"{a}_vs_{b}"] = {
                "em": paired_mcnemar(flags[a]["em_flags"], flags[b]["em_flags"]),
                "dfa": paired_mcnemar(flags[a]["dfa_flags"], flags[b]["dfa_flags"]),
                "prefix": paired_mcnemar(
                    flags[a]["prefix_flags"], flags[b]["prefix_flags"]
                ),
            }

    bench_path = RESULTS_B2 / "part_b2_post_gate_h1_bench_results.json"
    bench = (
        json.loads(bench_path.read_text(encoding="utf-8"))
        if bench_path.exists()
        else None
    )
    demo_payload = (
        json.loads(DEMO_RESULTS.read_text(encoding="utf-8"))
        if DEMO_RESULTS.exists()
        else None
    )

    out_payload = {
        "runs": runs,
        "paired_mcnemar": mcnemar,
        "postgate_bench_summary": bench.get("promotion_decision") if bench else None,
        "postgate_bench_timing": bench.get("gate3_unprofiled_timing")
        if bench
        else None,
        "postgate_bench_memory": bench.get("gate3_memory_footprint_gib")
        if bench
        else None,
        "demo_short_bench_a100": demo_payload.get("results") if demo_payload else None,
    }
    out_json = OUT_DIR / "review_followup_summary.json"
    out_json.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")

    # Generate all 4 figures
    plot_fig1_pareto(runs)
    plot_fig2_eot(runs)
    if bench:
        plot_fig3_postgate_h1(bench, runs)
    plot_fig4_multiseed(runs)

    # Print readable console summary
    print("=== ALL EVALUATED RUNS ===")
    print(
        f"{'Name':24s} | {'Seed':>4s} | {'EOT':>3s} | {'Time(m)':>7s} | {'GiB':>5s} | {'MeanS':>5s} | {'EM%':>6s} | {'DFA%':>6s} | {'Pref%':>6s} | {'Tail':>4s} | {'Syn%':>6s}"
    )
    print("-" * 106)
    for k, r in runs.items():
        print(
            f"{k:24s} | {r['seed']:4d} | {'Y' if r['supervise_eot'] else 'N':>3s} | "
            f"{r['train_min']:7.2f} | {r['peak_alloc_gib']:5.2f} | {r['mean_s']:5.1f} | "
            f"{r['em_pct']:6.2f} | {r['dfa_pct']:6.2f} | {r['prefix_pct']:6.2f} | "
            f"{r['extra_tail_only']:4d} | {r['valid_syntax_pct']:6.2f}"
        )

    print("\n=== KEY PAIRED MCNEMAR TESTS ===")
    for k, v in mcnemar.items():
        em, dfa = v["em"], v["dfa"]
        print(
            f"{k:44s} | EM: {em['diff_pp']:+6.2f} pp (p={em['mcnemar_exact_p']:.3g}) | "
            f"DFA: {dfa['diff_pp']:+6.2f} pp (p={dfa['mcnemar_exact_p']:.3g})"
        )
    print(f"\nWrote {out_json} and figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
