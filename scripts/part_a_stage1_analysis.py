"""Part A Stage 1 CPU post-hoc analysis for NL-RX-SYNTH (seed 82, 1x A100-40GB).

Executes the three Stage 1 deliverables defined in ``next_steps.md`` Section 3:
  1. Exact paired McNemar tests (with 2x2 contingency tables, exact two-sided
     binomial p-values, mid-p values, continuity-corrected chi2, paired SE,
     Newcombe/Wald 95% CIs, and Holm-Bonferroni multiplicity adjustment) for
     M3_jepa_3seq vs. M4_jepa_packed and against M1_ntp / M2_ntp_longer.
  2. Extended regular-expression DFA semantic equivalence evaluation via
     ``jepa_hpml.regex_dfa`` (supporting ``~`` complement and ``&`` intersection
     under ``dk.brics.automaton.RegExp`` formal semantics), reporting parseable
     coverage, semantic accuracy, and generation-termination error taxonomy.
  3. Publication-ready Accuracy-Time-Memory and EM-vs-DFA benchmark figures.

Usage (pure CPU, no GPU required):
    .venv/bin/python scripts/part_a_stage1_analysis.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache-llm-jepa")

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa_hpml.regex_dfa import (  # noqa: E402
    RegexComplexityError,
    RegexSyntaxError,
    compile_regex_dfa,
    equivalent_with_witness,
)

# Frozen Part A training & memory metadata from progress.md / next_steps.md §1.2
FROZEN_METADATA = {
    "M1_ntp": {
        "short_label": "M1: Standard NTP",
        "plot_label": "M1: Standard NTP\n(4 ep, 252 upd)",
        "family": "NTP",
        "epochs": 4.0,
        "updates": 252,
        "train_min_excl_save": 25.55,
        "train_min_incl_save": 31.80,
        "time_ratio_vs_m1": 1.00,
        "peak_alloc_gib": 12.32,
        "peak_reserved_gib": 15.47,
        "lr_schedule": "Linear by optimizer step (252 updates)",
        "color": "#0072B2",
        "marker": "o",
    },
    "M2_ntp_longer": {
        "short_label": "M2: Time-Matched NTP",
        "plot_label": "M2: Time-Matched NTP*\n(11.50 ep, 724 upd)",
        "family": "NTP",
        "epochs": 11.496,
        "updates": 724,
        "train_min_excl_save": 73.40,
        "train_min_incl_save": None,
        "time_ratio_vs_m1": 73.40 / 25.55,
        "peak_alloc_gib": 12.32,
        "peak_reserved_gib": None,
        "lr_schedule": "Linear by elapsed wall-clock time (target 73.39 min)",
        "color": "#56B4E9",
        "marker": "s",
    },
    "M3_jepa_3seq": {
        "short_label": "M3: 3-Seq JEPA (B0)",
        "plot_label": "M3: 3-Seq JEPA (B0)\n(4 ep, 252 upd)",
        "family": "JEPA",
        "epochs": 4.0,
        "updates": 252,
        "train_min_excl_save": 73.39,
        "train_min_incl_save": 79.74,
        "time_ratio_vs_m1": 73.39 / 25.55,
        "peak_alloc_gib": 18.54,
        "peak_reserved_gib": 19.84,
        "lr_schedule": "Linear by optimizer step (252 updates)",
        "color": "#D55E00",
        "marker": "D",
    },
    "M4_jepa_packed": {
        "short_label": "M4: 2-Seq Packed JEPA (B1)",
        "plot_label": "M4: 2-Seq Packed JEPA (B1)\n(4 ep, 252 upd)",
        "family": "JEPA",
        "epochs": 4.0,
        "updates": 252,
        "train_min_excl_save": 55.18,
        "train_min_incl_save": 61.53,
        "time_ratio_vs_m1": 55.18 / 25.55,
        "peak_alloc_gib": 15.44,
        "peak_reserved_gib": 17.90,
        "lr_schedule": "Linear by optimizer step (252 updates)",
        "color": "#009E73",
        "marker": "^",
    },
}

PAPER_REFERENCE = {
    "source": "ICLR 2026 Conference Version, Table 14 (Llama-3.2-1B-Instruct, NL-RX-SYNTH, 5 seeds)",
    "ntp_mean_pct": 57.29,
    "ntp_std_pct": 5.32,
    "jepa_mean_pct": 71.46,
    "jepa_std_pct": 1.34,
}

METHOD_ORDER = ["M1_ntp", "M2_ntp_longer", "M3_jepa_3seq", "M4_jepa_packed"]

PAIRWISE_COMPARISONS = [
    (
        "M3_jepa_3seq",
        "M4_jepa_packed",
        "3-Seq JEPA (B0) vs. 2-Seq Packed JEPA (B1) [Packing Gap]",
    ),
    ("M3_jepa_3seq", "M1_ntp", "3-Seq JEPA (B0) vs. 4-Epoch NTP"),
    (
        "M3_jepa_3seq",
        "M2_ntp_longer",
        "3-Seq JEPA (B0) vs. Time-Matched NTP (73.4 min)",
    ),
    ("M4_jepa_packed", "M1_ntp", "2-Seq Packed JEPA (B1) vs. 4-Epoch NTP"),
    ("M4_jepa_packed", "M2_ntp_longer", "2-Seq Packed JEPA (B1) vs. Time-Matched NTP"),
    (
        "M1_ntp",
        "M2_ntp_longer",
        "4-Epoch NTP vs. Time-Matched NTP [Prolonged NTP Drift]",
    ),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion (returned in %)."""
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
    return 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def exact_binomial_two_sided_p(b: int, c: int) -> tuple[float, float]:
    """Exact two-sided McNemar binomial p-value and Lancaster mid-p value.

    Uses exact arbitrary-precision integer arithmetic via ``math.comb``.
    """
    n_disc = b + c
    if n_disc == 0:
        return 1.0, 1.0
    k = min(b, c)
    # Sum_{i=0}^{k} comb(n_disc, i) / 2^n_disc using math.ldexp for exact scaling
    tail_num = sum(math.comb(n_disc, i) for i in range(k + 1))
    edge_num = math.comb(n_disc, k)
    one_tail = math.ldexp(tail_num, -n_disc)
    exact_p = min(1.0, 2.0 * one_tail)
    mid_p = min(1.0, 2.0 * one_tail - math.ldexp(edge_num, -n_disc))
    return exact_p, mid_p


def chi2_df1_sf(x: float) -> float:
    """Exact survival function P(Chi^2_1 >= x) = erfc(sqrt(x / 2))."""
    if x <= 0.0:
        return 1.0
    return math.erfc(math.sqrt(x / 2.0))


def paired_diff_ci_95(n11: int, b: int, c: int, n00: int) -> tuple[float, float, float]:
    """Bonett-Price / Wald paired difference SE and 95% CI (in percentage points).

    Returns ``(se_paired_pp, ci_low_pp, ci_high_pp)``.
    """
    n = n11 + b + c + n00
    diff = (b - c) / n
    var_diff = max(0.0, (b + c - ((b - c) ** 2) / n)) / (n * n)
    se = math.sqrt(var_diff)
    # Bonett-Price (2012) Laplace-adjusted Wald CI for paired binary proportions
    np1 = n + 2.0
    b_adj = b + 0.5
    c_adj = c + 0.5
    diff_adj = (b_adj - c_adj) / np1
    var_adj = max(0.0, (b_adj + c_adj - ((b_adj - c_adj) ** 2) / np1)) / (np1 * np1)
    z = 1.959963984540054
    half = z * math.sqrt(var_adj)
    return 100.0 * se, 100.0 * (diff_adj - half), 100.0 * (diff_adj + half)


def compute_mcnemar(
    vec_a: list[bool], vec_b: list[bool], name_a: str, name_b: str, description: str
) -> dict:
    """Compute paired 2x2 contingency table and exact/asymptotic McNemar statistics."""
    assert len(vec_a) == len(vec_b)
    n = len(vec_a)
    n11 = sum(1 for a, b in zip(vec_a, vec_b) if a and b)
    n10 = sum(1 for a, b in zip(vec_a, vec_b) if a and not b)  # b: A right, B wrong
    n01 = sum(1 for a, b in zip(vec_a, vec_b) if not a and b)  # c: A wrong, B right
    n00 = sum(1 for a, b in zip(vec_a, vec_b) if not a and not b)

    correct_a = n11 + n10
    correct_b = n11 + n01
    acc_a = 100.0 * correct_a / n
    acc_b = 100.0 * correct_b / n
    diff_cnt = correct_a - correct_b  # == n10 - n01
    diff_pp = 100.0 * diff_cnt / n

    n_disc = n10 + n01
    exact_p, mid_p = exact_binomial_two_sided_p(n10, n01)
    if n_disc > 0:
        chi2 = ((n10 - n01) ** 2) / n_disc
        chi2_cc = (max(0, abs(n10 - n01) - 1) ** 2) / n_disc
        p_chi2 = chi2_df1_sf(chi2)
        p_chi2_cc = chi2_df1_sf(chi2_cc)
    else:
        chi2 = 0.0
        chi2_cc = 0.0
        p_chi2 = 1.0
        p_chi2_cc = 1.0

    se_paired_pp, ci_lo_pp, ci_hi_pp = paired_diff_ci_95(n11, n10, n01, n00)
    pa = correct_a / n
    pb = correct_b / n
    se_unpaired_a_pp = 100.0 * math.sqrt(pa * (1.0 - pa) / n)
    se_unpaired_b_pp = 100.0 * math.sqrt(pb * (1.0 - pb) / n)

    return {
        "method_a": name_a,
        "method_b": name_b,
        "description": description,
        "n": n,
        "correct_a": correct_a,
        "correct_b": correct_b,
        "acc_a_pct": round(acc_a, 4),
        "acc_b_pct": round(acc_b, 4),
        "net_diff_count": diff_cnt,
        "net_diff_pp": round(diff_pp, 4),
        "contingency_2x2": {
            "both_correct_n11": n11,
            "a_only_correct_b": n10,
            "b_only_correct_c": n01,
            "both_wrong_n00": n00,
            "discordant_total_b_plus_c": n_disc,
            "agreement_pct": round(100.0 * (n11 + n00) / n, 4),
        },
        "se_paired_diff_pp": round(se_paired_pp, 4),
        "se_single_binomial_a_pp": round(se_unpaired_a_pp, 4),
        "se_single_binomial_b_pp": round(se_unpaired_b_pp, 4),
        "ci95_diff_pp": [round(ci_lo_pp, 4), round(ci_hi_pp, 4)],
        "exact_mcnemar_p_two_sided": exact_p,
        "mid_p_two_sided": mid_p,
        "chi2_uncorrected": round(chi2, 6),
        "p_chi2_uncorrected": p_chi2,
        "chi2_edwards_cc": round(chi2_cc, 6),
        "p_chi2_edwards_cc": p_chi2_cc,
        "odds_ratio_b_over_c": (round(n10 / n01, 4) if n01 > 0 else None),
    }


def holm_bonferroni(
    results: list[dict], key: str = "exact_mcnemar_p_two_sided"
) -> None:
    """Add Holm-Bonferroni family-wise adjusted p-values in place."""
    m = len(results)
    order = sorted(range(m), key=lambda idx: results[idx][key])
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, results[idx][key] * (m - rank))
        running_max = max(running_max, adj)
        results[idx]["p_holm_bonferroni_6pairs"] = running_max


def classify_prediction_artifact(pred: str) -> list[str]:
    """Classify surface/termination anomalies in generated regex strings."""
    tags: list[str] = []
    if ";" in pred:
        tags.append("semicolon_artifact")
    if pred.count(";") >= 3 or len(pred) >= 120:
        tags.append("runaway_repetition_near_max_tokens")
    if r"\]" in pred or r"\)" in pred:
        tags.append("escaped_closing_bracket")
    if "$" in pred or '"' in pred or r"\n" in pred:
        tags.append("foreign_anchor_or_quote_or_newline")
    return tags


def load_and_verify_predictions() -> tuple[list[str], dict[str, list[dict]], dict]:
    """Load and SHA-256 verify ``synth_test.jsonl`` and all four prediction sets."""
    pred_dir = REPO_ROOT / "part-a-predictions"
    manifest = json.loads((pred_dir / "manifest.json").read_text())
    test_path = REPO_ROOT / "upstream" / "datasets" / "synth_test.jsonl"

    test_sha = sha256_file(test_path)
    assert test_sha == manifest["test_sha256"], (
        f"synth_test.jsonl SHA-256 mismatch: {test_sha} != {manifest['test_sha256']}"
    )
    targets = [
        json.loads(line)["messages"][2]["content"]
        for line in test_path.read_text().splitlines()
        if line.strip()
    ]
    assert len(targets) == manifest["examples_per_method"] == 2000

    records_by_method: dict[str, list[dict]] = {}
    verification_summary: dict[str, dict] = {}

    for case in manifest["cases"]:
        m = case["method"]
        p_jsonl = pred_dir / m / "predictions.jsonl"
        p_json = pred_dir / m / "predictions.json"
        s_jsonl = sha256_file(p_jsonl)
        s_json = sha256_file(p_json)
        assert s_jsonl == case["original_predictions_sha256"], f"{m} JSONL SHA mismatch"
        assert s_json == case["json_array_sha256"], f"{m} JSON SHA mismatch"

        recs = [
            json.loads(line)
            for line in p_jsonl.read_text().splitlines()
            if line.strip()
        ]
        assert len(recs) == 2000
        for idx, rec in enumerate(recs):
            assert rec["index"] == idx, f"{m}: misaligned index at {idx}"
            assert rec["target"] == targets[idx], f"{m}: target mismatch at {idx}"
            assert rec["correct"] == (rec["prediction"] == targets[idx]), (
                f"{m}: exact-match boolean mismatch at {idx}"
            )
        em_correct = sum(1 for r in recs if r["correct"])
        assert em_correct == case["correct"], (
            f"{m}: count {em_correct} != {case['correct']}"
        )
        records_by_method[m] = recs
        verification_summary[m] = {
            "sha256_jsonl_verified": True,
            "sha256_json_verified": True,
            "records": len(recs),
            "exact_match_correct": em_correct,
            "exact_match_pct": round(100.0 * em_correct / len(recs), 4),
            "total_eval_gen_seconds": round(sum(r["seconds"] for r in recs), 2),
            "mean_eval_gen_ms": round(
                1000.0 * sum(r["seconds"] for r in recs) / len(recs), 2
            ),
        }

    return (
        targets,
        records_by_method,
        {
            "test_file": "upstream/datasets/synth_test.jsonl",
            "test_sha256": test_sha,
            "test_sha256_verified": True,
            "methods": verification_summary,
        },
    )


def run_dfa_evaluation(
    targets: list[str], records_by_method: dict[str, list[dict]]
) -> tuple[dict[str, list[bool]], dict[str, dict], list[dict]]:
    """Evaluate extended-regex DFA equivalence under ``brics_delim`` and ``brics_raw``."""
    target_dfas_delim = [compile_regex_dfa(t, "brics_delim") for t in targets]
    target_dfas_raw = [compile_regex_dfa(t, "brics_raw") for t in targets]

    # Target syntax feature statistics
    target_features = {
        "total_targets": len(targets),
        "with_complement_tilde": sum(1 for t in targets if "~" in t),
        "with_intersection_amp": sum(1 for t in targets if "&" in t),
        "with_either_tilde_or_amp": sum(1 for t in targets if ("~" in t or "&" in t)),
        "with_word_boundary_b": sum(1 for t in targets if r"\b" in t),
        "with_bounded_quantifier_braces": sum(1 for t in targets if "{" in t),
        "max_minimal_dfa_states": max(d.num_states for d in target_dfas_delim),
        "mean_minimal_dfa_states": round(
            sum(d.num_states for d in target_dfas_delim) / len(target_dfas_delim), 2
        ),
    }

    dfa_correct_vecs: dict[str, list[bool]] = {}
    dfa_summary_by_method: dict[str, dict] = {"target_corpus_features": target_features}
    per_item_rows: list[dict] = [
        {"index": i, "target": targets[i]} for i in range(len(targets))
    ]

    for m in METHOD_ORDER:
        recs = records_by_method[m]
        em_vec: list[bool] = []
        dfa_vec_delim: list[bool] = []
        dfa_vec_raw: list[bool] = []
        parseable_count = 0
        syntax_errors: list[dict] = []
        complexity_errors = 0
        semantic_non_em_examples: list[dict] = []
        artifact_counter: Counter[str] = Counter()
        any_artifact_count = 0
        em_on_ext = 0
        dfa_on_ext = 0
        ext_total = 0

        for i, rec in enumerate(recs):
            pred = rec["prediction"]
            tgt = targets[i]
            is_em = bool(rec["correct"])
            em_vec.append(is_em)
            is_ext = ("~" in tgt) or ("&" in tgt)
            if is_ext:
                ext_total += 1
                if is_em:
                    em_on_ext += 1

            tags = classify_prediction_artifact(pred)
            if tags:
                any_artifact_count += 1
                for t_tag in tags:
                    artifact_counter[t_tag] += 1

            if is_em:
                parseable_count += 1
                dfa_vec_delim.append(True)
                dfa_vec_raw.append(True)
                if is_ext:
                    dfa_on_ext += 1
                per_item_rows[i][f"{m}_em"] = 1
                per_item_rows[i][f"{m}_dfa"] = 1
                per_item_rows[i][f"{m}_parseable"] = 1
                continue

            per_item_rows[i][f"{m}_em"] = 0
            try:
                p_dfa_delim = compile_regex_dfa(pred, "brics_delim")
                p_dfa_raw = compile_regex_dfa(pred, "brics_raw")
                parseable_count += 1
                per_item_rows[i][f"{m}_parseable"] = 1

                eq_delim, witness = equivalent_with_witness(
                    p_dfa_delim, target_dfas_delim[i]
                )
                eq_raw, _ = equivalent_with_witness(p_dfa_raw, target_dfas_raw[i])
                if not eq_delim:
                    assert witness is not None
                    assert p_dfa_delim.accepts(witness) != target_dfas_delim[i].accepts(
                        witness
                    )
                dfa_vec_delim.append(eq_delim)
                dfa_vec_raw.append(eq_raw)
                per_item_rows[i][f"{m}_dfa"] = int(eq_delim)

                if eq_delim:
                    if is_ext:
                        dfa_on_ext += 1
                    if len(semantic_non_em_examples) < 12:
                        semantic_non_em_examples.append(
                            {"index": i, "prediction": pred, "target": tgt}
                        )
            except RegexSyntaxError as exc:
                dfa_vec_delim.append(False)
                dfa_vec_raw.append(False)
                per_item_rows[i][f"{m}_parseable"] = 0
                per_item_rows[i][f"{m}_dfa"] = 0
                syntax_errors.append(
                    {"index": i, "prediction": pred, "error": str(exc)}
                )
            except RegexComplexityError:
                complexity_errors += 1
                dfa_vec_delim.append(False)
                dfa_vec_raw.append(False)
                per_item_rows[i][f"{m}_parseable"] = 0
                per_item_rows[i][f"{m}_dfa"] = 0

        em_cnt = sum(em_vec)
        dfa_cnt = sum(dfa_vec_delim)
        dfa_raw_cnt = sum(dfa_vec_raw)
        mode_disagreements = sum(
            1 for a, b in zip(dfa_vec_delim, dfa_vec_raw) if a != b
        )
        em_ci = wilson_ci_95(em_cnt, len(recs))
        dfa_ci = wilson_ci_95(dfa_cnt, len(recs))

        dfa_correct_vecs[m] = dfa_vec_delim
        dfa_summary_by_method[m] = {
            "n": len(recs),
            "exact_match_count": em_cnt,
            "exact_match_pct": round(100.0 * em_cnt / len(recs), 2),
            "exact_match_wilson95_pct": [round(em_ci[0], 2), round(em_ci[1], 2)],
            "dfa_equiv_count": dfa_cnt,
            "dfa_equiv_pct": round(100.0 * dfa_cnt / len(recs), 2),
            "dfa_equiv_wilson95_pct": [round(dfa_ci[0], 2), round(dfa_ci[1], 2)],
            "dfa_equiv_among_parseable_pct": round(
                100.0 * dfa_cnt / parseable_count, 2
            ),
            "non_em_but_dfa_equiv_count": dfa_cnt - em_cnt,
            "dfa_minus_em_gain_pp": round(100.0 * (dfa_cnt - em_cnt) / len(recs), 2),
            "parseable_count": parseable_count,
            "parseable_coverage_pct": round(100.0 * parseable_count / len(recs), 2),
            "unparseable_syntax_error_count": len(syntax_errors),
            "complexity_timeout_count": complexity_errors,
            "brics_raw_dfa_equiv_count": dfa_raw_cnt,
            "delim_vs_raw_disagreements": mode_disagreements,
            "extended_ops_subset_n": ext_total,
            "extended_ops_em_pct": round(100.0 * em_on_ext / ext_total, 2),
            "extended_ops_dfa_pct": round(100.0 * dfa_on_ext / ext_total, 2),
            "surface_termination_artifact_examples": any_artifact_count,
            "surface_termination_artifact_pct": round(
                100.0 * any_artifact_count / len(recs), 2
            ),
            "artifact_breakdown": dict(artifact_counter),
            "sample_syntax_errors": syntax_errors[:6],
            "sample_non_em_semantic_matches": semantic_non_em_examples[:8],
        }

    return dfa_correct_vecs, dfa_summary_by_method, per_item_rows


def analyze_m3_m4_discordance(
    targets: list[str],
    records_by_method: dict[str, list[dict]],
    dfa_vecs: dict[str, list[bool]],
) -> dict:
    """Decompose the Exact Match discordance between M3_jepa_3seq and M4_jepa_packed."""
    m3_recs = records_by_method["M3_jepa_3seq"]
    m4_recs = records_by_method["M4_jepa_packed"]
    d3 = dfa_vecs["M3_jepa_3seq"]
    d4 = dfa_vecs["M4_jepa_packed"]

    identical_pred_string = sum(
        1 for r3, r4 in zip(m3_recs, m4_recs) if r3["prediction"] == r4["prediction"]
    )
    m3_em_only_idx = [
        i for i in range(2000) if m3_recs[i]["correct"] and not m4_recs[i]["correct"]
    ]
    m4_em_only_idx = [
        i for i in range(2000) if not m3_recs[i]["correct"] and m4_recs[i]["correct"]
    ]

    # Among cases where M3 has Exact Match and M4 does not, how often is M4 STILL DFA-equivalent?
    m3_em_only_but_m4_dfa_eq = sum(1 for i in m3_em_only_idx if d4[i])
    m4_em_only_but_m3_dfa_eq = sum(1 for i in m4_em_only_idx if d3[i])

    # Also check how often M3 and M4 predictions are DFA-equivalent TO EACH OTHER even when both wrong!
    both_wrong_dfa_idx = [i for i in range(2000) if not d3[i] and not d4[i]]
    mutual_dfa_eq_on_both_wrong = 0
    for i in both_wrong_dfa_idx:
        p3 = m3_recs[i]["prediction"]
        p4 = m4_recs[i]["prediction"]
        if p3 == p4:
            mutual_dfa_eq_on_both_wrong += 1
            continue
        try:
            a3 = compile_regex_dfa(p3, "brics_delim")
            a4 = compile_regex_dfa(p4, "brics_delim")
            eq, _ = equivalent_with_witness(a3, a4)
            if eq:
                mutual_dfa_eq_on_both_wrong += 1
        except RegexSyntaxError:
            pass

    return {
        "identical_output_strings_count": identical_pred_string,
        "identical_output_strings_pct": round(100.0 * identical_pred_string / 2000, 2),
        "m3_em_only_count": len(m3_em_only_idx),
        "m3_em_only_where_m4_is_still_dfa_equivalent": m3_em_only_but_m4_dfa_eq,
        "m4_em_only_count": len(m4_em_only_idx),
        "m4_em_only_where_m3_is_still_dfa_equivalent": m4_em_only_but_m3_dfa_eq,
        "both_dfa_wrong_count": len(both_wrong_dfa_idx),
        "both_dfa_wrong_mutually_dfa_equivalent_predictions": mutual_dfa_eq_on_both_wrong,
    }


def make_figures(
    fig_dir: Path,
    dfa_summary: dict[str, dict],
    em_mcnemar: list[dict],
    dfa_mcnemar: list[dict],
) -> list[str]:
    """Generate publication-ready benchmark figures (PNG 300 DPI + PDF)."""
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

    mcnemar_m3_m4_em = next(
        r
        for r in em_mcnemar
        if r["method_a"] == "M3_jepa_3seq" and r["method_b"] == "M4_jepa_packed"
    )
    mcnemar_m3_m4_dfa = next(
        r
        for r in dfa_mcnemar
        if r["method_a"] == "M3_jepa_3seq" and r["method_b"] == "M4_jepa_packed"
    )

    saved_paths: list[str] = []

    # =========================================================================
    # Figure 1: Accuracy-Time Frontier & Peak GPU Memory (Primary Part A Plot)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 6.2), gridspec_kw={"width_ratios": [1.42, 1.0]}
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.85, bottom=0.22, wspace=0.23)

    # Paper 5-seed reference bands on Panel A (subtle horizontal reference lines)
    p_jepa = PAPER_REFERENCE["jepa_mean_pct"]
    s_jepa = PAPER_REFERENCE["jepa_std_pct"]
    p_ntp = PAPER_REFERENCE["ntp_mean_pct"]
    s_ntp = PAPER_REFERENCE["ntp_std_pct"]

    ax1.axhspan(p_jepa - s_jepa, p_jepa + s_jepa, color="#D55E00", alpha=0.07, zorder=1)
    ax1.axhline(
        p_jepa,
        color="#D55E00",
        linestyle=":",
        linewidth=1.2,
        alpha=0.75,
        zorder=2,
        label=f"Paper JEPA 5-seed ref: {p_jepa:.2f} ± {s_jepa:.2f}%",
    )
    ax1.axhspan(p_ntp - s_ntp, p_ntp + s_ntp, color="#0072B2", alpha=0.06, zorder=1)
    ax1.axhline(
        p_ntp,
        color="#0072B2",
        linestyle=":",
        linewidth=1.2,
        alpha=0.75,
        zorder=2,
        label=f"Paper NTP 5-seed ref: {p_ntp:.2f} ± {s_ntp:.2f}%",
    )

    # Trajectory arrows:
    # 1) M1 -> M2 (extended wall-clock NTP budget)
    ax1.annotate(
        "",
        xy=(71.8, 49.82),
        xytext=(27.2, 52.32),
        arrowprops=dict(
            arrowstyle="->",
            color="#0072B2",
            lw=1.5,
            ls="--",
            alpha=0.7,
            shrinkA=4,
            shrinkB=4,
        ),
        zorder=3,
    )
    ax1.text(
        48.5,
        53.0,
        "Extend NTP to 73.40 min (2.87×)*\n−2.75 pp EM (McNemar p = 0.0074)",
        fontsize=8.3,
        color="#0b4f78",
        ha="center",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.26", facecolor="#f4f9fd", edgecolor="#b8d8ee", lw=0.75
        ),
    )

    # 2) M3 -> M4 (official 2-sequence packing)
    ax1.annotate(
        "",
        xy=(56.7, 69.52),
        xytext=(71.8, 70.18),
        arrowprops=dict(
            arrowstyle="->",
            color="#009E73",
            lw=1.9,
            ls="-",
            alpha=0.88,
            shrinkA=4,
            shrinkB=4,
        ),
        zorder=3,
    )
    ax1.text(
        64.5,
        74.0,
        f"Official 2-Seq Packing (B0 → B1): −24.8% time, −16.7% alloc GiB\n"
        f"EM: −0.90 pp (McNemar p = {mcnemar_m3_m4_em['exact_mcnemar_p_two_sided']:.4f}) | "
        f"DFA-EQ: 0.00 pp (p = {mcnemar_m3_m4_dfa['exact_mcnemar_p_two_sided']:.2f})",
        fontsize=8.1,
        color="#065f46",
        ha="center",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.28", facecolor="#f0fdf7", edgecolor="#86efac", lw=0.8
        ),
    )

    label_positions = {
        "M1_ntp": (25.55, 48.8, "left", "top"),
        "M2_ntp_longer": (73.40, 46.4, "center", "top"),
        "M3_jepa_3seq": (73.39, 66.8, "center", "top"),
        "M4_jepa_packed": (53.2, 68.8, "right", "top"),
    }

    for m in METHOD_ORDER:
        meta = FROZEN_METADATA[m]
        st = dfa_summary[m]
        t_min = meta["train_min_excl_save"]
        em_pct = st["exact_match_pct"]
        ci_lo, ci_hi = st["exact_match_wilson95_pct"]

        ax1.errorbar(
            [t_min],
            [em_pct],
            yerr=[[em_pct - ci_lo], [ci_hi - em_pct]],
            fmt=meta["marker"],
            color=meta["color"],
            markersize=9.5,
            markeredgecolor="white",
            markeredgewidth=1.1,
            elinewidth=1.4,
            capsize=4,
            zorder=5,
        )

        lx, ly, ha, va = label_positions[m]
        ax1.text(
            lx,
            ly,
            f"{meta['short_label']}\n{em_pct:.2f}% ({t_min:.2f}m, {meta['peak_alloc_gib']:.2f} GiB)",
            fontsize=8.6,
            fontweight="bold" if m in ("M3_jepa_3seq", "M4_jepa_packed") else "normal",
            color="#1f2937",
            ha=ha,
            va=va,
            zorder=6,
        )

    ax1.set_xlim(18, 86)
    ax1.set_ylim(41.5, 81.8)
    ax1.set_xlabel(
        "Training Wall-Clock Time Excl. Checkpoint Writes (minutes)", fontsize=10.5
    )
    ax1.set_ylabel("Official Exact Match Accuracy (%)", fontsize=10.5)
    ax1.set_title(
        "(a) Accuracy vs. Training Wall-Clock Time",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(True)
    ax1.legend(
        loc="upper left", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.94
    )

    # Panel B: Peak GPU Memory & Per-Update Cost Breakdown
    x_pos = np.arange(len(METHOD_ORDER))
    bar_w = 0.36
    alloc_vals = [FROZEN_METADATA[m]["peak_alloc_gib"] for m in METHOD_ORDER]
    res_vals = [
        FROZEN_METADATA[m]["peak_reserved_gib"]
        if FROZEN_METADATA[m]["peak_reserved_gib"] is not None
        else 0.0
        for m in METHOD_ORDER
    ]
    colors = [FROZEN_METADATA[m]["color"] for m in METHOD_ORDER]

    bars_alloc = ax2.bar(
        x_pos - bar_w / 2,
        alloc_vals,
        width=bar_w,
        color=colors,
        edgecolor="#1f2937",
        linewidth=0.8,
        label="Peak Allocated (GiB)",
        zorder=4,
    )
    bars_res = ax2.bar(
        x_pos + bar_w / 2,
        res_vals,
        width=bar_w,
        color=colors,
        alpha=0.36,
        edgecolor="#1f2937",
        linewidth=0.8,
        hatch="//",
        label="Peak Reserved (GiB)",
        zorder=4,
    )

    for idx, (m, ba, br) in enumerate(zip(METHOD_ORDER, bars_alloc, bars_res)):
        va_val = alloc_vals[idx]
        vr_val = FROZEN_METADATA[m]["peak_reserved_gib"]
        ax2.text(
            ba.get_x() + ba.get_width() / 2,
            va_val + 0.35,
            f"{va_val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
        )
        if vr_val is not None:
            ax2.text(
                br.get_x() + br.get_width() / 2,
                vr_val + 0.35,
                f"{vr_val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color="#374151",
            )
        else:
            ax2.text(
                br.get_x() + br.get_width() / 2,
                0.5,
                "N/R",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#6b7280",
            )

    short_xticks = [
        "M1: NTP\n(1.00× time)",
        "M2: Long NTP*\n(2.87× time)",
        "M3: 3-Seq JEPA\n(2.87× time)",
        "M4: Packed JEPA\n(2.16× time)",
    ]
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_xticks, fontsize=8.6)
    ax2.set_ylim(0, 23.0)
    ax2.set_ylabel("Peak GPU Memory on A100-40GB (GiB)", fontsize=10.5)
    ax2.set_title(
        "(b) Peak GPU Memory Footprint", fontsize=11.5, fontweight="bold", pad=10
    )
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    fig.suptitle(
        "LLM-JEPA Part A Baseline Summary — NL-RX-SYNTH (Llama-3.2-1B-Instruct, Seed 82, Single NVIDIA A100-40GB)",
        fontsize=12.5,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.06,
        0.032,
        "Timing convention: training loop wall-clock time minus measured checkpoint writes (excludes model loading and 2,000-item evaluation); BF16 full-parameter fine-tuning, micro-batch 4 × grad accum 32 = 128.\n"
        "*LR schedule note: M2_ntp_longer decayed LR linearly by elapsed wall-clock time (724 updates / 11.496 epochs), whereas 4-epoch runs (M1, M3, M4) decayed LR linearly by step count (252 updates).\n"
        "Error bars show 95% Wilson score intervals (N = 2,000). N/R = peak reserved GiB not separately archived for M2.",
        fontsize=7.9,
        color="#4b5563",
    )

    for ext in ("png", "pdf"):
        out_p = fig_dir / f"part_a_accuracy_time_memory.{ext}"
        fig.savefig(out_p, dpi=300)
        saved_paths.append(str(out_p))
    plt.close(fig)

    # =========================================================================
    # Figure 2: Official Exact Match vs. Extended-Regex DFA Equivalence & McNemar
    # =========================================================================
    fig2, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(14.6, 5.9), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    fig2.subplots_adjust(left=0.055, right=0.985, top=0.85, bottom=0.20, wspace=0.43)

    x = np.arange(len(METHOD_ORDER))
    w = 0.35
    em_vals = [dfa_summary[m]["exact_match_pct"] for m in METHOD_ORDER]
    dfa_vals = [dfa_summary[m]["dfa_equiv_pct"] for m in METHOD_ORDER]
    em_err_lo = [
        dfa_summary[m]["exact_match_pct"]
        - dfa_summary[m]["exact_match_wilson95_pct"][0]
        for m in METHOD_ORDER
    ]
    em_err_hi = [
        dfa_summary[m]["exact_match_wilson95_pct"][1]
        - dfa_summary[m]["exact_match_pct"]
        for m in METHOD_ORDER
    ]
    dfa_err_lo = [
        dfa_summary[m]["dfa_equiv_pct"] - dfa_summary[m]["dfa_equiv_wilson95_pct"][0]
        for m in METHOD_ORDER
    ]
    dfa_err_hi = [
        dfa_summary[m]["dfa_equiv_wilson95_pct"][1] - dfa_summary[m]["dfa_equiv_pct"]
        for m in METHOD_ORDER
    ]

    b1 = ax_l.bar(
        x - w / 2,
        em_vals,
        width=w,
        yerr=[em_err_lo, em_err_hi],
        capsize=3.5,
        color="#2563eb",
        edgecolor="#1e3a8a",
        linewidth=0.8,
        label="Official Exact Match (Primary)",
        zorder=4,
    )
    b2 = ax_l.bar(
        x + w / 2,
        dfa_vals,
        width=w,
        yerr=[dfa_err_lo, dfa_err_hi],
        capsize=3.5,
        color="#10b981",
        edgecolor="#065f46",
        linewidth=0.8,
        label="Extended-Regex DFA Equivalence",
        zorder=4,
    )

    for i, (bar_em, bar_dfa) in enumerate(zip(b1, b2)):
        ax_l.text(
            bar_em.get_x() + bar_em.get_width() / 2,
            em_vals[i] + em_err_hi[i] + 0.9,
            f"{em_vals[i]:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#1e3a8a",
        )
        ax_l.text(
            bar_dfa.get_x() + bar_dfa.get_width() / 2,
            dfa_vals[i] + dfa_err_hi[i] + 0.9,
            f"{dfa_vals[i]:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#065f46",
        )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels(
        [
            f"M1: Standard NTP\n(parse {dfa_summary['M1_ntp']['parseable_coverage_pct']:.2f}%)",
            f"M2: Long NTP*\n(parse {dfa_summary['M2_ntp_longer']['parseable_coverage_pct']:.2f}%)",
            f"M3: 3-Seq JEPA\n(parse {dfa_summary['M3_jepa_3seq']['parseable_coverage_pct']:.2f}%)",
            f"M4: Packed JEPA\n(parse {dfa_summary['M4_jepa_packed']['parseable_coverage_pct']:.2f}%)",
        ],
        fontsize=8.5,
    )
    ax_l.set_ylim(38, 101)
    ax_l.set_ylabel("Test Accuracy on 2,000 Examples (%)", fontsize=10.5)
    ax_l.set_title(
        "(a) Syntactic Exact Match vs. Semantic DFA Equivalence",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax_l.grid(True, axis="y")
    ax_l.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    # Right panel: Forest plot of paired differences (95% CI + exact McNemar p)
    pair_Order = [
        ("M3_jepa_3seq", "M4_jepa_packed", "M3 (3-Seq) − M4 (Packed)"),
        ("M4_jepa_packed", "M1_ntp", "M4 (Packed) − M1 (NTP)"),
        ("M4_jepa_packed", "M2_ntp_longer", "M4 (Packed) − M2 (Long NTP)"),
        ("M3_jepa_3seq", "M1_ntp", "M3 (3-Seq) − M1 (NTP)"),
        ("M3_jepa_3seq", "M2_ntp_longer", "M3 (3-Seq) − M2 (Long NTP)"),
        ("M1_ntp", "M2_ntp_longer", "M1 (NTP) − M2 (Long NTP)"),
    ]
    y_idx = np.arange(len(pair_Order))[::-1]
    ax_r.axvline(0.0, color="#374151", linestyle="--", linewidth=1.1, zorder=2)

    em_lookup = {(r["method_a"], r["method_b"]): r for r in em_mcnemar}
    dfa_lookup = {(r["method_a"], r["method_b"]): r for r in dfa_mcnemar}

    for yi, (ma, mb, plabel) in zip(y_idx, pair_Order):
        rem = em_lookup[(ma, mb)]
        rdfa = dfa_lookup[(ma, mb)]

        d_em = rem["net_diff_pp"]
        lo_em, hi_em = rem["ci95_diff_pp"]
        p_em = rem["exact_mcnemar_p_two_sided"]

        d_df = rdfa["net_diff_pp"]
        lo_df, hi_df = rdfa["ci95_diff_pp"]
        p_df = rdfa["exact_mcnemar_p_two_sided"]

        ax_r.errorbar(
            [d_em],
            [yi + 0.14],
            xerr=[[d_em - lo_em], [hi_em - d_em]],
            fmt="o",
            color="#2563eb",
            markersize=6.5,
            elinewidth=1.5,
            capsize=3,
            label="Exact Match Δ (pp)" if yi == y_idx[0] else None,
            zorder=5,
        )
        ax_r.errorbar(
            [d_df],
            [yi - 0.14],
            xerr=[[d_df - lo_df], [hi_df - d_df]],
            fmt="s",
            color="#10b981",
            markersize=6.5,
            elinewidth=1.5,
            capsize=3,
            label="DFA Equivalence Δ (pp)" if yi == y_idx[0] else None,
            zorder=5,
        )

        p_em_str = f"p={p_em:.4f}" if p_em >= 0.001 else f"p={p_em:.1e}"
        p_df_str = f"p={p_df:.2f}" if p_df >= 0.01 else f"p={p_df:.1e}"
        ax_r.text(
            max(hi_em, hi_df) + 0.65,
            yi,
            f"EM {d_em:+.2f} ({p_em_str})\nDFA {d_df:+.2f} ({p_df_str})",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#1f2937",
        )

    ax_r.set_yticks(y_idx)
    ax_r.set_yticklabels([p[2] for p in pair_Order], fontsize=8.6)
    ax_r.set_xlim(-4.5, 35.5)
    ax_r.set_xlabel(
        "Paired Accuracy Difference (percentage points, 95% CI)", fontsize=10.2
    )
    ax_r.set_title(
        "(b) Paired McNemar Differences & 95% CIs",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax_r.grid(True, axis="x")
    ax_r.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white")

    fig2.suptitle(
        "Part A Stage 1 Statistical & Semantic Re-Evaluation — Paired McNemar Tests and Extended-Regex DFA Equivalence",
        fontsize=12.2,
        fontweight="bold",
        y=0.955,
    )
    fig2.text(
        0.055,
        0.034,
        f"Key finding: M3_jepa_3seq vs. M4_jepa_packed shows +0.90 pp on Exact Match (paired SE = 0.34 pp, exact McNemar p = {mcnemar_m3_m4_em['exact_mcnemar_p_two_sided']:.4f}; small BF16 syntactic drift)\n"
        f"but 0.00 pp on Extended-Regex DFA Equivalence (both 1786/2000 = 89.30%, discordant 13 vs. 13, exact p = {mcnemar_m3_m4_dfa['exact_mcnemar_p_two_sided']:.2f}). "
        "Unparseable outputs (4 JEPA, 11 M1, 40 M2) scored incorrect.",
        fontsize=7.9,
        color="#4b5563",
    )

    for ext in ("png", "pdf"):
        out_p = fig_dir / f"part_a_em_vs_dfa_and_mcnemar.{ext}"
        fig2.savefig(out_p, dpi=300)
        saved_paths.append(str(out_p))
    plt.close(fig2)

    return saved_paths


def main() -> None:
    out_dir = REPO_ROOT / "results" / "part_a"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Verifying SHA-256 checksums and loading Part A predictions...")
    targets, records_by_method, integrity = load_and_verify_predictions()

    print("[2/4] Running extended-regex minimal-DFA semantic equivalence evaluation...")
    dfa_vecs, dfa_summary, per_item_rows = run_dfa_evaluation(
        targets, records_by_method
    )

    print(
        "[3/4] Computing exact paired McNemar tests (Exact Match & DFA Equivalence)..."
    )
    em_vecs = {
        m: [bool(r["correct"]) for r in records_by_method[m]] for m in METHOD_ORDER
    }
    em_mcnemar = [
        compute_mcnemar(em_vecs[ma], em_vecs[mb], ma, mb, desc)
        for ma, mb, desc in PAIRWISE_COMPARISONS
    ]
    dfa_mcnemar = [
        compute_mcnemar(dfa_vecs[ma], dfa_vecs[mb], ma, mb, desc)
        for ma, mb, desc in PAIRWISE_COMPARISONS
    ]
    holm_bonferroni(em_mcnemar)
    holm_bonferroni(dfa_mcnemar)

    m3_m4_discord = analyze_m3_m4_discordance(targets, records_by_method, dfa_vecs)

    # Joint 4-way overlap summary
    pattern_counts_em: Counter[str] = Counter()
    pattern_counts_dfa: Counter[str] = Counter()
    for i in range(len(targets)):
        key_em = "".join("1" if em_vecs[m][i] else "0" for m in METHOD_ORDER)
        key_dfa = "".join("1" if dfa_vecs[m][i] else "0" for m in METHOD_ORDER)
        pattern_counts_em[key_em] += 1
        pattern_counts_dfa[key_dfa] += 1

    print("[4/4] Generating benchmark figures and archiving JSON/CSV outputs...")
    figure_paths = make_figures(fig_dir, dfa_summary, em_mcnemar, dfa_mcnemar)

    full_report = {
        "stage": "Stage 1 - Part A Statistical & Semantic Post-Hoc Evaluation",
        "dataset": "NL-RX-SYNTH",
        "seed": 82,
        "hardware_baseline": "1x NVIDIA A100-SXM4-40GB (BF16, micro-batch 4 x grad_accum 32 = 128)",
        "paper_reference": PAPER_REFERENCE,
        "frozen_training_metadata": FROZEN_METADATA,
        "data_integrity": integrity,
        "dfa_evaluation": dfa_summary,
        "mcnemar_exact_match": em_mcnemar,
        "mcnemar_dfa_equivalence": dfa_mcnemar,
        "m3_vs_m4_discordance_breakdown": m3_m4_discord,
        "four_way_overlap_bitmasks_M1M2M3M4": {
            "exact_match": dict(sorted(pattern_counts_em.items())),
            "dfa_equivalence": dict(sorted(pattern_counts_dfa.items())),
        },
        "figures": [str(Path(p).relative_to(REPO_ROOT)) for p in figure_paths],
    }

    json_path = out_dir / "stage1_part_a_summary.json"
    json_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + "\n")

    # Write per-example aligned audit table CSV
    csv_path = out_dir / "stage1_per_example_eval.csv"
    fieldnames = ["index"]
    for m in METHOD_ORDER:
        fieldnames.extend([f"{m}_em", f"{m}_dfa", f"{m}_parseable"])
    fieldnames.append("target")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_item_rows)

    # Print crisp console summary
    print("\n================ STAGE 1 PART A SUMMARY ================")
    for m in METHOD_ORDER:
        st = dfa_summary[m]
        meta = FROZEN_METADATA[m]
        print(
            f"{m:16s} | Time {meta['train_min_excl_save']:6.2f}m ({meta['time_ratio_vs_m1']:.2f}x) | "
            f"Alloc {meta['peak_alloc_gib']:5.2f} GiB | "
            f"EM {st['exact_match_count']:4d}/2000 ({st['exact_match_pct']:5.2f}%) | "
            f"DFA {st['dfa_equiv_count']:4d}/2000 ({st['dfa_equiv_pct']:5.2f}%) | "
            f"Parseable {st['parseable_count']}/2000 ({st['parseable_coverage_pct']:.2f}%)"
        )
    print("\n--- Paired McNemar Tests (Exact Match) ---")
    for r in em_mcnemar:
        c = r["contingency_2x2"]
        print(
            f"{r['method_a']} vs {r['method_b']}: "
            f"Δ={r['net_diff_pp']:+.2f} pp ({r['net_diff_count']:+d}), "
            f"[n11={c['both_correct_n11']}, b={c['a_only_correct_b']}, c={c['b_only_correct_c']}, n00={c['both_wrong_n00']}], "
            f"SE_paired={r['se_paired_diff_pp']:.2f} pp, 95%CI={r['ci95_diff_pp']}, "
            f"exact_p={r['exact_mcnemar_p_two_sided']:.4g} (Holm p={r['p_holm_bonferroni_6pairs']:.4g})"
        )
    print("\n--- Paired McNemar Tests (DFA Equivalence) ---")
    for r in dfa_mcnemar:
        c = r["contingency_2x2"]
        print(
            f"{r['method_a']} vs {r['method_b']}: "
            f"Δ={r['net_diff_pp']:+.2f} pp ({r['net_diff_count']:+d}), "
            f"[n11={c['both_correct_n11']}, b={c['a_only_correct_b']}, c={c['b_only_correct_c']}, n00={c['both_wrong_n00']}], "
            f"SE_paired={r['se_paired_diff_pp']:.2f} pp, 95%CI={r['ci95_diff_pp']}, "
            f"exact_p={r['exact_mcnemar_p_two_sided']:.4g} (Holm p={r['p_holm_bonferroni_6pairs']:.4g})"
        )
    print(f"\nWrote JSON: {json_path.relative_to(REPO_ROOT)}")
    print(f"Wrote CSV:  {csv_path.relative_to(REPO_ROOT)}")
    for fp in figure_paths:
        print(f"Wrote Fig:  {Path(fp).relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
