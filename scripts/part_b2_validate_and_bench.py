"""Part B-2 (H1 Semantics-Preserving Tail Trimming): Correctness Gates & Alternating A100 Benchmark.

Strictly enforces the pre-registered acceptance protocol in ``next_steps.md`` §5.2–5.3:
  Gate 1 — Structural & Mask Exactness (real SYNTH short/long/mixed batches):
    - Text / Code mutual isolation (zero cross-visibility)
    - Intra-segment causality & predictor token access scope
    - Bit-identical ``input_ids[:, :S_trim]``, ``labels[:, :S_trim]``,
      ``attention_mask[:, :, :S_trim, :S_trim]``, ``position_ids``, RoPE (cos, sin),
      and ``index_user`` / ``index_assistant`` vs. official B1 (``S = 512``)
    - Exact verification that all trimmed positions ``[S_trim : 512]`` have
      ``labels == -100`` and ``attention_mask == -inf`` (zero active entries)

  Gate 2 — Fixed-Weight Numerical & Gradient Equivalence (FP32 AND BF16,
    GQA + Padding + Gradient Checkpointing ON, across short / long / mixed batches):
    Pre-registered fixed tolerances (never relaxed):
      - FP32: active hidden rel L2 <= 1e-4, loss abs <= 1e-5,
              grad rel L2 <= 1e-4, grad cosine >= 0.999999
      - BF16: active hidden rel L2 <= 0.02 (2%), loss abs <= 0.02,
              grad rel L2 <= 0.05 (5%), grad cosine >= 0.999
    Checked for BOTH ``jepa_packed_tail_trim`` vs. ``jepa_packed`` (B1)
    AND ``ntp_tail_trim`` vs. ``ntp`` (fair-comparison baseline).

  Gate 3 — Single-Session Unprofiled Alternating-Block Speed & Memory Benchmark
    (only executed if Gates 1 & 2 pass 100%):
    4 Latin-square alternating blocks x 2 full updates (32 micro-steps + clip + AdamW)
    comparing:
      1. ``ntp`` (S=512 baseline)
      2. ``ntp_tail_trim`` (H1 fair-comparison NTP)
      3. ``jepa_packed`` (B1 official 2-seq packed JEPA, S=512)
      4. ``jepa_packed_vec_mask_512`` (ablation: S=512 + vectorized mask only)
      5. ``jepa_packed_tail_trim`` (B2_H1 candidate: tail trimming + vectorized mask)

Local CPU smoke test:
    .venv/bin/python scripts/part_b2_validate_and_bench.py --smoke-cpu --out-dir /tmp/part_b2_smoke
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
    forward_ntp_h1_h2b,
)
from jepa_hpml.tail_trim import (  # noqa: E402
    build_ntp_tail_trimmed_inputs,
    build_packed_tail_trimmed_inputs,
    compute_unpad_lengths,
)
from jepa_hpml.upstream import DATASETS_DIR, import_upstream  # noqa: E402
from scripts.part_b1_profile import (  # noqa: E402
    A100_BF16_PEAK_TFLOPS,
    build_model_and_tokenizer,
    clone_batch_to_device,
    compute_analytical_flops_per_update,
    prepare_synth_dataset_and_stats,
    query_gpu_telemetry,
    sync_device,
    upstream_build_additive_mask_2d,
    upstream_last_token_index,
)

# Pre-registered fixed correctness thresholds (next_steps.md §5.2)
THRESHOLDS = {
    "fp32": {
        "hidden_rel_l2_max": 1e-4,
        "loss_abs_max": 1e-5,
        "grad_rel_l2_max": 1e-4,
        "grad_cosine_min": 0.999999,
    },
    "bf16": {
        "hidden_rel_l2_max": 0.02,
        "loss_abs_max": 0.02,
        "grad_rel_l2_max": 0.05,
        "grad_cosine_min": 0.999,
    },
}

PROMOTION_MIN_SPEEDUP_PCT = 10.0

BENCH_CONFIGS = [
    "ntp",
    "ntp_tail_trim",
    "ntp_h1_h2b",
    "jepa_packed",
    "jepa_packed_vec_mask_512",
    "jepa_packed_tail_trim",
    "jepa_packed_h2b_active_lm_head",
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
    p.add_argument("--num-blocks", type=int, default=4)
    p.add_argument("--updates-per-block", type=int, default=2)
    p.add_argument("--warmup-updates", type=int, default=1)
    p.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "part_b2"))
    p.add_argument("--fixed-date", default="03 Dec 2026")
    p.add_argument(
        "--bench-despite-gate-fail",
        action="store_true",
        help="Run Gate 3 speed/memory benchmark for Post-Gate study even when Gate 2 BF16 fails (keeps promoted_to_full_train=False).",
    )
    p.add_argument("--smoke-cpu", action="store_true")
    p.add_argument("--allow-non-a100", action="store_true")
    return p.parse_args()


def build_official_b1_inputs(
    batch_gpu: dict[str, torch.Tensor], last_token: int, mask_dtype: torch.dtype
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Exact reproduction of upstream ``RepresentationTrainer.build_with_additive_mask`` (+ dtype fix)."""
    b = {k: v.clone() for k, v in batch_gpu.items()}
    bsz, seq_len = b["input_ids"].shape
    device = b["input_ids"].device
    mask = torch.full(
        (bsz * 2, 1, seq_len, seq_len), -torch.inf, dtype=mask_dtype, device=device
    )
    last_tok = upstream_last_token_index(
        b["input_ids"], b["attention_mask"], last_token
    )
    last_tok_u = upstream_last_token_index(
        b["input_ids_user"], b["attention_mask_user"], last_token
    )
    last_tok_a = upstream_last_token_index(
        b["input_ids_assistant"], b["attention_mask_assistant"], last_token
    )
    for i in range(bsz):
        lm = int(last_tok[i].item()) + 1
        lu = int(last_tok_u[i].item()) + 1
        la = int(last_tok_a[i].item()) + 1
        b["input_ids_user"][i, lu : lu + la] = b["input_ids_assistant"][i, :la]
        b["labels_user"][i, lu : lu + la] = b["labels_assistant"][i, :la]
        mask[i, :, 0:lm, 0:lm] = upstream_build_additive_mask_2d(lm, mask_dtype)
        mask[i + bsz, :, 0:lu, 0:lu] = upstream_build_additive_mask_2d(lu, mask_dtype)
        mask[i + bsz, :, lu : lu + la, lu : lu + la] = upstream_build_additive_mask_2d(
            la, mask_dtype
        )
    idx_u = last_tok_u
    idx_a = last_tok_a + last_tok_u + 1
    llm_inputs = {
        "input_ids": torch.cat([b["input_ids"], b["input_ids_user"]], dim=0),
        "labels": torch.cat([b["labels"], b["labels_user"]], dim=0),
        "attention_mask": mask,
    }
    return llm_inputs, idx_u, idx_a


def select_probe_batches(
    micro_batches: list[dict[str, torch.Tensor]], last_token: int
) -> dict[str, dict[str, torch.Tensor]]:
    """Select real SYNTH micro-batches representing short, long, and mixed lengths."""
    scored = []
    for idx, mb in enumerate(micro_batches):
        lu = compute_unpad_lengths(mb["attention_mask_user"]) + last_token + 1
        la = compute_unpad_lengths(mb["attention_mask_assistant"]) + last_token + 1
        span = (lu + la).tolist()
        scored.append((max(span), max(span) - min(span), idx))

    scored_by_max = sorted(scored, key=lambda x: x[0])
    short_idx = scored_by_max[0][2]
    long_idx = scored_by_max[-1][2]
    mixed_idx = max(scored, key=lambda x: x[1])[2]
    return {
        "short": micro_batches[short_idx],
        "long": micro_batches[long_idx],
        "mixed": micro_batches[mixed_idx],
    }


def run_gate1_structural_checks(
    model: torch.nn.Module,
    probe_batches: dict[str, dict[str, torch.Tensor]],
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Verify exact mask isolation, causality, predictor visibility, RoPE, and slice bit-identity."""
    all_pass = True
    details: dict[str, Any] = {}

    for tag, cpu_mb in probe_batches.items():
        bgpu = clone_batch_to_device(cpu_mb, device, "jepa_packed")

        # 1. Verify vectorized unpad lengths match upstream loop 100%
        for key in (
            "attention_mask",
            "attention_mask_user",
            "attention_mask_assistant",
        ):
            id_key = key.replace("attention_mask", "input_ids")
            up_idx = upstream_last_token_index(bgpu[id_key], bgpu[key], args.last_token)
            vec_idx = compute_unpad_lengths(bgpu[key]) + args.last_token
            assert torch.equal(up_idx, vec_idx), f"unpad mismatch on {tag}/{key}"

        # 2. Compare official B1 (512) vs B1 + Tail Trimming (S_trim)
        b1_in, b1_iu, b1_ia = build_official_b1_inputs(bgpu, args.last_token, dtype)
        tr_in, tr_iu, tr_ia, s_trim = build_packed_tail_trimmed_inputs(
            bgpu,
            last_token=args.last_token,
            align_to=args.align_to,
            mask_dtype=dtype,
            trim_tail=True,
            vectorized_mask=True,
        )

        bsz = bgpu["input_ids"].shape[0]
        ids_exact = torch.equal(tr_in["input_ids"], b1_in["input_ids"][:, :s_trim])
        labels_exact = torch.equal(tr_in["labels"], b1_in["labels"][:, :s_trim])
        mask_exact = torch.equal(
            tr_in["attention_mask"], b1_in["attention_mask"][:, :, :s_trim, :s_trim]
        )
        idx_exact = torch.equal(tr_iu, b1_iu) and torch.equal(tr_ia, b1_ia)

        # Verify trimmed tail [s_trim : 512] in B1 has ONLY -100 labels and ONLY -inf mask entries
        tail_labels_all_ignored = bool(
            (b1_in["labels"][:, s_trim:] == -100).all().item()
        )
        tail_mask_rows_all_inf = bool(
            torch.isneginf(b1_in["attention_mask"][:, :, s_trim:, :]).all().item()
        )
        tail_mask_cols_all_inf = bool(
            torch.isneginf(b1_in["attention_mask"][:, :, :, s_trim:]).all().item()
        )

        # Verify Text/Code isolation, intra-segment causality, and predictor token visibility explicitly
        lu = (
            compute_unpad_lengths(bgpu["attention_mask_user"]) + args.last_token + 1
        ).tolist()
        la = (
            compute_unpad_lengths(bgpu["attention_mask_assistant"])
            + args.last_token
            + 1
        ).tolist()
        m_tr = tr_in["attention_mask"]
        isolation_ok = True
        causality_ok = True
        predictor_ok = True
        for i in range(bsz):
            aux_m = m_tr[bsz + i, 0]  # [s_trim, s_trim]
            u_len, a_len = lu[i], la[i]
            # Cross-view quadrants must be strictly -inf
            if not torch.isneginf(aux_m[:u_len, u_len : u_len + a_len]).all().item():
                isolation_ok = False
            if not torch.isneginf(aux_m[u_len : u_len + a_len, :u_len]).all().item():
                isolation_ok = False
            # Intra-segment lower triangle == 0, strict upper triangle == -inf
            for st, ln in ((0, u_len), (u_len, a_len)):
                blk = aux_m[st : st + ln, st : st + ln]
                lower = torch.tril(
                    torch.ones((ln, ln), dtype=torch.bool, device=device)
                )
                if not (
                    (blk[lower] == 0.0).all().item()
                    and torch.isneginf(blk[~lower]).all().item()
                ):
                    causality_ok = False
            # Predictor token (index_user) sees [0..u_len-1] and NEVER sees [u_len..s_trim-1]
            pred_row = aux_m[int(tr_iu[i].item())]
            if not (
                (pred_row[:u_len] == 0.0).all().item()
                and torch.isneginf(pred_row[u_len:]).all().item()
            ):
                predictor_ok = False

        # Verify RoPE (cos, sin) exact slice identity for position_ids 0..s_trim-1 vs 0..511
        pos_full = torch.arange(args.max_length, device=device).unsqueeze(0)
        pos_trim = torch.arange(s_trim, device=device).unsqueeze(0)
        dummy_x = torch.zeros(
            (1, args.max_length, model.config.hidden_size), dtype=dtype, device=device
        )
        cos_f, sin_f = model.model.rotary_emb(dummy_x, pos_full)
        cos_t, sin_t = model.model.rotary_emb(dummy_x[:, :s_trim], pos_trim)
        rope_exact = torch.equal(cos_t, cos_f[:, :s_trim]) and torch.equal(
            sin_t, sin_f[:, :s_trim]
        )

        # Also check NTP tail trim slice identity
        ntp_tr, ntp_s = build_ntp_tail_trimmed_inputs(bgpu, align_to=args.align_to)
        ntp_exact = (
            torch.equal(ntp_tr["input_ids"], bgpu["input_ids"][:, :ntp_s])
            and torch.equal(ntp_tr["labels"], bgpu["labels"][:, :ntp_s])
            and torch.equal(ntp_tr["attention_mask"], bgpu["attention_mask"][:, :ntp_s])
            and bool((bgpu["labels"][:, ntp_s:] == -100).all().item())
            and bool((bgpu["attention_mask"][:, ntp_s:] == 0).all().item())
        )

        ok = all(
            [
                ids_exact,
                labels_exact,
                mask_exact,
                idx_exact,
                tail_labels_all_ignored,
                tail_mask_rows_all_inf,
                tail_mask_cols_all_inf,
                isolation_ok,
                causality_ok,
                predictor_ok,
                rope_exact,
                ntp_exact,
            ]
        )
        all_pass = all_pass and ok
        details[tag] = {
            "pass": ok,
            "s_trim_jepa": s_trim,
            "s_trim_ntp": ntp_s,
            "ids_exact": ids_exact,
            "labels_exact": labels_exact,
            "mask_exact": mask_exact,
            "idx_exact": idx_exact,
            "tail_labels_all_ignored": tail_labels_all_ignored,
            "tail_mask_all_inf": tail_mask_rows_all_inf and tail_mask_cols_all_inf,
            "text_code_isolation": isolation_ok,
            "intra_segment_causality": causality_ok,
            "predictor_visibility": predictor_ok,
            "rope_slice_exact": rope_exact,
            "ntp_trim_exact": ntp_exact,
        }
    return {"pass": all_pass, "batches": details}


def _eval_packed_forward_backward(
    model: torch.nn.Module,
    llm_inputs: dict[str, torch.Tensor],
    idx_u: torch.Tensor,
    idx_a: torch.Tensor,
    args: argparse.Namespace,
    active_main_lens: list[int],
    active_aux_lens: list[int],
) -> dict[str, Any]:
    """Run forward + backward from clean zero_grad and return active hidden states, losses, and grads."""
    model.zero_grad(set_to_none=True)
    bsz = llm_inputs["input_ids"].shape[0] // 2
    out = model(**llm_inputs, output_hidden_states=True)
    lm_loss = out.loss
    last_h = out.hidden_states[-1]
    aux_h = last_h[bsz : bsz * 2]
    u_emb = aux_h[range(bsz), idx_u, :]
    a_emb = aux_h[range(bsz), idx_a, :]
    jepa_loss = 1.0 - torch.mean(F.cosine_similarity(u_emb, a_emb, dim=-1))
    total_loss = args.gamma * lm_loss + args.lbd * jepa_loss
    total_loss.backward()

    # Gather ONLY active non-padding hidden states across main and aux rows
    active_h_chunks = []
    for i in range(bsz):
        active_h_chunks.append(last_h[i, : active_main_lens[i]].detach().float().cpu())
        active_h_chunks.append(
            last_h[bsz + i, : active_aux_lens[i]].detach().float().cpu()
        )
    active_h = torch.cat(active_h_chunks, dim=0)
    emb_pair = torch.cat(
        [u_emb.detach().float().cpu(), a_emb.detach().float().cpu()], dim=0
    )

    grads = [
        p.grad.detach().float().cpu()
        if p.grad is not None
        else torch.zeros_like(p, device="cpu", dtype=torch.float32)
        for p in model.parameters()
    ]
    has_nan = any(
        torch.isnan(g).any().item() or torch.isinf(g).any().item() for g in grads
    )
    return {
        "lm_loss": float(lm_loss.detach().float().cpu()),
        "jepa_loss": float(jepa_loss.detach().float().cpu()),
        "total_loss": float(total_loss.detach().float().cpu()),
        "active_h": active_h,
        "emb_pair": emb_pair,
        "grads": grads,
        "has_nan_grad": has_nan,
    }


def _eval_ntp_forward_backward(
    model: torch.nn.Module,
    ntp_inputs: dict[str, torch.Tensor],
    active_main_lens: list[int],
) -> dict[str, Any]:
    model.zero_grad(set_to_none=True)
    out = model(**ntp_inputs, output_hidden_states=True)
    loss = out.loss
    loss.backward()
    last_h = out.hidden_states[-1]
    active_h = torch.cat(
        [
            last_h[i, :ln].detach().float().cpu()
            for i, ln in enumerate(active_main_lens)
        ],
        dim=0,
    )
    grads = [
        p.grad.detach().float().cpu()
        if p.grad is not None
        else torch.zeros_like(p, device="cpu", dtype=torch.float32)
        for p in model.parameters()
    ]
    has_nan = any(
        torch.isnan(g).any().item() or torch.isinf(g).any().item() for g in grads
    )
    return {
        "lm_loss": float(loss.detach().float().cpu()),
        "active_h": active_h,
        "grads": grads,
        "has_nan_grad": has_nan,
    }


def _compare_grad_lists(
    g_ref: list[torch.Tensor], g_cand: list[torch.Tensor]
) -> tuple[float, float, float]:
    """Compute global relative L2 error, cosine similarity, and max abs diff across all parameters."""
    sq_diff = 0.0
    sq_ref = 0.0
    sq_cand = 0.0
    dot = 0.0
    max_abs = 0.0
    for a, b in zip(g_ref, g_cand):
        d = a - b
        sq_diff += float(torch.sum(d * d).item())
        sq_ref += float(torch.sum(a * a).item())
        sq_cand += float(torch.sum(b * b).item())
        dot += float(torch.sum(a * b).item())
        cur_max = float(d.abs().max().item())
        if cur_max > max_abs:
            max_abs = cur_max
    rel_l2 = (sq_diff**0.5) / max(1e-12, sq_ref**0.5)
    cos = dot / max(1e-12, (sq_ref**0.5) * (sq_cand**0.5))
    return rel_l2, cos, max_abs


def run_gate2_numerical_checks(
    model: torch.nn.Module,
    init_state_cpu: dict[str, torch.Tensor],
    probe_batches: dict[str, dict[str, torch.Tensor]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    """Run fixed-weight FP32 and BF16 numerical & gradient comparisons against B1 and NTP."""
    dtypes_to_test = [("fp32", torch.float32), ("bf16", torch.bfloat16)]
    results_by_dtype: dict[str, Any] = {}
    overall_pass = True

    for dname, dtype in dtypes_to_test:
        tol = THRESHOLDS[dname]
        # Cast model to target precision with identical initial weights
        model.to(device="cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model.load_state_dict(init_state_cpu)
        model.to(device=device, dtype=dtype)
        model.train()

        jepa_results: dict[str, Any] = {}
        ntp_results: dict[str, Any] = {}
        dtype_pass = True

        # In FP32 on CUDA, check only short/long/mixed cleanly (memory fits easily on A100-40GB)
        for tag, cpu_mb in probe_batches.items():
            bgpu = clone_batch_to_device(cpu_mb, device, "jepa_packed")
            len_m = (
                compute_unpad_lengths(bgpu["attention_mask"]) + args.last_token + 1
            ).tolist()
            len_u = (
                compute_unpad_lengths(bgpu["attention_mask_user"]) + args.last_token + 1
            ).tolist()
            len_a = (
                compute_unpad_lengths(bgpu["attention_mask_assistant"])
                + args.last_token
                + 1
            ).tolist()
            len_aux = [u + a for u, a in zip(len_u, len_a)]

            # --- Packed JEPA: B1 (512) vs B1_tail_trim (S_trim) ---
            b1_in, b1_iu, b1_ia = build_official_b1_inputs(bgpu, args.last_token, dtype)
            ref = _eval_packed_forward_backward(
                model, b1_in, b1_iu, b1_ia, args, len_m, len_aux
            )
            del b1_in
            if device.type == "cuda":
                torch.cuda.empty_cache()

            tr_in, tr_iu, tr_ia, s_trim = build_packed_tail_trimmed_inputs(
                bgpu,
                last_token=args.last_token,
                align_to=args.align_to,
                mask_dtype=dtype,
                trim_tail=True,
                vectorized_mask=True,
            )
            cand = _eval_packed_forward_backward(
                model, tr_in, tr_iu, tr_ia, args, len_m, len_aux
            )
            del tr_in

            h_rel = float(
                (ref["active_h"] - cand["active_h"]).norm().item()
                / max(1e-12, ref["active_h"].norm().item())
            )
            emb_rel = float(
                (ref["emb_pair"] - cand["emb_pair"]).norm().item()
                / max(1e-12, ref["emb_pair"].norm().item())
            )
            lm_abs = abs(ref["lm_loss"] - cand["lm_loss"])
            jepa_abs = abs(ref["jepa_loss"] - cand["jepa_loss"])
            tot_abs = abs(ref["total_loss"] - cand["total_loss"])
            g_rel, g_cos, g_max = _compare_grad_lists(ref["grads"], cand["grads"])

            ok = (
                not ref["has_nan_grad"]
                and not cand["has_nan_grad"]
                and h_rel <= tol["hidden_rel_l2_max"]
                and emb_rel <= tol["hidden_rel_l2_max"]
                and max(lm_abs, jepa_abs, tot_abs) <= tol["loss_abs_max"]
                and g_rel <= tol["grad_rel_l2_max"]
                and g_cos >= tol["grad_cosine_min"]
            )
            dtype_pass = dtype_pass and ok
            jepa_results[tag] = {
                "pass": ok,
                "s_trim": s_trim,
                "ref_lm_loss": round(ref["lm_loss"], 6),
                "cand_lm_loss": round(cand["lm_loss"], 6),
                "lm_loss_abs_diff": lm_abs,
                "ref_jepa_loss": round(ref["jepa_loss"], 6),
                "cand_jepa_loss": round(cand["jepa_loss"], 6),
                "jepa_loss_abs_diff": jepa_abs,
                "active_hidden_rel_l2": h_rel,
                "jepa_embeddings_rel_l2": emb_rel,
                "grad_rel_l2": g_rel,
                "grad_cosine": g_cos,
                "grad_max_abs": g_max,
                "has_nan_grad": ref["has_nan_grad"] or cand["has_nan_grad"],
            }
            del ref, cand
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # --- Fair-comparison NTP: NTP (512) vs NTP_tail_trim (S_trim) ---
            ntp_full = {
                "input_ids": bgpu["input_ids"],
                "labels": bgpu["labels"],
                "attention_mask": bgpu["attention_mask"],
            }
            ntp_ref = _eval_ntp_forward_backward(model, ntp_full, len_m)
            ntp_tr, ntp_s = build_ntp_tail_trimmed_inputs(bgpu, align_to=args.align_to)
            ntp_cand = _eval_ntp_forward_backward(model, ntp_tr, len_m)

            nh_rel = float(
                (ntp_ref["active_h"] - ntp_cand["active_h"]).norm().item()
                / max(1e-12, ntp_ref["active_h"].norm().item())
            )
            nlm_abs = abs(ntp_ref["lm_loss"] - ntp_cand["lm_loss"])
            ng_rel, ng_cos, ng_max = _compare_grad_lists(
                ntp_ref["grads"], ntp_cand["grads"]
            )
            nok = (
                not ntp_ref["has_nan_grad"]
                and not ntp_cand["has_nan_grad"]
                and nh_rel <= tol["hidden_rel_l2_max"]
                and nlm_abs <= tol["loss_abs_max"]
                and ng_rel <= tol["grad_rel_l2_max"]
                and ng_cos >= tol["grad_cosine_min"]
            )
            dtype_pass = dtype_pass and nok
            ntp_results[tag] = {
                "pass": nok,
                "s_trim": ntp_s,
                "lm_loss_abs_diff": nlm_abs,
                "active_hidden_rel_l2": nh_rel,
                "grad_rel_l2": ng_rel,
                "grad_cosine": ng_cos,
                "grad_max_abs": ng_max,
                "has_nan_grad": ntp_ref["has_nan_grad"] or ntp_cand["has_nan_grad"],
            }
            del ntp_ref, ntp_cand
            if device.type == "cuda":
                torch.cuda.empty_cache()

            print(
                f"  [Gate 2 {dname} {tag:5s}] JEPA_B1_trim pass={ok} "
                f"(s_trim={s_trim}, lm_diff={lm_abs:.2e}, jepa_diff={jepa_abs:.2e}, "
                f"h_rel={h_rel:.2e}, grad_rel={g_rel:.2e}, cos={g_cos:.6f}) | "
                f"NTP_trim pass={nok} (s_trim={ntp_s}, grad_rel={ng_rel:.2e})",
                flush=True,
            )

        results_by_dtype[dname] = {
            "pass": dtype_pass,
            "thresholds": tol,
            "jepa_packed_tail_trim_vs_b1": jepa_results,
            "ntp_tail_trim_vs_ntp": ntp_results,
        }
        overall_pass = overall_pass and dtype_pass

    return {"pass": overall_pass, "by_dtype": results_by_dtype}


def run_config_micro_step(
    model: torch.nn.Module,
    batch_gpu: dict[str, torch.Tensor],
    cfg_name: str,
    args: argparse.Namespace,
    model_dtype: torch.dtype,
) -> tuple[float, float, int]:
    """Execute one micro-step forward + backward for a benchmarked configuration."""
    if cfg_name == "ntp":
        out = model(
            input_ids=batch_gpu["input_ids"],
            labels=batch_gpu["labels"],
            attention_mask=batch_gpu["attention_mask"],
        )
        (out.loss / args.grad_accum).backward()
        return float(out.loss.detach().cpu()), 0.0, args.max_length

    if cfg_name == "ntp_tail_trim":
        trimmed, s_trim = build_ntp_tail_trimmed_inputs(
            batch_gpu, align_to=args.align_to
        )
        out = model(**trimmed)
        (out.loss / args.grad_accum).backward()
        return float(out.loss.detach().cpu()), 0.0, s_trim

    if cfg_name == "ntp_h1_h2b":
        lm_loss, _, s_trim = forward_ntp_h1_h2b(
            model, batch_gpu, align_to=args.align_to
        )
        (lm_loss / args.grad_accum).backward()
        return float(lm_loss.detach().cpu()), 0.0, s_trim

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

    bsz = batch_gpu["input_ids"].shape[0]
    if cfg_name == "jepa_packed":
        llm_in, idx_u, idx_a = build_official_b1_inputs(
            batch_gpu, args.last_token, model_dtype
        )
        s_used = args.max_length
    elif cfg_name == "jepa_packed_vec_mask_512":
        llm_in, idx_u, idx_a, s_used = build_packed_tail_trimmed_inputs(
            batch_gpu,
            last_token=args.last_token,
            align_to=args.align_to,
            mask_dtype=model_dtype,
            trim_tail=False,
            vectorized_mask=True,
        )
    elif cfg_name == "jepa_packed_tail_trim":
        llm_in, idx_u, idx_a, s_used = build_packed_tail_trimmed_inputs(
            batch_gpu,
            last_token=args.last_token,
            align_to=args.align_to,
            mask_dtype=model_dtype,
            trim_tail=True,
            vectorized_mask=True,
        )
    else:
        raise ValueError(f"Unknown config: {cfg_name}")

    out = model(**llm_in, output_hidden_states=True)
    lm_loss = out.loss
    aux_h = out.hidden_states[-1][bsz : bsz * 2]
    u_emb = aux_h[range(bsz), idx_u, :]
    a_emb = aux_h[range(bsz), idx_a, :]
    jepa_loss = 1.0 - torch.mean(F.cosine_similarity(u_emb, a_emb, dim=-1))
    total_loss = (args.gamma * lm_loss + args.lbd * jepa_loss) / args.grad_accum
    total_loss.backward()
    return float(lm_loss.detach().cpu()), float(jepa_loss.detach().cpu()), s_used


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_cpu:
        device = torch.device("cpu")
        bench_dtype = torch.float32
        if not torch.cuda.is_available():
            torch.cuda.current_device = lambda: 0
        args.grad_accum = 4
        args.num_blocks = 3
        args.updates_per_block = 1
        args.warmup_updates = 1
    else:
        assert torch.cuda.is_available(), "CUDA GPU required unless --smoke-cpu."
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
        if not args.allow_non_a100:
            assert "A100" in gpu_name, f"Expected A100, got {gpu_name!r}"
        assert torch.cuda.is_bf16_supported()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        bench_dtype = torch.bfloat16

    assert args.num_blocks >= 3

    ledger: dict[str, float] = {}
    t0 = time.perf_counter()
    finetune_mod = import_upstream("finetune")
    model, tokenizer = build_model_and_tokenizer(
        args, finetune_mod, device, bench_dtype
    )
    sync_device(device)
    ledger["model_load_s"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    micro_batches, dataset_stats = prepare_synth_dataset_and_stats(
        args, finetune_mod, tokenizer
    )
    ledger["dataset_prep_s"] = round(time.perf_counter() - t0, 3)

    # Snapshot initial weights on CPU
    init_state_cpu = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    probe_batches = select_probe_batches(micro_batches, args.last_token)

    # =========================================================================
    # Gate 1: Structural & Mask Exactness
    # =========================================================================
    print(
        "\n[Gate 1] Verifying structural isolation, causality, RoPE, and slice bit-identity..."
    )
    t0 = time.perf_counter()
    gate1 = run_gate1_structural_checks(model, probe_batches, args, device, bench_dtype)
    sync_device(device)
    ledger["gate1_structural_s"] = round(time.perf_counter() - t0, 3)
    print(f"  Gate 1 PASS = {gate1['pass']}", flush=True)

    # =========================================================================
    # Gate 2: Fixed-Weight Numerical & Gradient Equivalence (FP32 + BF16)
    # =========================================================================
    print("\n[Gate 2] Verifying FP32 and BF16 hidden states, losses, and gradients...")
    t0 = time.perf_counter()
    gate2 = run_gate2_numerical_checks(
        model, init_state_cpu, probe_batches, args, device
    )
    sync_device(device)
    ledger["gate2_numerical_s"] = round(time.perf_counter() - t0, 3)
    print(f"  Gate 2 PASS = {gate2['pass']}", flush=True)

    correctness_passed = bool(gate1["pass"] and gate2["pass"])

    # Restore benchmark precision (BF16 on A100, FP32 on CPU smoke)
    model.to(device="cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.load_state_dict(init_state_cpu)
    model.to(device=device, dtype=bench_dtype)
    model.train()

    # =========================================================================
    # Gate 3: Single-Session Unprofiled Alternating-Block Timing & Memory
    # =========================================================================
    timing_summary: dict[str, Any] = {}
    memory_summary: dict[str, Any] = {}
    block_log: list[dict[str, Any]] = []
    promotion_decision: dict[str, Any] = {}

    if not correctness_passed and not args.bench_despite_gate_fail:
        print(
            "\n[HALT] Correctness gate FAILED — skipping speed benchmark per protocol."
        )
        promotion_decision = {
            "correctness_passed": False,
            "promoted_to_full_train": False,
            "reason": "Correctness gate (Gate 1 or Gate 2) failed pre-registered tolerances.",
        }
    else:
        if not correctness_passed:
            print(
                "\n[POST-GATE STUDY] Correctness gate FAILED pre-registered BF16 tolerance "
                "(promoted_to_full_train remains False); proceeding with speed/memory benchmark "
                "because --bench-despite-gate-fail is set.",
                flush=True,
            )
        else:
            print(
                "\n[Gate 3] Running single-session unprofiled alternating-block benchmark..."
            )
        t0 = time.perf_counter()
        weights_gib = (
            round(torch.cuda.memory_allocated(device) / (1024**3), 4)
            if device.type == "cuda"
            else 0.0
        )

        # Effective FLOPs reference (same effective tokens for NTP/NTP_trim and B1/B1_trim)
        flops_ntp = compute_analytical_flops_per_update(
            model, micro_batches, "ntp", args
        )
        flops_b1 = compute_analytical_flops_per_update(
            model, micro_batches, "jepa_packed", args
        )

        schedules = [
            BENCH_CONFIGS[b % len(BENCH_CONFIGS) :]
            + BENCH_CONFIGS[: b % len(BENCH_CONFIGS)]
            for b in range(args.num_blocks)
        ]

        times_by_cfg: dict[str, list[float]] = {c: [] for c in BENCH_CONFIGS}
        trimmed_lens_by_cfg: dict[str, list[int]] = {c: [] for c in BENCH_CONFIGS}
        sample_losses: dict[str, dict[str, float]] = {}

        for b_idx, sched in enumerate(schedules):
            for cfg in sched:
                model.load_state_dict(init_state_cpu)
                model.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
                mb_cursor = 0
                is_ntp = cfg.startswith("ntp")
                clone_mode = "ntp" if is_ntp else "jepa_packed"

                # Warmup
                for _ in range(args.warmup_updates):
                    for _ in range(args.grad_accum):
                        bgpu = clone_batch_to_device(
                            micro_batches[mb_cursor], device, clone_mode
                        )
                        mb_cursor += 1
                        run_config_micro_step(model, bgpu, cfg, args, bench_dtype)
                        del bgpu
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                sync_device(device)

                if device.type == "cuda":
                    steady_gib = torch.cuda.memory_allocated(device) / (1024**3)
                    torch.cuda.reset_peak_memory_stats(device)
                else:
                    steady_gib = 0.0

                for u_idx in range(args.updates_per_block):
                    sync_device(device)
                    tu0 = time.perf_counter()
                    last_lm, last_jepa = 0.0, 0.0
                    for _ in range(args.grad_accum):
                        bgpu = clone_batch_to_device(
                            micro_batches[mb_cursor], device, clone_mode
                        )
                        mb_cursor += 1
                        last_lm, last_jepa, s_used = run_config_micro_step(
                            model, bgpu, cfg, args, bench_dtype
                        )
                        trimmed_lens_by_cfg[cfg].append(s_used)
                        del bgpu
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    sync_device(device)
                    dt = time.perf_counter() - tu0

                    times_by_cfg[cfg].append(dt)
                    sample_losses[cfg] = {
                        "lm_loss": round(last_lm, 5),
                        "jepa_loss": round(last_jepa, 5),
                    }
                    block_log.append(
                        {
                            "block": b_idx,
                            "config": cfg,
                            "update_in_block": u_idx,
                            "step_s": round(dt, 4),
                            "telemetry": query_gpu_telemetry(),
                        }
                    )
                    print(
                        f"  block={b_idx} cfg={cfg:26s} upd={u_idx} -> {dt:.4f}s "
                        f"(mean_S={statistics.fmean(trimmed_lens_by_cfg[cfg]):.1f}, "
                        f"lm={last_lm:.4f}, jepa={last_jepa:.4f})",
                        flush=True,
                    )

                if device.type == "cuda":
                    pk_alloc = torch.cuda.max_memory_allocated(device) / (1024**3)
                    pk_res = torch.cuda.max_memory_reserved(device) / (1024**3)
                    prev = memory_summary.get(cfg)
                    if prev is None or pk_alloc > prev["peak_allocated_gib"]:
                        memory_summary[cfg] = {
                            "model_weights_gib": weights_gib,
                            "weights_plus_adamw_gib": round(steady_gib, 4),
                            "peak_allocated_gib": round(pk_alloc, 4),
                            "peak_reserved_gib": round(pk_res, 4),
                            "peak_activation_overhead_gib": round(
                                pk_alloc - steady_gib, 4
                            ),
                        }
                else:
                    memory_summary[cfg] = {
                        "model_weights_gib": 0.0,
                        "weights_plus_adamw_gib": 0.0,
                        "peak_allocated_gib": 0.0,
                        "peak_reserved_gib": 0.0,
                        "peak_activation_overhead_gib": 0.0,
                    }
                del opt
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        ledger["gate3_benchmark_s"] = round(time.perf_counter() - t0, 3)

        ntp_mean = statistics.fmean(times_by_cfg["ntp"])
        ntp_trim_mean = statistics.fmean(times_by_cfg["ntp_tail_trim"])
        ntp_h1_h2b_mean = statistics.fmean(times_by_cfg["ntp_h1_h2b"])
        b1_mean = statistics.fmean(times_by_cfg["jepa_packed"])
        b1_std = (
            statistics.stdev(times_by_cfg["jepa_packed"])
            if len(times_by_cfg["jepa_packed"]) > 1
            else 0.0
        )

        for cfg in BENCH_CONFIGS:
            ts = times_by_cfg[cfg]
            mean_s = statistics.fmean(ts)
            std_s = statistics.stdev(ts) if len(ts) > 1 else 0.0
            fl = flops_ntp if cfg.startswith("ntp") else flops_b1
            eff_tok = fl["effective_tokens_per_update"]
            eff_6n_tflops_s = fl["effective_flops"]["train_6n_tflops"] / mean_s
            mean_s_len = statistics.fmean(trimmed_lens_by_cfg[cfg])
            seq_mult = 1 if cfg.startswith("ntp") else 2
            actual_padded_tok = (
                args.batch_size * args.grad_accum * seq_mult * mean_s_len
            )

            timing_summary[cfg] = {
                "n_timed_updates": len(ts),
                "all_step_s": [round(x, 4) for x in ts],
                "mean_step_s": round(mean_s, 4),
                "std_step_s": round(std_s, 4),
                "cv_pct": round(100.0 * std_s / mean_s, 2),
                "mean_trimmed_seq_len": round(mean_s_len, 2),
                "min_trimmed_seq_len": min(trimmed_lens_by_cfg[cfg]),
                "max_trimmed_seq_len": max(trimmed_lens_by_cfg[cfg]),
                "extrapolated_252_updates_min": round(mean_s * 252.0 / 60.0, 2),
                "ratio_vs_ntp_512": round(mean_s / ntp_mean, 4),
                "ratio_vs_ntp_tail_trim": round(mean_s / ntp_trim_mean, 4),
                "ratio_vs_ntp_h1_h2b": round(mean_s / ntp_h1_h2b_mean, 4),
                "ratio_vs_b1_512": round(mean_s / b1_mean, 4),
                "speedup_vs_b1_512_x": round(b1_mean / mean_s, 3),
                "time_reduction_vs_b1_512_pct": round(
                    100.0 * (1.0 - mean_s / b1_mean), 2
                ),
                "effective_tokens_per_s": round(eff_tok / mean_s, 1),
                "actual_processed_tokens_per_s": round(actual_padded_tok / mean_s, 1),
                "effective_mfu_6n_pct": (
                    round(100.0 * eff_6n_tflops_s / A100_BF16_PEAK_TFLOPS, 2)
                    if not args.smoke_cpu
                    else None
                ),
                "sample_losses": sample_losses[cfg],
            }

        cand_mean = timing_summary["jepa_packed_tail_trim"]["mean_step_s"]
        cand_std = timing_summary["jepa_packed_tail_trim"]["std_step_s"]
        red_pct = timing_summary["jepa_packed_tail_trim"][
            "time_reduction_vs_b1_512_pct"
        ]
        comb_std = (b1_std**2 + cand_std**2) ** 0.5
        margin_sigma = (b1_mean - cand_mean) / max(1e-9, comb_std)
        mem_ok = (
            memory_summary["jepa_packed_tail_trim"]["peak_allocated_gib"]
            <= memory_summary["jepa_packed"]["peak_allocated_gib"] + 0.5
        )
        promoted = (
            correctness_passed
            and red_pct >= PROMOTION_MIN_SPEEDUP_PCT
            and margin_sigma >= 3.0
            and mem_ok
        )
        h1_h2b_mean = timing_summary["jepa_packed_h1_h2b"]["mean_step_s"]
        h2b_mean = timing_summary["jepa_packed_h2b_active_lm_head"]["mean_step_s"]
        promotion_decision = {
            "correctness_passed": correctness_passed,
            "bench_despite_gate_fail": bool(args.bench_despite_gate_fail),
            "time_reduction_vs_b1_pct": red_pct,
            "speedup_vs_b1_x": round(b1_mean / cand_mean, 3),
            "fair_cost_ratio_jepa_trim_vs_ntp_trim": round(
                cand_mean / ntp_trim_mean, 4
            ),
            "baseline_cost_ratio_b1_vs_ntp_512": round(b1_mean / ntp_mean, 4),
            "ntp_tail_trim_time_reduction_pct": round(
                100.0 * (1.0 - ntp_trim_mean / ntp_mean), 2
            ),
            "h1_h2b_post_gate_summary": {
                "jepa_h1_h2b_mean_step_s": h1_h2b_mean,
                "ntp_h1_h2b_mean_step_s": round(ntp_h1_h2b_mean, 4),
                "time_reduction_vs_b1_pct": timing_summary["jepa_packed_h1_h2b"][
                    "time_reduction_vs_b1_512_pct"
                ],
                "speedup_vs_b1_x": round(b1_mean / h1_h2b_mean, 3),
                "speedup_vs_h2b_x": round(h2b_mean / h1_h2b_mean, 3),
                "fair_cost_ratio_jepa_h1_h2b_vs_ntp_h1_h2b": round(
                    h1_h2b_mean / ntp_h1_h2b_mean, 4
                ),
                "memory_saved_vs_b1_gib": round(
                    memory_summary["jepa_packed"]["peak_allocated_gib"]
                    - memory_summary["jepa_packed_h1_h2b"]["peak_allocated_gib"],
                    3,
                ),
            },
            "compile_cost_s": 0.0,
            "margin_in_combined_std": round(margin_sigma, 1),
            "memory_no_regression": mem_ok,
            "memory_saved_vs_b1_gib": round(
                memory_summary["jepa_packed"]["peak_allocated_gib"]
                - memory_summary["jepa_packed_tail_trim"]["peak_allocated_gib"],
                3,
            ),
            "promotion_threshold_pct": PROMOTION_MIN_SPEEDUP_PCT,
            "promoted_to_full_train": promoted,
            "strict_protocol_note": (
                "Passed all pre-registered gates."
                if correctness_passed
                else "Failed pre-registered BF16 single-step tolerance; NOT promoted under main protocol (H2b remains strict protocol winner). Speed/memory measured under --bench-despite-gate-fail for Post-Gate BF16 shape-drift sensitivity study."
            ),
        }

    ledger["total_wall_s"] = round(time.perf_counter() - t_start, 3)
    ledger["total_gpu_hours"] = round(
        (ledger["total_wall_s"] / 3600.0) if device.type == "cuda" else 0.0, 4
    )

    report = {
        "stage": "Part B-2 (Stage 3a) — H1 Tail Trimming Correctness Gate & Alternating Benchmark",
        "mode": "smoke_cpu" if args.smoke_cpu else "formal_a100",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_info": collect_run_info(),
        "settings": vars(args),
        "gpu_time_ledger": ledger,
        "gate1_structural": gate1,
        "gate2_numerical": gate2,
        "gate3_unprofiled_timing": timing_summary,
        "gate3_memory_footprint_gib": memory_summary,
        "gate3_alternating_block_log": block_log,
        "promotion_decision": promotion_decision,
    }

    if args.smoke_cpu:
        out_name = "part_b2_smoke_cpu.json"
    elif args.bench_despite_gate_fail:
        out_name = "part_b2_post_gate_h1_bench_results.json"
    else:
        out_name = "part_b2_a100_gate_results.json"
    out_json = out_dir / out_name
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"\n[Done] Wrote {out_json} | Promotion decision: {json.dumps(promotion_decision)}"
    )


if __name__ == "__main__":
    main()
