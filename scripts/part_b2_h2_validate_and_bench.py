"""Part B-2 (Stage 3a — H2a & H2b): Correctness Gates & Alternating A100 Benchmark.

Evaluates our two backbone-preserving targeted optimizations from ``next_steps.md`` §5.1
Direction 2 (both eliminating the 44,432/update host syncs and redundant 128K ``lm_head``
+ FP32 CrossEntropy computation while keeping exact ``[2B, 512]`` backbone shapes):
  - **H2a (``jepa_packed_h2a_aux_hidden_only`` — JEPA-specific)**:
    Vectorized GPU 4D mask + direct ``model.model(...)`` backbone + ``lm_head`` ONLY on
    main NTP rows ``hidden[:B]`` (skipping auxiliary ``Text | Code`` rows where ``labels == -100``).
  - **H2b (``jepa_packed_h2b_active_lm_head`` — JEPA + fair-comparison ``ntp_active_lm_head``)**:
    Vectorized GPU 4D mask + direct ``model.model(...)`` backbone + ``lm_head`` ONLY on
    active supervised positions ``shift_labels != -100`` (~14% of main tokens).

Also records a standalone BF16 diagnostic for H1 tail trimming with ``align_to=128``
(complementing Job 54612's ``align_to=16`` result) to confirm the root cause of A100 BF16
GEMM kernel-switch drift.

Enforces the exact pre-registered tolerances from ``next_steps.md`` §5.2 (never relaxed):
  - FP32: hidden rel L2 <= 1e-4, loss abs <= 1e-5, grad rel L2 <= 1e-4, grad cosine >= 0.999999
  - BF16: hidden rel L2 <= 0.02, loss abs <= 0.02, grad rel L2 <= 0.05, grad cosine >= 0.999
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
)
from jepa_hpml.tail_trim import (  # noqa: E402
    build_packed_tail_trimmed_inputs,
    compute_unpad_lengths,
)
from jepa_hpml.upstream import DATASETS_DIR, import_upstream  # noqa: E402
from scripts.part_b1_profile import (  # noqa: E402
    build_model_and_tokenizer,
    clone_batch_to_device,
    prepare_synth_dataset_and_stats,
    query_gpu_telemetry,
    sync_device,
    upstream_last_token_index,
)
from scripts.part_b2_validate_and_bench import (  # noqa: E402
    PROMOTION_MIN_SPEEDUP_PCT,
    THRESHOLDS,
    _compare_grad_lists,
    _eval_ntp_forward_backward,
    _eval_packed_forward_backward,
    build_official_b1_inputs,
    select_probe_batches,
)

BENCH_CONFIGS = [
    "ntp",
    "ntp_active_lm_head",
    "jepa_packed",
    "jepa_packed_vec_mask",
    "jepa_packed_h2a_aux_hidden_only",
    "jepa_packed_h2b_active_lm_head",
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
    p.add_argument("--num-blocks", type=int, default=4)
    p.add_argument("--updates-per-block", type=int, default=2)
    p.add_argument("--warmup-updates", type=int, default=1)
    p.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "part_b2"))
    p.add_argument("--smoke-cpu", action="store_true")
    p.add_argument("--allow-non-a100", action="store_true")
    return p.parse_args()


def _eval_h2_forward_backward(
    model: torch.nn.Module,
    batch_gpu: dict[str, torch.Tensor],
    args: argparse.Namespace,
    active_lm_head_only: bool,
    dtype: torch.dtype,
    active_main_lens: list[int],
    active_aux_lens: list[int],
) -> dict[str, Any]:
    model.zero_grad(set_to_none=True)
    bsz = batch_gpu["input_ids"].shape[0]
    res = forward_jepa_packed_h2(
        model,
        batch_gpu,
        last_token=args.last_token,
        lbd=args.lbd,
        gamma=args.gamma,
        active_lm_head_only=active_lm_head_only,
        mask_dtype=dtype,
    )
    res["total_loss"].backward()

    last_h = res["last_hidden"]
    chunks = []
    for i in range(bsz):
        chunks.append(last_h[i, : active_main_lens[i]].detach().float().cpu())
        chunks.append(last_h[bsz + i, : active_aux_lens[i]].detach().float().cpu())
    active_h = torch.cat(chunks, dim=0)
    emb_pair = torch.cat(
        [
            res["user_embedding"].detach().float().cpu(),
            res["assistant_embedding"].detach().float().cpu(),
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
        "lm_loss": float(res["lm_loss"].detach().float().cpu()),
        "jepa_loss": float(res["jepa_loss"].detach().float().cpu()),
        "total_loss": float(res["total_loss"].detach().float().cpu()),
        "active_h": active_h,
        "emb_pair": emb_pair,
        "grads": grads,
        "has_nan_grad": has_nan,
    }


def _eval_ntp_active_forward_backward(
    model: torch.nn.Module,
    ntp_inputs: dict[str, torch.Tensor],
    active_main_lens: list[int],
) -> dict[str, Any]:
    model.zero_grad(set_to_none=True)
    loss, last_h = forward_ntp_active_lm_head(model, ntp_inputs)
    loss.backward()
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


def run_gate1_structural(
    probe_batches: dict[str, dict[str, torch.Tensor]],
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    all_pass = True
    details: dict[str, Any] = {}
    for tag, cpu_mb in probe_batches.items():
        bgpu = clone_batch_to_device(cpu_mb, device, "jepa_packed")
        bsz = bgpu["input_ids"].shape[0]

        for key in (
            "attention_mask",
            "attention_mask_user",
            "attention_mask_assistant",
        ):
            id_key = key.replace("attention_mask", "input_ids")
            up_idx = upstream_last_token_index(bgpu[id_key], bgpu[key], args.last_token)
            vec_idx = compute_unpad_lengths(bgpu[key]) + args.last_token
            assert torch.equal(up_idx, vec_idx), f"unpad mismatch on {tag}/{key}"

        b1_in, b1_iu, b1_ia = build_official_b1_inputs(bgpu, args.last_token, dtype)
        vec_in, vec_iu, vec_ia, s_used = build_packed_tail_trimmed_inputs(
            bgpu,
            last_token=args.last_token,
            align_to=16,
            mask_dtype=dtype,
            trim_tail=False,
            vectorized_mask=True,
        )

        ids_exact = torch.equal(vec_in["input_ids"], b1_in["input_ids"])
        labels_exact = torch.equal(vec_in["labels"], b1_in["labels"])
        mask_exact = torch.equal(vec_in["attention_mask"], b1_in["attention_mask"])
        idx_exact = torch.equal(vec_iu, b1_iu) and torch.equal(vec_ia, b1_ia)
        aux_labels_all_ignored = bool((b1_in["labels"][bsz:] == -100).all().item())

        # Explicit Text/Code isolation, intra-segment causality, and predictor visibility
        lu = (
            compute_unpad_lengths(bgpu["attention_mask_user"]) + args.last_token + 1
        ).tolist()
        la = (
            compute_unpad_lengths(bgpu["attention_mask_assistant"])
            + args.last_token
            + 1
        ).tolist()
        m = vec_in["attention_mask"]
        isolation_ok = True
        causality_ok = True
        predictor_ok = True
        for i in range(bsz):
            aux_m = m[bsz + i, 0]
            u_len, a_len = lu[i], la[i]
            if not torch.isneginf(aux_m[:u_len, u_len : u_len + a_len]).all().item():
                isolation_ok = False
            if not torch.isneginf(aux_m[u_len : u_len + a_len, :u_len]).all().item():
                isolation_ok = False
            u_tri = aux_m[:u_len, :u_len]
            a_tri = aux_m[u_len : u_len + a_len, u_len : u_len + a_len]
            u_upper = torch.triu(torch.ones_like(u_tri, dtype=torch.bool), diagonal=1)
            a_upper = torch.triu(torch.ones_like(a_tri, dtype=torch.bool), diagonal=1)
            if (
                not (u_tri[~u_upper] == 0).all().item()
                or not torch.isneginf(u_tri[u_upper]).all().item()
            ):
                causality_ok = False
            if (
                not (a_tri[~a_upper] == 0).all().item()
                or not torch.isneginf(a_tri[a_upper]).all().item()
            ):
                causality_ok = False
            pu = int(vec_iu[i].item())
            pa = int(vec_ia[i].item())
            if (
                not (aux_m[pu, : pu + 1] == 0).all().item()
                or not torch.isneginf(aux_m[pu, pu + 1 :]).all().item()
            ):
                predictor_ok = False
            if (
                not torch.isneginf(aux_m[pa, :u_len]).all().item()
                or not (aux_m[pa, u_len : pa + 1] == 0).all().item()
            ):
                predictor_ok = False

        # Count active supervised tokens vs total tokens in main/full
        shift_labels = F.pad(b1_in["labels"][:bsz], (0, 1), value=-100)[:, 1:]
        n_active_lm = int((shift_labels != -100).sum().item())
        n_total_b1 = int(b1_in["labels"].numel())

        ok = all(
            [
                ids_exact,
                labels_exact,
                mask_exact,
                idx_exact,
                aux_labels_all_ignored,
                isolation_ok,
                causality_ok,
                predictor_ok,
            ]
        )
        all_pass = all_pass and ok
        details[tag] = {
            "pass": ok,
            "seq_len": s_used,
            "ids_exact": ids_exact,
            "labels_exact": labels_exact,
            "mask_exact": mask_exact,
            "idx_exact": idx_exact,
            "aux_labels_all_ignored": aux_labels_all_ignored,
            "text_code_isolation": isolation_ok,
            "intra_segment_causality": causality_ok,
            "predictor_visibility": predictor_ok,
            "active_lm_tokens": n_active_lm,
            "total_b1_positions": n_total_b1,
            "lm_head_token_reduction_pct": round(
                100.0 * (1.0 - n_active_lm / n_total_b1), 2
            ),
        }
    return {"pass": all_pass, "batches": details}


def _score_jepa_pair(
    ref: dict[str, Any], cand: dict[str, Any], tol: dict[str, float]
) -> dict[str, Any]:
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
    return {
        "pass": ok,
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


def _score_ntp_pair(
    ref: dict[str, Any], cand: dict[str, Any], tol: dict[str, float]
) -> dict[str, Any]:
    h_rel = float(
        (ref["active_h"] - cand["active_h"]).norm().item()
        / max(1e-12, ref["active_h"].norm().item())
    )
    lm_abs = abs(ref["lm_loss"] - cand["lm_loss"])
    g_rel, g_cos, g_max = _compare_grad_lists(ref["grads"], cand["grads"])
    ok = (
        not ref["has_nan_grad"]
        and not cand["has_nan_grad"]
        and h_rel <= tol["hidden_rel_l2_max"]
        and lm_abs <= tol["loss_abs_max"]
        and g_rel <= tol["grad_rel_l2_max"]
        and g_cos >= tol["grad_cosine_min"]
    )
    return {
        "pass": ok,
        "ref_lm_loss": round(ref["lm_loss"], 6),
        "cand_lm_loss": round(cand["lm_loss"], 6),
        "lm_loss_abs_diff": lm_abs,
        "active_hidden_rel_l2": h_rel,
        "grad_rel_l2": g_rel,
        "grad_cosine": g_cos,
        "grad_max_abs": g_max,
        "has_nan_grad": ref["has_nan_grad"] or cand["has_nan_grad"],
    }


def run_gate2_numerical(
    model: torch.nn.Module,
    init_state_cpu: dict[str, torch.Tensor],
    probe_batches: dict[str, dict[str, torch.Tensor]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    results_by_dtype: dict[str, Any] = {}
    h2a_all_pass = True
    h2b_all_pass = True
    ntp_active_all_pass = True
    h1_align128_diag: dict[str, Any] = {}

    for dname, dtype in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        tol = THRESHOLDS[dname]
        model.to(device="cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model.load_state_dict(init_state_cpu)
        model.to(device=device, dtype=dtype)
        model.train()

        h2a_res, h2b_res, ntp_res = {}, {}, {}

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

            # Reference B1
            b1_in, b1_iu, b1_ia = build_official_b1_inputs(bgpu, args.last_token, dtype)
            ref_b1 = _eval_packed_forward_backward(
                model, b1_in, b1_iu, b1_ia, args, len_m, len_aux
            )
            del b1_in
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Candidate H2a (aux_hidden_only)
            cand_h2a = _eval_h2_forward_backward(
                model,
                bgpu,
                args,
                active_lm_head_only=False,
                dtype=dtype,
                active_main_lens=len_m,
                active_aux_lens=len_aux,
            )
            h2a_res[tag] = _score_jepa_pair(ref_b1, cand_h2a, tol)
            h2a_all_pass = h2a_all_pass and h2a_res[tag]["pass"]
            del cand_h2a
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Candidate H2b (active_lm_head)
            cand_h2b = _eval_h2_forward_backward(
                model,
                bgpu,
                args,
                active_lm_head_only=True,
                dtype=dtype,
                active_main_lens=len_m,
                active_aux_lens=len_aux,
            )
            h2b_res[tag] = _score_jepa_pair(ref_b1, cand_h2b, tol)
            h2b_all_pass = h2b_all_pass and h2b_res[tag]["pass"]
            del cand_h2b
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Standalone BF16 diagnostic for H1 align_to=128 (on mixed batch only, 1 extra forward/bwd)
            if dname == "bf16" and tag == "mixed":
                tr128_in, tr128_iu, tr128_ia, s128 = build_packed_tail_trimmed_inputs(
                    bgpu,
                    last_token=args.last_token,
                    align_to=128,
                    mask_dtype=dtype,
                    trim_tail=True,
                    vectorized_mask=True,
                )
                cand_128 = _eval_packed_forward_backward(
                    model, tr128_in, tr128_iu, tr128_ia, args, len_m, len_aux
                )
                h1_align128_diag = _score_jepa_pair(ref_b1, cand_128, tol)
                h1_align128_diag["s_trim"] = s128
                del tr128_in, cand_128
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del ref_b1
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Fair-comparison NTP vs NTP_active_lm_head
            ntp_full = {
                "input_ids": bgpu["input_ids"],
                "labels": bgpu["labels"],
                "attention_mask": bgpu["attention_mask"],
            }
            ref_ntp = _eval_ntp_forward_backward(model, ntp_full, len_m)
            cand_ntp = _eval_ntp_active_forward_backward(model, ntp_full, len_m)
            ntp_res[tag] = _score_ntp_pair(ref_ntp, cand_ntp, tol)
            ntp_active_all_pass = ntp_active_all_pass and ntp_res[tag]["pass"]
            del ref_ntp, cand_ntp
            if device.type == "cuda":
                torch.cuda.empty_cache()

            r_a, r_b, r_n = h2a_res[tag], h2b_res[tag], ntp_res[tag]
            print(
                f"  [Gate 2 {dname} {tag:5s}] "
                f"H2a pass={r_a['pass']} (h_rel={r_a['active_hidden_rel_l2']:.2e}, lm={r_a['lm_loss_abs_diff']:.2e}, grad={r_a['grad_rel_l2']:.2e}, cos={r_a['grad_cosine']:.6f}) | "
                f"H2b pass={r_b['pass']} (h_rel={r_b['active_hidden_rel_l2']:.2e}, lm={r_b['lm_loss_abs_diff']:.2e}, grad={r_b['grad_rel_l2']:.2e}, cos={r_b['grad_cosine']:.6f}) | "
                f"NTP_act pass={r_n['pass']} (grad={r_n['grad_rel_l2']:.2e})",
                flush=True,
            )

        results_by_dtype[dname] = {
            "thresholds": tol,
            "jepa_h2a_aux_hidden_only_vs_b1": h2a_res,
            "jepa_h2b_active_lm_head_vs_b1": h2b_res,
            "ntp_active_lm_head_vs_ntp": ntp_res,
        }

    if h1_align128_diag:
        print(
            f"  [Diagnostic H1 align_to=128 BF16 mixed] pass={h1_align128_diag['pass']} "
            f"(s_trim={h1_align128_diag['s_trim']}, h_rel={h1_align128_diag['active_hidden_rel_l2']:.2e}, "
            f"grad={h1_align128_diag['grad_rel_l2']:.2e}, cos={h1_align128_diag['grad_cosine']:.6f})",
            flush=True,
        )

    return {
        "h2a_pass": h2a_all_pass,
        "h2b_pass": h2b_all_pass and ntp_active_all_pass,
        "ntp_active_pass": ntp_active_all_pass,
        "pass": h2a_all_pass or (h2b_all_pass and ntp_active_all_pass),
        "by_dtype": results_by_dtype,
        "h1_align128_bf16_diagnostic": h1_align128_diag,
    }


def run_config_micro_step(
    model: torch.nn.Module,
    batch_gpu: dict[str, torch.Tensor],
    cfg_name: str,
    args: argparse.Namespace,
    model_dtype: torch.dtype,
) -> tuple[float, float]:
    if cfg_name == "ntp":
        out = model(
            input_ids=batch_gpu["input_ids"],
            labels=batch_gpu["labels"],
            attention_mask=batch_gpu["attention_mask"],
        )
        (out.loss / args.grad_accum).backward()
        return float(out.loss.detach().cpu()), 0.0

    if cfg_name == "ntp_active_lm_head":
        lm_loss, _ = forward_ntp_active_lm_head(model, batch_gpu)
        (lm_loss / args.grad_accum).backward()
        return float(lm_loss.detach().cpu()), 0.0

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
        total_loss = args.gamma * lm_loss + args.lbd * jepa_loss
        (total_loss / args.grad_accum).backward()
        return float(lm_loss.detach().cpu()), float(jepa_loss.detach().cpu())

    if cfg_name == "jepa_packed_vec_mask":
        bsz = batch_gpu["input_ids"].shape[0]
        llm_in, idx_u, idx_a, _ = build_packed_tail_trimmed_inputs(
            batch_gpu,
            last_token=args.last_token,
            align_to=16,
            mask_dtype=model_dtype,
            trim_tail=False,
            vectorized_mask=True,
        )
        out = model(**llm_in, output_hidden_states=True)
        lm_loss = out.loss
        aux_h = out.hidden_states[-1][bsz : bsz * 2]
        u_emb = aux_h[range(bsz), idx_u, :]
        a_emb = aux_h[range(bsz), idx_a, :]
        jepa_loss = 1.0 - torch.mean(F.cosine_similarity(u_emb, a_emb, dim=-1))
        total_loss = args.gamma * lm_loss + args.lbd * jepa_loss
        (total_loss / args.grad_accum).backward()
        return float(lm_loss.detach().cpu()), float(jepa_loss.detach().cpu())

    if cfg_name == "jepa_packed_h2a_aux_hidden_only":
        res = forward_jepa_packed_h2(
            model,
            batch_gpu,
            last_token=args.last_token,
            lbd=args.lbd,
            gamma=args.gamma,
            active_lm_head_only=False,
            mask_dtype=model_dtype,
        )
        (res["total_loss"] / args.grad_accum).backward()
        return float(res["lm_loss"].detach().cpu()), float(
            res["jepa_loss"].detach().cpu()
        )

    if cfg_name == "jepa_packed_h2b_active_lm_head":
        res = forward_jepa_packed_h2(
            model,
            batch_gpu,
            last_token=args.last_token,
            lbd=args.lbd,
            gamma=args.gamma,
            active_lm_head_only=True,
            mask_dtype=model_dtype,
        )
        (res["total_loss"] / args.grad_accum).backward()
        return float(res["lm_loss"].detach().cpu()), float(
            res["jepa_loss"].detach().cpu()
        )

    raise ValueError(f"Unknown cfg_name: {cfg_name}")


def run_full_optimizer_update(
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
    n_mb = len(micro_batches)
    clone_layout = "ntp" if cfg_name.startswith("ntp") else "jepa_packed"

    for k in range(args.grad_accum):
        mb_cpu = micro_batches[(start_idx + k) % n_mb]
        bgpu = clone_batch_to_device(mb_cpu, device, clone_layout)
        lm_v, jepa_v = run_config_micro_step(model, bgpu, cfg_name, args, model_dtype)
        lm_sum += lm_v
        jepa_sum += jepa_v

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    sync_device(device)
    dt = time.perf_counter() - t0
    return {
        "wall_s": dt,
        "mean_lm_loss": lm_sum / args.grad_accum,
        "mean_jepa_loss": jepa_sum / args.grad_accum,
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_script_start = time.perf_counter()

    if args.smoke_cpu:
        device = torch.device("cpu")
        model_dtype = torch.float32
        args.grad_accum = 4
        args.num_blocks = 3
        args.updates_per_block = 1
        args.warmup_updates = 1
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required unless --smoke-cpu is set.")
        device = torch.device("cuda:0")
        model_dtype = torch.bfloat16
        gpu_name = torch.cuda.get_device_name(0)
        if "A100" not in gpu_name and not args.allow_non_a100:
            raise RuntimeError(f"Expected A100 GPU, got {gpu_name}.")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    finetune_mod = import_upstream("finetune")
    if args.smoke_cpu:
        torch.cuda.current_device = lambda: 0  # type: ignore[assignment]

    t_load0 = time.perf_counter()
    model, tokenizer = build_model_and_tokenizer(
        args, finetune_mod, device, model_dtype
    )
    init_state_cpu = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    sync_device(device)
    model_load_s = time.perf_counter() - t_load0

    t_data0 = time.perf_counter()
    micro_batches, dataset_stats = prepare_synth_dataset_and_stats(
        args, finetune_mod, tokenizer
    )
    dataset_prep_s = time.perf_counter() - t_data0
    probe_batches = select_probe_batches(micro_batches, args.last_token)

    print(
        "\n[Gate 1] Verifying structural isolation, causality, and exact mask/label properties...",
        flush=True,
    )
    t_g1 = time.perf_counter()
    gate1 = run_gate1_structural(probe_batches, args, device, model_dtype)
    gate1_s = time.perf_counter() - t_g1
    print(f"  Gate 1 PASS = {gate1['pass']}", flush=True)

    print(
        "\n[Gate 2] Verifying FP32 and BF16 hidden states, losses, and gradients for H2a, H2b, NTP_active...",
        flush=True,
    )
    t_g2 = time.perf_counter()
    gate2 = run_gate2_numerical(model, init_state_cpu, probe_batches, args, device)
    gate2_s = time.perf_counter() - t_g2
    print(
        f"  Gate 2 PASS: H2a={gate2['h2a_pass']} | H2b={gate2['h2b_pass']} | NTP_active={gate2['ntp_active_pass']}",
        flush=True,
    )

    # Restore BF16/target dtype for Gate 3
    model.to(device="cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.load_state_dict(init_state_cpu)
    model.to(device=device, dtype=model_dtype)
    model.train()

    timing_summary: dict[str, Any] = {}
    memory_summary: dict[str, Any] = {}
    block_log: list[dict[str, Any]] = []
    gate3_s = 0.0

    if gate1["pass"] and gate2["pass"]:
        print(
            "\n[Gate 3] Running single-session unprofiled alternating-block benchmark...",
            flush=True,
        )
        t_g3 = time.perf_counter()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        per_cfg_times: dict[str, list[float]] = {c: [] for c in BENCH_CONFIGS}
        per_cfg_peak_alloc: dict[str, list[float]] = {c: [] for c in BENCH_CONFIGS}
        per_cfg_peak_res: dict[str, list[float]] = {c: [] for c in BENCH_CONFIGS}

        for b_idx in range(args.num_blocks):
            order = (
                BENCH_CONFIGS[b_idx % len(BENCH_CONFIGS) :]
                + BENCH_CONFIGS[: b_idx % len(BENCH_CONFIGS)]
            )
            for cfg in order:
                model.load_state_dict(init_state_cpu)
                model.to(device=device, dtype=model_dtype)
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)

                for w in range(args.warmup_updates):
                    run_full_optimizer_update(
                        model,
                        optimizer,
                        micro_batches,
                        w * args.grad_accum,
                        cfg,
                        args,
                        device,
                        model_dtype,
                    )
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                for u in range(args.updates_per_block):
                    start_mb = (args.warmup_updates + u) * args.grad_accum
                    rec = run_full_optimizer_update(
                        model,
                        optimizer,
                        micro_batches,
                        start_mb,
                        cfg,
                        args,
                        device,
                        model_dtype,
                    )
                    per_cfg_times[cfg].append(rec["wall_s"])
                    block_log.append(
                        {
                            "block": b_idx,
                            "config": cfg,
                            "update": u,
                            "wall_s": round(rec["wall_s"], 5),
                            "mean_lm_loss": round(rec["mean_lm_loss"], 5),
                            "mean_jepa_loss": round(rec["mean_jepa_loss"], 5),
                            "telemetry": query_gpu_telemetry(),
                        }
                    )
                    print(
                        f"  block={b_idx} cfg={cfg:32s} upd={u} -> {rec['wall_s']:.4f}s "
                        f"(lm={rec['mean_lm_loss']:.4f}, jepa={rec['mean_jepa_loss']:.4f})",
                        flush=True,
                    )

                if device.type == "cuda":
                    per_cfg_peak_alloc[cfg].append(
                        torch.cuda.max_memory_allocated(device) / (1024**3)
                    )
                    per_cfg_peak_res[cfg].append(
                        torch.cuda.max_memory_reserved(device) / (1024**3)
                    )
                else:
                    per_cfg_peak_alloc[cfg].append(0.0)
                    per_cfg_peak_res[cfg].append(0.0)
                del optimizer
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        gate3_s = time.perf_counter() - t_g3

        b1_mean = statistics.mean(per_cfg_times["jepa_packed"])
        b1_std = (
            statistics.stdev(per_cfg_times["jepa_packed"])
            if len(per_cfg_times["jepa_packed"]) > 1
            else 0.0
        )
        ntp_mean = statistics.mean(per_cfg_times["ntp"])
        ntp_act_mean = statistics.mean(per_cfg_times["ntp_active_lm_head"])
        b1_alloc = max(per_cfg_peak_alloc["jepa_packed"])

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

        for cfg in BENCH_CONFIGS:
            ts = per_cfg_times[cfg]
            m_t = statistics.mean(ts)
            s_t = statistics.stdev(ts) if len(ts) > 1 else 0.0
            eff_toks = eff_tokens_ntp if cfg.startswith("ntp") else eff_tokens_jepa
            timing_summary[cfg] = {
                "n_updates": len(ts),
                "mean_s": round(m_t, 5),
                "std_s": round(s_t, 5),
                "cv_pct": round(100.0 * s_t / m_t, 4) if m_t > 0 else 0.0,
                "min_s": round(min(ts), 5),
                "max_s": round(max(ts), 5),
                "ratio_vs_ntp_512": round(m_t / ntp_mean, 4),
                "ratio_vs_ntp_active": round(m_t / ntp_act_mean, 4),
                "change_vs_b1_pct": round(100.0 * (m_t - b1_mean) / b1_mean, 3),
                "speedup_vs_b1_x": round(b1_mean / m_t, 4),
                "projected_252_updates_min": round(m_t * 252.0 / 60.0, 2),
                "effective_tokens_per_s": round(eff_toks / m_t, 1),
            }
            memory_summary[cfg] = {
                "peak_allocated_gib": round(max(per_cfg_peak_alloc[cfg]), 4),
                "peak_reserved_gib": round(max(per_cfg_peak_res[cfg]), 4),
                "saved_vs_b1_allocated_gib": round(
                    b1_alloc - max(per_cfg_peak_alloc[cfg]), 4
                ),
            }

        def eval_candidate(
            cname: str, passed_gate: bool, fair_ntp_key: str
        ) -> dict[str, Any]:
            m_c = timing_summary[cname]["mean_s"]
            s_c = timing_summary[cname]["std_s"]
            red_pct = 100.0 * (b1_mean - m_c) / b1_mean
            comb_std = (b1_std**2 + s_c**2) ** 0.5
            margin_sigma = (b1_mean - m_c) / comb_std if comb_std > 0 else 999.0
            mem_ok = memory_summary[cname]["peak_allocated_gib"] <= b1_alloc + 0.5
            promoted = (
                passed_gate
                and (red_pct >= PROMOTION_MIN_SPEEDUP_PCT)
                and (margin_sigma >= 3.0)
                and mem_ok
            )
            return {
                "candidate": cname,
                "correctness_passed": passed_gate,
                "time_reduction_vs_b1_pct": round(red_pct, 3),
                "speedup_vs_b1_x": round(b1_mean / m_c, 4),
                "margin_in_combined_std": round(margin_sigma, 2),
                "memory_saved_vs_b1_gib": memory_summary[cname][
                    "saved_vs_b1_allocated_gib"
                ],
                "fair_ntp_baseline": fair_ntp_key,
                "fair_jepa_to_ntp_ratio": round(
                    m_c / timing_summary[fair_ntp_key]["mean_s"], 4
                ),
                "baseline_b1_to_ntp_ratio": round(b1_mean / ntp_mean, 4),
                "compile_cost_s": 0.0,
                "promoted_to_full_train": promoted,
            }

        cand_h2a_dec = eval_candidate(
            "jepa_packed_h2a_aux_hidden_only", gate2["h2a_pass"], "ntp"
        )
        cand_h2b_dec = eval_candidate(
            "jepa_packed_h2b_active_lm_head", gate2["h2b_pass"], "ntp_active_lm_head"
        )
        promotion = {
            "h2a_aux_hidden_only": cand_h2a_dec,
            "h2b_active_lm_head": cand_h2b_dec,
            "best_promoted_candidate": (
                "jepa_packed_h2b_active_lm_head"
                if cand_h2b_dec["promoted_to_full_train"]
                else (
                    "jepa_packed_h2a_aux_hidden_only"
                    if cand_h2a_dec["promoted_to_full_train"]
                    else None
                )
            ),
            "promoted_to_full_train": bool(
                cand_h2a_dec["promoted_to_full_train"]
                or cand_h2b_dec["promoted_to_full_train"]
            ),
        }
    else:
        print(
            "\n[HALT] Correctness gate FAILED — skipping speed benchmark.", flush=True
        )
        promotion = {
            "promoted_to_full_train": False,
            "best_promoted_candidate": None,
            "reason": "Correctness gate failed pre-registered tolerances.",
        }

    total_wall_s = time.perf_counter() - t_script_start
    payload = {
        "stage": "Part B-2 (Stage 3a) — H2a & H2b Correctness Gate & Alternating Benchmark",
        "mode": "smoke_cpu" if args.smoke_cpu else "formal_a100",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_info": collect_run_info(),
        "settings": vars(args),
        "gpu_time_ledger": {
            "model_load_s": round(model_load_s, 3),
            "dataset_prep_s": round(dataset_prep_s, 3),
            "gate1_structural_s": round(gate1_s, 3),
            "gate2_numerical_s": round(gate2_s, 3),
            "gate3_benchmark_s": round(gate3_s, 3),
            "total_wall_s": round(total_wall_s, 3),
            "total_gpu_hours": round(total_wall_s / 3600.0, 4)
            if device.type == "cuda"
            else 0.0,
        },
        "gate1_structural": gate1,
        "gate2_numerical": gate2,
        "gate3_unprofiled_timing": timing_summary,
        "gate3_memory_footprint_gib": memory_summary,
        "gate3_alternating_block_log": block_log,
        "promotion_decision": promotion,
    }

    fname = (
        "part_b2_h2_smoke_cpu.json"
        if args.smoke_cpu
        else "part_b2_h2_a100_gate_results.json"
    )
    out_path = out_dir / fname
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Done] Wrote {out_path} | Promotion: {json.dumps(promotion)}", flush=True)


if __name__ == "__main__":
    main()
