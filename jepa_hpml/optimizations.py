"""Semantics-preserving targeted optimizations (H2a & H2b) for LLM-JEPA and NTP.

Both optimizations keep the exact ``[2B, S]`` (or ``[B, S]`` for NTP) Transformer
backbone tensor shapes unchanged — preserving bit-identical backbone hidden states
and zero cuBLAS/CUTLASS kernel-selection drift across all 16 Llama layers — while
eliminating two dominant bottlenecks identified in Part B-1:

  1. Host/GPU synchronization bottleneck (44,432 ``cudaStreamSynchronize`` calls/update):
     Replaced upstream Python ``_last_token_index`` + per-row mask loop with a
     fully vectorized GPU 4D block-causal mask builder (``build_packed_tail_trimmed_inputs(..., trim_tail=False)``).

  2. Redundant 128K-vocab ``lm_head`` GEMM + FP32 upcast + ``CrossEntropyLoss``:
     - **H2a (``aux_hidden_only`` — JEPA-specific)**:
       Calls ``model.model(...)`` directly (avoiding ``output_hidden_states=True``
       17-layer tuple retention), computes ``lm_head`` + ``ForCausalLMLoss`` ONLY
       on the main NTP rows ``hidden[:B]``, and extracts JEPA embeddings from
       ``hidden[B:]``. Auxiliary ``Text | Code`` rows have ``labels == -100``
       everywhere and never contribute to ``lm_loss``.
     - **H2b (``active_lm_head`` — JEPA + fair-comparison NTP)**:
       Further filters out ``shift_labels == -100`` positions on the main NTP rows
       before ``lm_head``, running the 128K projection and FP32 cross-entropy ONLY
       on the ~14% active supervised positions.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import fixed_cross_entropy

from jepa_hpml.tail_trim import (
    build_ntp_tail_trimmed_inputs,
    build_packed_tail_trimmed_inputs,
)


def compute_active_lm_loss(
    model: torch.nn.Module,
    main_hidden: torch.Tensor,
    main_labels: torch.Tensor,
    num_items_in_batch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact CausalLM cross-entropy by projecting ONLY ``shift_labels != -100`` tokens."""
    shift_labels = F.pad(main_labels, (0, 1), value=-100)[:, 1:]
    valid_mask = shift_labels != -100
    active_labels = shift_labels[valid_mask]
    if active_labels.numel() == 0:
        return main_hidden.sum() * 0.0
    active_hidden = main_hidden[valid_mask]
    active_logits = model.lm_head(active_hidden).float()
    return fixed_cross_entropy(
        active_logits,
        active_labels.to(active_logits.device),
        num_items_in_batch=num_items_in_batch,
        ignore_index=-100,
    )


def forward_ntp_active_lm_head(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    num_items_in_batch: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fair-comparison NTP forward that skips ``lm_head`` on ``-100`` padding/prompt positions."""
    backbone_out = model.model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        use_cache=False,
    )
    last_hidden = backbone_out.last_hidden_state
    lm_loss = compute_active_lm_loss(
        model,
        last_hidden,
        inputs["labels"],
        num_items_in_batch=num_items_in_batch,
    )
    return lm_loss, last_hidden


def forward_ntp_h1_h2b(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    *,
    align_to: int = 16,
    num_items_in_batch: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Fair-comparison NTP combining H1 micro-batch tail trimming + H2b active ``lm_head``."""
    trimmed, s_trim = build_ntp_tail_trimmed_inputs(inputs, align_to=align_to)
    lm_loss, last_hidden = forward_ntp_active_lm_head(
        model,
        trimmed,
        num_items_in_batch=num_items_in_batch,
    )
    return lm_loss, last_hidden, s_trim


def forward_jepa_packed_h2(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    last_token: int = -2,
    lbd: float = 1.0,
    gamma: float = 1.0,
    active_lm_head_only: bool = False,
    trim_tail: bool = False,
    align_to: int = 16,
    mask_dtype: Optional[torch.dtype] = None,
) -> dict[str, Any]:
    """Forward pass for H2a (``active_lm_head_only=False``), H2b (``True``), or H1+H2b (``trim_tail=True``).

    Returns dict with ``total_loss``, ``lm_loss``, ``jepa_loss``, ``last_hidden``,
    ``user_embedding``, ``assistant_embedding``, and ``s_trim``.
    """
    if mask_dtype is None:
        mask_dtype = next(model.parameters()).dtype

    bsz = batch["input_ids"].shape[0]
    llm_inputs, idx_u, idx_a, s_trim = build_packed_tail_trimmed_inputs(
        batch,
        last_token=last_token,
        align_to=align_to,
        mask_dtype=mask_dtype,
        trim_tail=trim_tail,
        vectorized_mask=True,
    )

    # Single backbone pass on exact [2B, S] packed tensor (no 17-layer hidden_states tuple!)
    backbone_out = model.model(
        input_ids=llm_inputs["input_ids"],
        attention_mask=llm_inputs["attention_mask"],
        use_cache=False,
    )
    last_hidden = backbone_out.last_hidden_state  # [2B, S, H]
    main_hidden = last_hidden[:bsz]
    aux_hidden = last_hidden[bsz : bsz * 2]
    main_labels = llm_inputs["labels"][:bsz]

    if active_lm_head_only:
        lm_loss = compute_active_lm_loss(model, main_hidden, main_labels)
    else:
        main_logits = model.lm_head(main_hidden)
        lm_loss = model.loss_function(
            logits=main_logits,
            labels=main_labels,
            vocab_size=model.config.vocab_size,
        )

    row_idx = torch.arange(bsz, device=last_hidden.device)
    user_emb = aux_hidden[row_idx, idx_u, :]
    asst_emb = aux_hidden[row_idx, idx_a, :]
    jepa_loss = 1.0 - torch.mean(F.cosine_similarity(user_emb, asst_emb, dim=-1))
    total_loss = gamma * lm_loss + lbd * jepa_loss

    return {
        "total_loss": total_loss,
        "lm_loss": lm_loss,
        "jepa_loss": jepa_loss,
        "last_hidden": last_hidden,
        "user_embedding": user_emb,
        "assistant_embedding": asst_emb,
        "s_trim": s_trim,
    }
