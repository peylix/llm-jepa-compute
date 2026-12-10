"""Semantics-preserving micro-batch tail trimming (H1) for LLM-JEPA and NTP.

Eliminates trailing all-padding positions beyond the active maximum sequence
length of each micro-batch (rounded up to ``align_to``, default 16, to preserve
Tensor Core and CUTLASS ``seqaligned_sm80`` alignment), while keeping:
  - exact block-causal isolation between Text and Code views,
  - exact intra-segment causality and predictor token visibility,
  - exact ``position_ids`` and RoPE frequencies on all active positions,
  - exact CrossEntropyLoss (``ignore_index=-100``) and JEPA cosine loss
    normalization across micro-batches and gradient accumulation.

All functions avoid mutating caller input tensors in place.
"""

from __future__ import annotations

import torch


def compute_unpad_lengths(attention_mask: torch.Tensor) -> torch.Tensor:
    """Vectorized equivalent of upstream ``RepresentationTrainer._last_token_index`` unpad length.

    Matches upstream's exact ``can_break`` rule (stops at the first ``0`` that
    appears after at least one non-zero entry) with zero Python loops and zero
    per-token CUDA-to-CPU synchronizations.
    """
    nonzero = attention_mask != 0
    seen_nonzero = nonzero.cumsum(dim=-1) > 0
    trailing_zero = (attention_mask == 0) & seen_nonzero
    has_trailing = trailing_zero.any(dim=-1)
    first_trailing = trailing_zero.long().argmax(dim=-1)
    seq_len = attention_mask.shape[-1]
    return torch.where(
        has_trailing, first_trailing, torch.full_like(first_trailing, seq_len)
    )


def align_length(raw_len: int, max_length: int, align_to: int = 16) -> int:
    """Round ``raw_len`` up to a multiple of ``align_to``, clamped to ``[align_to, max_length]``."""
    if align_to <= 1:
        return min(max_length, max(1, raw_len))
    aligned = ((max(1, raw_len) + align_to - 1) // align_to) * align_to
    return min(max_length, aligned)


def build_ntp_tail_trimmed_inputs(
    inputs: dict[str, torch.Tensor], align_to: int = 16
) -> tuple[dict[str, torch.Tensor], int]:
    """Trim trailing all-padding columns from a standard NTP micro-batch."""
    seq_len = inputs["input_ids"].shape[-1]
    unpad_main = compute_unpad_lengths(inputs["attention_mask"])
    req_len = int(unpad_main.max().item())
    s_trim = align_length(req_len, seq_len, align_to=align_to)
    trimmed = {
        "input_ids": inputs["input_ids"][:, :s_trim].contiguous(),
        "labels": inputs["labels"][:, :s_trim].contiguous(),
        "attention_mask": inputs["attention_mask"][:, :s_trim].contiguous(),
    }
    return trimmed, s_trim


def build_packed_tail_trimmed_inputs(
    inputs: dict[str, torch.Tensor],
    last_token: int = -2,
    align_to: int = 16,
    mask_dtype: torch.dtype = torch.bfloat16,
    trim_tail: bool = True,
    vectorized_mask: bool = True,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, int]:
    """Build official two-sequence packed JEPA inputs with optional tail trimming.

    Returns ``(llm_inputs, index_user, index_assistant, s_trim)``.
    Does NOT mutate ``inputs`` in place.
    """
    bsz, seq_len = inputs["input_ids"].shape
    device = inputs["input_ids"].device

    unpad_main = compute_unpad_lengths(inputs["attention_mask"])
    unpad_user = compute_unpad_lengths(inputs["attention_mask_user"])
    unpad_asst = compute_unpad_lengths(inputs["attention_mask_assistant"])

    last_tok_main = unpad_main + last_token
    last_tok_user = unpad_user + last_token
    last_tok_asst = unpad_asst + last_token

    len_main = last_tok_main + 1
    len_user = last_tok_user + 1
    len_asst = last_tok_asst + 1

    if trim_tail:
        req_main = int(unpad_main.max().item())
        req_aux = int((len_user + len_asst).max().item())
        s_trim = align_length(max(req_main, req_aux), seq_len, align_to=align_to)
    else:
        s_trim = seq_len

    main_ids = inputs["input_ids"][:, :s_trim]
    main_labels = inputs["labels"][:, :s_trim]
    aux_ids = inputs["input_ids_user"][:, :s_trim].clone()
    aux_labels = inputs["labels_user"][:, :s_trim].clone()

    # Copy assistant segment right after user segment in auxiliary packed row
    lu_list = len_user.tolist()
    la_list = len_asst.tolist()
    for i in range(bsz):
        lu = lu_list[i]
        la = la_list[i]
        aux_ids[i, lu : lu + la] = inputs["input_ids_assistant"][i, :la]
        aux_labels[i, lu : lu + la] = inputs["labels_assistant"][i, :la]

    if vectorized_mask:
        pos = torch.arange(s_trim, device=device)
        q = pos.view(1, s_trim, 1)
        k = pos.view(1, 1, s_trim)

        lm_col = len_main.view(bsz, 1, 1)
        main_allow = (q < lm_col) & (k <= q)

        lu_col = len_user.view(bsz, 1, 1)
        la_end = (len_user + len_asst).view(bsz, 1, 1)
        aux_u_allow = (q < lu_col) & (k <= q)
        aux_a_allow = (q >= lu_col) & (q < la_end) & (k >= lu_col) & (k <= q)

        allow = torch.cat([main_allow, aux_u_allow | aux_a_allow], dim=0).unsqueeze(1)
        mask = torch.zeros(
            (bsz * 2, 1, s_trim, s_trim), dtype=mask_dtype, device=device
        )
        mask.masked_fill_(~allow, -torch.inf)
    else:
        mask = torch.full(
            (bsz * 2, 1, s_trim, s_trim), -torch.inf, dtype=mask_dtype, device=device
        )
        lm_list = len_main.tolist()
        for i in range(bsz):
            for row, start, seg_len in (
                (i, 0, lm_list[i]),
                (i + bsz, 0, lu_list[i]),
                (i + bsz, lu_list[i], la_list[i]),
            ):
                tri = torch.zeros((seg_len, seg_len), dtype=mask_dtype, device=device)
                tri[
                    torch.triu(
                        torch.ones((seg_len, seg_len), dtype=torch.bool, device=device),
                        diagonal=1,
                    )
                ] = -torch.inf
                mask[row, 0, start : start + seg_len, start : start + seg_len] = tri

    index_user = last_tok_user
    index_assistant = last_tok_asst + last_tok_user + 1

    llm_inputs = {
        "input_ids": torch.cat([main_ids, aux_ids], dim=0),
        "labels": torch.cat([main_labels, aux_labels], dim=0),
        "attention_mask": mask,
    }
    return llm_inputs, index_user, index_assistant, s_trim
