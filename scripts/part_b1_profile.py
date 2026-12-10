"""Part B-1 single-session A100 profiling & unprofiled cost decomposition suite.

Measures all three LLM-JEPA training layouts in a single GPU session under
identical hardware/thermal state, initial weights, and real NL-RX-SYNTH batches:
  - ``ntp``:         Standard NTP reference ([B, 512], B=4, grad_accum=32)
  - ``jepa_3seq``:   Official 3-sequence JEPA B0 ([3B, 512] = [12, 512])
  - ``jepa_packed``: Official 2-sequence packed JEPA B1 ([2B, 512] = [8, 512],
                     with minimal BF16 additive-mask dtype cast)

Strictly separates:
  1. Unprofiled end-to-end full-update timing (32 micro-steps + grad clip +
     AdamW step) across >= 3 alternating blocks (canceling thermal/clock drift),
     with deep-cloned batches per step (avoiding upstream's in-place mutation).
  2. Short-window PyTorch Profiler runs with fine-grained ``record_function``
     scopes to attribute CUDA kernel & CPU host time across:
       - Attention SDPA kernel vs. Q/K/V/O projections (fwd, recompute, bwd)
       - MLP projections & activation (fwd, recompute, bwd)
       - 128K-vocab ``lm_head`` & NTP CrossEntropyLoss (fwd + bwd)
       - JEPA cosine similarity loss
       - Embedding & RMSNorm / RoPE
       - Mask & packing construction + host-device transfers + CUDA sync stalls
       - AdamW optimizer step & gradient norm clipping
  3. Dataset-wide & batch-exact effective token length statistics, dual MFU
     (padded vs. non-padded FLOPs, both 6N algorithmic MFU and recompute-aware
     HFU), SDPA backend & GQA ``repeat_kv`` dispatch verification, peak memory
     footprint, and an explicit GPU wall-clock ledger.

Local CPU smoke test (verifies all logic, trace export, and JSON schema):
    .venv/bin/python scripts/part_b1_profile.py --smoke-cpu

Formal single-session NYU A100 run:
    python scripts/part_b1_profile.py --out-dir results/part_b1
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gzip
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    LlamaConfig,
    LlamaForCausalLM,
)
from transformers.integrations import sdpa_attention

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa_hpml.env import collect_run_info  # noqa: E402
from jepa_hpml.upstream import DATASETS_DIR, import_upstream  # noqa: E402

A100_BF16_PEAK_TFLOPS = 312.0
LAYOUT_ORDER = ["ntp", "jepa_3seq", "jepa_packed"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument(
        "--train-file",
        default=str(DATASETS_DIR / "synth_train.jsonl"),
        help="Path to NL-RX-SYNTH training JSONL.",
    )
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=82)
    p.add_argument("--predictors", type=int, default=1)
    p.add_argument("--lbd", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--last-token", type=int, default=-2)
    p.add_argument(
        "--num-blocks",
        type=int,
        default=4,
        help="Number of alternating Latin-square timing blocks (>= 3).",
    )
    p.add_argument(
        "--updates-per-block",
        type=int,
        default=2,
        help="Full optimizer updates timed per layout inside each block.",
    )
    p.add_argument(
        "--warmup-updates",
        type=int,
        default=1,
        help="Untimed full optimizer updates run before timing each block.",
    )
    p.add_argument(
        "--profile-micro-steps",
        type=int,
        default=8,
        help="Micro-steps captured inside PyTorch Profiler attribution window (followed by optimizer step).",
    )
    p.add_argument(
        "--trace-micro-steps",
        type=int,
        default=4,
        help="Micro-steps + optimizer step exported to Chrome trace (.json.gz) to keep trace size compact.",
    )
    p.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "results" / "part_b1"),
        help="Directory for JSON results and Chrome traces.",
    )
    p.add_argument(
        "--fixed-date",
        default="03 Dec 2026",
        help="Pin Llama-3.2 chat_template Today Date string (pass empty string '' to keep dynamic strftime_now).",
    )
    p.add_argument(
        "--smoke-cpu",
        action="store_true",
        help="Run a fast local CPU smoke test using a tiny random Llama config and local char/word tokenizer.",
    )
    p.add_argument(
        "--allow-non-a100",
        action="store_true",
        help="Allow running on a non-A100 CUDA GPU (e.g. L4/5090) for development.",
    )
    return p.parse_args()


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def query_gpu_telemetry() -> dict[str, Any] | None:
    if not torch.cuda.is_available():
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        first = out.splitlines()[0]
        parts = [x.strip() for x in first.split(",")]
        return {
            "gpu_name": parts[0],
            "temp_c": float(parts[1]),
            "power_w": float(parts[2]),
            "sm_clock_mhz": float(parts[3]),
            "mem_clock_mhz": float(parts[4]),
            "gpu_util_pct": float(parts[5]),
        }
    except Exception:
        return None


class MinimalSmokeTokenizer:
    """Deterministic right-padded ASCII/token tokenizer for offline CPU smoke tests."""

    padding_side = "right"
    pad_token = "<|eot_id|>"
    eos_token = "<|eot_id|>"
    pad_token_id = 2
    eos_token_id = 2

    def __init__(self, vocab_size: int = 4096):
        self.vocab_size = vocab_size
        self.special_tokens = [
            "<|begin_of_text|>",
            "<|start_header_id|>",
            "<|eot_id|>",
            "<|end_header_id|>",
            "<|predictor_1|>",
            "<|perception|>",
        ]
        self.vocab = {tok: i for i, tok in enumerate(self.special_tokens)}

    def __len__(self) -> int:
        return self.vocab_size

    def add_special_tokens(self, mapping: dict) -> int:
        added = 0
        for tok in mapping.get("additional_special_tokens", []):
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab)
                added += 1
        return added

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ):
        chunks = ["<|begin_of_text|>"]
        for m in messages:
            chunks.append(
                f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>"
            )
        if add_generation_prompt:
            chunks.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        text = "".join(chunks)
        return self.encode(text, add_special_tokens=False) if tokenize else text

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = [0] if add_special_tokens else []
        i = 0
        n = len(text)
        while i < n:
            matched_special = False
            if text[i] == "<":
                for sp, idx in self.vocab.items():
                    if text.startswith(sp, i):
                        ids.append(idx)
                        i += len(sp)
                        matched_special = True
                        break
            if not matched_special:
                ids.append(32 + (ord(text[i]) % (self.vocab_size - 64)))
                i += 1
        return ids

    def decode(self, ids: int | list[int], skip_special_tokens: bool = False) -> str:
        if isinstance(ids, int):
            ids = [ids]
        inv = {v: k for k, v in self.vocab.items()}
        out = []
        for idx in ids:
            if idx in inv:
                if not skip_special_tokens:
                    out.append(inv[idx])
            else:
                out.append(chr(max(32, min(126, idx - 32))))
        return "".join(out)

    def __call__(
        self,
        text: str,
        truncation: bool = True,
        max_length: int = 512,
        padding: str | bool = False,
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
    ) -> dict[str, Any]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if truncation and len(ids) > max_length:
            ids = ids[:max_length]
        attn = [1] * len(ids)
        if padding == "max_length" and len(ids) < max_length:
            pad_n = max_length - len(ids)
            ids = ids + [self.pad_token_id] * pad_n
            attn = attn + [0] * pad_n
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.tensor([attn], dtype=torch.long),
            }
        return {"input_ids": ids, "attention_mask": attn}

    def pad(
        self,
        encoded_inputs: list[dict[str, Any]],
        return_tensors: str | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        keys = encoded_inputs[0].keys()
        out: dict[str, Any] = {}
        for k in keys:
            vals = [ex[k] for ex in encoded_inputs]
            out[k] = (
                torch.tensor(vals, dtype=torch.long) if return_tensors == "pt" else vals
            )
        return out


def build_model_and_tokenizer(
    args: argparse.Namespace,
    finetune_mod: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[LlamaForCausalLM, Any]:
    """Load either the official Llama-3.2-1B-Instruct or the tiny CPU smoke model."""
    if args.smoke_cpu:
        torch.manual_seed(args.seed)
        tokenizer = MinimalSmokeTokenizer(vocab_size=2048)
        cfg = LlamaConfig(
            vocab_size=len(tokenizer),
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=args.max_length,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=False,
            _attn_implementation="sdpa",
        )
        model = LlamaForCausalLM(cfg).to(device=device, dtype=dtype)
        model.gradient_checkpointing_enable()
        model.train()
        return model, tokenizer

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model_id = args.model
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    except OSError:
        if model_id == "meta-llama/Llama-3.2-1B-Instruct":
            print(
                "[info] Gated meta-llama repo unavailable without HF_TOKEN; "
                "using ungated mirror unsloth/Llama-3.2-1B-Instruct with official right-padding & eos pad_token.",
                flush=True,
            )
            model_id = "unsloth/Llama-3.2-1B-Instruct"
            tokenizer = AutoTokenizer.from_pretrained(model_id)
        else:
            raise

    # Enforce official Llama-3.2-1B-Instruct right-padding & eos pad_token convention
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token

    fixed_date = getattr(args, "fixed_date", "03 Dec 2026")
    chat_tpl = getattr(tokenizer, "chat_template", None)
    if fixed_date and isinstance(chat_tpl, str):
        needle = 'strftime_now("%d %b %Y")'
        assert needle in chat_tpl, "chat template 里找不到日期语句"
        tokenizer.chat_template = chat_tpl.replace(needle, f'"{fixed_date}"')
        rendered_check = tokenizer.apply_chat_template(
            [{"role": "user", "content": "hi"}], tokenize=False
        )
        assert f"Today Date: {fixed_date}" in rendered_check, "固定日期未生效"
        print(f"[info] Pinned chat_template Today Date to: {fixed_date!r}", flush=True)

    special_tokens = [
        "<|predictor_1|>",
        "<|predictor_2|>",
        "<|predictor_3|>",
        "<|predictor_4|>",
        "<|predictor_5|>",
        "<|predictor_6|>",
        "<|predictor_7|>",
        "<|predictor_8|>",
        "<|predictor_9|>",
        "<|predictor_10|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<|perception|>",
    ]
    new_tokens = [tok for tok in special_tokens if tok not in tokenizer.vocab]
    if new_tokens:
        tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})

    model = LlamaForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        use_cache=False,
        attn_implementation="sdpa",
    ).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    if new_tokens:
        model.resize_token_embeddings(len(tokenizer))
    model.gradient_checkpointing_enable()
    model.train()
    return model, tokenizer


def prepare_synth_dataset_and_stats(
    args: argparse.Namespace, finetune_mod: Any, tokenizer: Any
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    """Tokenize NL-RX-SYNTH with upstream's exact pipeline and compute length stats."""
    limit_examples = 128 if args.smoke_cpu else None
    src_path = Path(args.train_file)
    if limit_examples is not None:
        tmp_path = Path("/tmp/part_b1_smoke_synth_train.jsonl")
        lines = src_path.read_text().splitlines()[:limit_examples]
        tmp_path.write_text("\n".join(lines) + "\n")
        data_file = str(tmp_path)
    else:
        data_file = str(src_path)

    ds = finetune_mod.load_and_prepare_dataset(
        data_file,
        tokenizer,
        args.model,
        max_length=args.max_length,
        predictors=args.predictors,
        regular=False,
        debug=0,
    )

    # Summarize effective non-padding lengths across the dataset
    main_lens = [int(sum(x)) for x in ds["attention_mask"]]
    user_lens = [int(sum(x)) for x in ds["attention_mask_user"]]
    asst_lens = [int(sum(x)) for x in ds["attention_mask_assistant"]]
    # Note: upstream RepresentationTrainer._last_token_index uses len(unpad) + last_token + 1
    # for build_with_additive_mask segment lengths! Let's measure both true attention_mask sum
    # AND upstream's packed active length (length_user + length_assistant).
    packed_active_lens = [
        (u + args.last_token + 1) + (a + args.last_token + 1)
        for u, a in zip(user_lens, asst_lens)
    ]
    packed_raw_sum_lens = [u + a for u, a in zip(user_lens, asst_lens)]

    def dist_summary(vals: list[int], seq_cap: int) -> dict[str, Any]:
        s = sorted(vals)
        n = len(s)
        mean_v = sum(s) / n
        return {
            "count": n,
            "min": s[0],
            "p25": s[int(0.25 * (n - 1))],
            "p50": s[int(0.50 * (n - 1))],
            "p90": s[int(0.90 * (n - 1))],
            "p95": s[int(0.95 * (n - 1))],
            "p99": s[int(0.99 * (n - 1))],
            "max": s[-1],
            "mean": round(mean_v, 2),
            "padded_length": seq_cap,
            "effective_fraction_pct": round(100.0 * mean_v / seq_cap, 2),
            "padding_waste_pct": round(100.0 * (1.0 - mean_v / seq_cap), 2),
        }

    # Build deterministic shuffled micro-batches matching seed=82
    g = torch.Generator()
    g.manual_seed(args.seed)
    perm = torch.randperm(len(ds), generator=g).tolist()

    # Upstream uses DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False, pad_to_multiple_of=None
    )

    needed_updates = max(
        args.warmup_updates + args.updates_per_block,
        2,
    )
    needed_micro_batches = needed_updates * args.grad_accum
    micro_batches: list[dict[str, torch.Tensor]] = []
    bs = args.batch_size
    total_avail = len(perm) // bs
    for mb_idx in range(needed_micro_batches):
        slot = mb_idx % total_avail
        idxs = perm[slot * bs : (slot + 1) * bs]
        features = [ds[i] for i in idxs]
        collated = collator(features)
        batch = {k: v.long() for k, v in collated.items()}
        micro_batches.append(batch)

    dataset_stats = {
        "dataset_examples_analyzed": len(ds),
        "max_length": args.max_length,
        "main_ntp_view": dist_summary(main_lens, args.max_length),
        "user_text_view": dist_summary(user_lens, args.max_length),
        "assistant_code_view": dist_summary(asst_lens, args.max_length),
        "packed_aux_active_mask_span": dist_summary(
            packed_active_lens, args.max_length
        ),
        "packed_aux_raw_nonpad_sum": dist_summary(packed_raw_sum_lens, args.max_length),
    }
    return micro_batches, dataset_stats


def clone_batch_to_device(
    cpu_batch: dict[str, torch.Tensor], device: torch.device, layout: str
) -> dict[str, torch.Tensor]:
    """Deep-copy CPU micro-batch to target device so in-place packing never mutates source."""
    if layout == "ntp":
        keys = ("input_ids", "labels", "attention_mask")
    else:
        keys = tuple(cpu_batch.keys())
    return {k: cpu_batch[k].clone().to(device, non_blocking=False) for k in keys}


def upstream_last_token_index(
    input_ids: torch.Tensor, attention_mask: torch.Tensor, last_token_offset: int
) -> torch.Tensor:
    """Exact reproduction of ``RepresentationTrainer._last_token_index``."""
    index: list[int] = []
    for i in range(input_ids.shape[0]):
        cnt = 0
        can_break = False
        for mask in attention_mask[i]:
            if mask != 0:
                can_break = True
            if mask == 0 and can_break:
                break
            cnt += 1
        index.append(cnt + last_token_offset)
    return torch.tensor(index, device=input_ids.device, dtype=torch.long)


def upstream_build_additive_mask_2d(k: int, dtype: torch.dtype) -> torch.Tensor:
    """Exact reproduction of ``RepresentationTrainer._build_additive_mask`` + minimal dtype fix."""
    mask = torch.zeros((k, k), dtype=dtype)
    mask[torch.triu(torch.ones((k, k), dtype=torch.bool), diagonal=1)] = -torch.inf
    return mask


def run_micro_step(
    model: LlamaForCausalLM,
    batch_gpu: dict[str, torch.Tensor],
    layout: str,
    args: argparse.Namespace,
    model_dtype: torch.dtype,
    profile_scopes: bool = False,
) -> tuple[float, float]:
    """Execute one micro-step forward + backward matching upstream ``finetune.py``."""
    cm = record_function if profile_scopes else lambda _: contextlib.nullcontext()

    if layout == "ntp":
        with cm("partb::forward_total"):
            outputs = model(
                input_ids=batch_gpu["input_ids"],
                labels=batch_gpu["labels"],
                attention_mask=batch_gpu["attention_mask"],
            )
            loss = outputs.loss / args.grad_accum
        with cm("partb::backward_total"):
            loss.backward()
        return float(outputs.loss.detach().cpu()), 0.0

    first_dim = batch_gpu["input_ids"].shape[0]

    if layout == "jepa_3seq":
        with cm("partb::mask_and_pack"):
            index_user = upstream_last_token_index(
                batch_gpu["input_ids_user"],
                batch_gpu["attention_mask_user"],
                args.last_token,
            )
            index_assistant = upstream_last_token_index(
                batch_gpu["input_ids_assistant"],
                batch_gpu["attention_mask_assistant"],
                args.last_token,
            )
            llm_inputs = {
                "input_ids": torch.cat(
                    [
                        batch_gpu["input_ids"],
                        batch_gpu["input_ids_user"],
                        batch_gpu["input_ids_assistant"],
                    ],
                    dim=0,
                ),
                "labels": torch.cat(
                    [
                        batch_gpu["labels"],
                        batch_gpu["labels_user"],
                        batch_gpu["labels_assistant"],
                    ],
                    dim=0,
                ),
                "attention_mask": torch.cat(
                    [
                        batch_gpu["attention_mask"],
                        batch_gpu["attention_mask_user"],
                        batch_gpu["attention_mask_assistant"],
                    ],
                    dim=0,
                ),
            }
        with cm("partb::forward_total"):
            outputs = model(**llm_inputs, output_hidden_states=True)
            lm_loss = outputs.loss
            with cm("partb::jepa_cosine_loss"):
                last_h = outputs.hidden_states[-1]
                user_h = last_h[first_dim : first_dim * 2]
                asst_h = last_h[first_dim * 2 :]
                u_emb = user_h[range(first_dim), index_user, :]
                a_emb = asst_h[range(first_dim), index_assistant, :]
                jepa_loss = 1.0 - torch.mean(F.cosine_similarity(u_emb, a_emb, dim=-1))
                total_loss = (
                    args.gamma * lm_loss + args.lbd * jepa_loss
                ) / args.grad_accum
        with cm("partb::backward_total"):
            total_loss.backward()
        return float(lm_loss.detach().cpu()), float(jepa_loss.detach().cpu())

    if layout == "jepa_packed":
        with cm("partb::mask_and_pack"):
            seq_length = batch_gpu["input_ids"].shape[-1]
            device = batch_gpu["input_ids"].device
            # Minimal BF16 dtype fix on official additive mask
            mask = torch.full(
                (first_dim * 2, 1, seq_length, seq_length),
                -torch.inf,
                dtype=model_dtype,
                device=device,
            )
            last_tok = (
                upstream_last_token_index(
                    batch_gpu["input_ids"],
                    batch_gpu["labels"],
                    batch_gpu["attention_mask"],
                    args.last_token,
                )
                if False
                else None
            )
            # Exact call order matching RepresentationTrainer.build_with_additive_mask:
            last_tok = upstream_last_token_index(
                batch_gpu["input_ids"], batch_gpu["attention_mask"], args.last_token
            )
            last_tok_user = upstream_last_token_index(
                batch_gpu["input_ids_user"],
                batch_gpu["attention_mask_user"],
                args.last_token,
            )
            last_tok_asst = upstream_last_token_index(
                batch_gpu["input_ids_assistant"],
                batch_gpu["attention_mask_assistant"],
                args.last_token,
            )
            for i in range(first_dim):
                length = int(last_tok[i].item()) + 1
                length_u = int(last_tok_user[i].item()) + 1
                length_a = int(last_tok_asst[i].item()) + 1
                batch_gpu["input_ids_user"][i, length_u : length_u + length_a] = (
                    batch_gpu["input_ids_assistant"][i, :length_a]
                )
                batch_gpu["labels_user"][i, length_u : length_u + length_a] = batch_gpu[
                    "labels_assistant"
                ][i, :length_a]
                mask[i, :, 0:length, 0:length] = upstream_build_additive_mask_2d(
                    length, model_dtype
                )
                mask[i + first_dim, :, 0:length_u, 0:length_u] = (
                    upstream_build_additive_mask_2d(length_u, model_dtype)
                )
                mask[
                    i + first_dim,
                    :,
                    length_u : length_u + length_a,
                    length_u : length_u + length_a,
                ] = upstream_build_additive_mask_2d(length_a, model_dtype)
            index_user = last_tok_user
            index_assistant = last_tok_asst + last_tok_user + 1
            llm_inputs = {
                "input_ids": torch.cat(
                    [batch_gpu["input_ids"], batch_gpu["input_ids_user"]], dim=0
                ),
                "labels": torch.cat(
                    [batch_gpu["labels"], batch_gpu["labels_user"]], dim=0
                ),
                "attention_mask": mask,
            }
        with cm("partb::forward_total"):
            outputs = model(**llm_inputs, output_hidden_states=True)
            lm_loss = outputs.loss
            with cm("partb::jepa_cosine_loss"):
                last_h = outputs.hidden_states[-1]
                aux_h = last_h[first_dim : first_dim * 2]
                u_emb = aux_h[range(first_dim), index_user, :]
                a_emb = aux_h[range(first_dim), index_assistant, :]
                jepa_loss = 1.0 - torch.mean(F.cosine_similarity(u_emb, a_emb, dim=-1))
                total_loss = (
                    args.gamma * lm_loss + args.lbd * jepa_loss
                ) / args.grad_accum
        with cm("partb::backward_total"):
            total_loss.backward()
        return float(lm_loss.detach().cpu()), float(jepa_loss.detach().cpu())

    raise ValueError(f"Unknown layout: {layout}")


@contextlib.contextmanager
def install_SubmoduleProfilerHooks(model: LlamaForCausalLM):
    """Temporarily wrap Llama submodules & SDPA with ``record_function`` scopes.

    Tracks whether we are currently inside ``partb::backward_total`` so forward
    executions triggered during backward are cleanly tagged as ``recompute``!
    """
    state = {
        "in_backward": False,
        "repeat_kv_calls": 0,
        "gqa_native_calls": 0,
        "sdpa_calls": 0,
    }
    handles: list[Any] = []

    def wrap_module(mod: nn.Module, tag: str):
        orig_fwd = mod.forward

        def wrapped(*a, **kw):
            phase = "recompute" if state["in_backward"] else "fwd"
            with record_function(f"mod::{tag}::{phase}"):
                return orig_fwd(*a, **kw)

        mod.forward = wrapped
        handles.append((mod, orig_fwd))

    wrap_module(model.model.embed_tokens, "embed_tokens")
    wrap_module(model.model.norm, "final_rmsnorm")
    wrap_module(model.lm_head, "lm_head")

    orig_loss_fn = model.loss_function

    def wrapped_loss_fn(*a, **kw):
        with record_function("mod::ntp_cross_entropy::fwd"):
            return orig_loss_fn(*a, **kw)

    model.loss_function = wrapped_loss_fn

    for layer in model.model.layers:
        wrap_module(layer.input_layernorm, "rmsnorm")
        wrap_module(layer.post_attention_layernorm, "rmsnorm")
        wrap_module(layer.self_attn.q_proj, "attn_qkv_proj")
        wrap_module(layer.self_attn.k_proj, "attn_qkv_proj")
        wrap_module(layer.self_attn.v_proj, "attn_qkv_proj")
        wrap_module(layer.self_attn.o_proj, "attn_o_proj")
        wrap_module(layer.mlp, "mlp_block")

    orig_sdpa_fwd = sdpa_attention.sdpa_attention_forward

    def wrapped_sdpa_fwd(module, query, key, value, attention_mask, *a, **kw):
        phase = "recompute" if state["in_backward"] else "fwd"
        state["sdpa_calls"] += 1
        if hasattr(module, "num_key_value_groups"):
            if not sdpa_attention.use_gqa_in_sdpa(attention_mask, key):
                state["repeat_kv_calls"] += 2  # key + value
            else:
                state["gqa_native_calls"] += 1
        with record_function(f"mod::attn_sdpa::{phase}"):
            return orig_sdpa_fwd(module, query, key, value, attention_mask, *a, **kw)

    sdpa_attention.sdpa_attention_forward = wrapped_sdpa_fwd
    # Also update ALL_ATTENTION_FUNCTIONS["sdpa"] which LlamaAttention looks up!
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    orig_all_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    ALL_ATTENTION_FUNCTIONS["sdpa"] = wrapped_sdpa_fwd

    try:
        yield state
    finally:
        for mod, orig_fwd in handles:
            mod.forward = orig_fwd
        model.loss_function = orig_loss_fn
        sdpa_attention.sdpa_attention_forward = orig_sdpa_fwd
        ALL_ATTENTION_FUNCTIONS["sdpa"] = orig_all_sdpa


def compute_analytical_flops_per_update(
    model: LlamaForCausalLM,
    micro_batches: list[dict[str, torch.Tensor]],
    layout: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Exact closed-form FLOP accounting for padded vs. effective non-padding tokens.

    Formulas (standard 2 FLOPs per multiply-add):
      Let d = hidden_size, d_kv = num_kv_heads * head_dim, d_ff = intermediate_size,
          L = num_hidden_layers, V = vocab_size.
      Per token (1 forward pass):
        - Linear projections in 1 layer:
            F_lin_layer = 2*d*d (q) + 2*2*d*d_kv (k,v) + 2*d*d (o) + 3*2*d*d_ff (gate,up,down)
        - Attention score + value aggregation for sequence of length S (causal):
            F_attn_seq(S, causal=True) = 4 * n_q * (S*(S+1)/2) * d_head  (or 4 * n_q * S^2 * d_head if full dense tensor)
            Wait: Flash/MemEfficient SDPA over a materialized [S, S] additive mask evaluates non-masked blocks,
            while standard Transformer MFU convention counts 4 * n_q * S_seq^2 * d_head (or causal 2 * n_q * S_seq^2 * d_head).
            We use standard PaLM/Megatron causal attention FLOPs: 2 * 2 * n_q * (S_active_pairs) * d_head = 4 * d * S_active_pairs!
        - Output head (1 forward pass, NOT recomputed under gradient checkpointing):
            F_head_tok = 2 * d * V

      Multipliers for 1 training step:
        - Algorithmic 6N MFU (no recompute credit): 3x * (Backbone + Head)
        - Executed Hardware FLOPs HFU (with activation checkpointing on L layers):
            4x * Backbone + 3x * Head
    """
    cfg = model.config
    d = cfg.hidden_size
    n_q = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    d_head = d // n_q
    d_kv = n_kv * d_head
    d_ff = cfg.intermediate_size
    L = cfg.num_hidden_layers
    V = cfg.vocab_size
    S_pad = args.max_length

    f_qkv_o_per_tok = 4 * d * d + 4 * d * d_kv
    f_mlp_per_tok = 6 * d * d_ff
    f_lin_all_layers_per_tok = L * (f_qkv_o_per_tok + f_mlp_per_tok)
    f_head_per_tok = 2 * d * V

    # Measure exact token counts over one full update (first grad_accum micro-batches)
    sample_mbs = micro_batches[: args.grad_accum]
    padded_tokens = 0
    effective_tokens = 0
    padded_attn_pairs = 0
    effective_attn_pairs = 0

    seq_mult = {"ntp": 1, "jepa_3seq": 3, "jepa_packed": 2}[layout]
    for mb in sample_mbs:
        bsz = mb["input_ids"].shape[0]
        padded_tokens += bsz * seq_mult * S_pad
        # Causal pairs in padded S_pad
        padded_attn_pairs += bsz * seq_mult * (S_pad * (S_pad + 1) // 2)

        for i in range(bsz):
            l_main = int(mb["attention_mask"][i].sum().item())
            l_u = int(mb["attention_mask_user"][i].sum().item())
            l_a = int(mb["attention_mask_assistant"][i].sum().item())
            if layout == "ntp":
                effective_tokens += l_main
                effective_attn_pairs += l_main * (l_main + 1) // 2
            elif layout == "jepa_3seq":
                effective_tokens += l_main + l_u + l_a
                effective_attn_pairs += (
                    l_main * (l_main + 1) // 2
                    + l_u * (l_u + 1) // 2
                    + l_a * (l_a + 1) // 2
                )
            elif layout == "jepa_packed":
                # Active span in build_with_additive_mask:
                act_main = l_main + args.last_token + 1
                act_u = l_u + args.last_token + 1
                act_a = l_a + args.last_token + 1
                effective_tokens += l_main + (act_u + act_a)
                effective_attn_pairs += (
                    act_main * (act_main + 1) // 2
                    + act_u * (act_u + 1) // 2
                    + act_a * (act_a + 1) // 2
                )

    def calc_totals(n_tok: int, n_pairs: int) -> dict[str, float]:
        fwd_backbone_lin = n_tok * f_lin_all_layers_per_tok
        fwd_backbone_attn = L * 4 * d * n_pairs
        fwd_backbone = fwd_backbone_lin + fwd_backbone_attn
        fwd_head = n_tok * f_head_per_tok
        alg_6n = 3.0 * (fwd_backbone + fwd_head)
        hw_exec = 4.0 * fwd_backbone + 3.0 * fwd_head
        return {
            "fwd_backbone_linear_tflops": fwd_backbone_lin / 1e12,
            "fwd_backbone_attn_tflops": fwd_backbone_attn / 1e12,
            "fwd_lm_head_tflops": fwd_head / 1e12,
            "fwd_lm_head_share_of_total_fwd_pct": round(
                100.0 * fwd_head / (fwd_backbone + fwd_head), 2
            ),
            "fwd_attn_share_of_total_fwd_pct": round(
                100.0 * fwd_backbone_attn / (fwd_backbone + fwd_head), 2
            ),
            "train_6n_tflops": alg_6n / 1e12,
            "train_hfu_with_recompute_tflops": hw_exec / 1e12,
        }

    return {
        "padded_tokens_per_update": padded_tokens,
        "effective_tokens_per_update": effective_tokens,
        "effective_token_ratio_pct": round(100.0 * effective_tokens / padded_tokens, 2),
        "padded_flops": calc_totals(padded_tokens, padded_attn_pairs),
        "effective_flops": calc_totals(effective_tokens, effective_attn_pairs),
    }


def extract_profiler_breakdown(
    prof: Any,
    hook_state: dict[str, Any],
    profiled_micro_steps: int,
    grad_accum: int,
    device: torch.device,
) -> dict[str, Any]:
    """Parse PyTorch Profiler events into clean operator & module breakdowns."""
    scale_to_full_update = grad_accum / profiled_micro_steps
    key_avgs = prof.key_averages()

    # 1. Detect SDPA CUDA kernel backend actually dispatched
    sdpa_kernels: dict[str, dict[str, Any]] = {}
    sync_time_us = 0.0
    sync_calls = 0
    h2d_time_us = 0.0
    total_profiler_flops = 0

    kernel_categories: dict[str, float] = defaultdict(float)
    top_ops: list[dict[str, Any]] = []

    use_cuda_time = device.type == "cuda"

    def dev_total_us(ev: Any) -> float:
        if use_cuda_time:
            val = getattr(ev, "device_time_total", None)
            if val is None:
                val = getattr(ev, "cuda_time_total", 0.0)
            return float(val)
        return float(ev.cpu_time_total)

    def self_dev_us(ev: Any) -> float:
        if use_cuda_time:
            val = getattr(ev, "self_device_time_total", None)
            if val is None:
                val = getattr(ev, "self_cuda_time_total", 0.0)
            return float(val)
        return float(ev.self_cpu_time_total)

    mod_scopes_dev_us: dict[str, float] = {}
    mod_scopes_cpu_us: dict[str, float] = {}
    checkpoint_bwd_total_us = 0.0

    for ev in key_avgs:
        name = ev.key
        if getattr(ev, "flops", 0) and ev.flops > 0:
            total_profiler_flops += int(ev.flops)

        if name == "CheckpointFunctionBackward":
            checkpoint_bwd_total_us += dev_total_us(ev)

        if name.startswith("mod::") or name.startswith("partb::"):
            mod_scopes_dev_us[name] = dev_total_us(ev)
            mod_scopes_cpu_us[name] = float(ev.cpu_time_total)
            continue

        # SDPA backend detection
        low = name.lower()
        if "scaled_dot_product" in low or "fmha" in low or "flash_attn" in low:
            sdpa_kernels[name] = {
                "calls": int(ev.count),
                "device_time_ms": round(dev_total_us(ev) / 1000.0, 3),
                "cpu_time_ms": round(float(ev.cpu_time_total) / 1000.0, 3),
            }

        if "synchronize" in low or "_local_scalar_dense" in low or "item" in low:
            sync_time_us += float(ev.cpu_time_total)
            sync_calls += int(ev.count)

        if "to" in low or "copy_" in low or "memcpy" in low:
            h2d_time_us += self_dev_us(ev)

        s_us = self_dev_us(ev)
        if s_us > 0:
            if "scaled_dot_product" in low or "fmha" in low or "flash" in low:
                kernel_categories["attention_sdpa_kernel"] += s_us
            elif any(
                k in low for k in ("mm", "gemm", "linear", "addmm", "bmm", "matmul")
            ):
                kernel_categories["gemm_linear_projections_mlp_head"] += s_us
            elif any(
                k in low
                for k in ("adam", "foreach", "lerp", " norm", "linalg_vector_norm")
            ):
                kernel_categories["optimizer_and_grad_clip_kernels"] += s_us
            elif any(
                k in low for k in ("nll_loss", "log_softmax", "cross_entropy", "cosine")
            ):
                kernel_categories["loss_kernels"] += s_us
            elif any(
                k in low
                for k in ("silu", "mul", "add", "pow", "rsqrt", "LayerNorm", "rms")
            ):
                kernel_categories["pointwise_norm_activation_rope"] += s_us
            elif any(
                k in low for k in ("copy", "cat", "slice", "index", "fill", "triu")
            ):
                kernel_categories["data_movement_mask_indexing_cat"] += s_us
            else:
                kernel_categories["other_kernels"] += s_us

        top_ops.append(
            {
                "op": name,
                "calls": int(ev.count),
                "self_device_ms": round(s_us / 1000.0, 3),
                "total_device_ms": round(dev_total_us(ev) / 1000.0, 3),
                "self_cpu_ms": round(float(ev.self_cpu_time_total) / 1000.0, 3),
            }
        )

    top_ops.sort(key=lambda x: (x["self_device_ms"], x["self_cpu_ms"]), reverse=True)

    # Determine primary SDPA backend label
    sdpa_keys_str = " ".join(sdpa_kernels.keys()).lower()
    if "_for_cpu" in sdpa_keys_str:
        dispatched_backend = "cpu_flash_attention"
    elif "flash" in sdpa_keys_str:
        dispatched_backend = "flash_attention"
    elif "efficient" in sdpa_keys_str or "fmha" in sdpa_keys_str:
        dispatched_backend = "memory_efficient_attention"
    elif "cudnn" in sdpa_keys_str:
        dispatched_backend = "cudnn_attention"
    elif "math" in sdpa_keys_str or hook_state["sdpa_calls"] > 0:
        dispatched_backend = "math_sdpa"
    else:
        dispatched_backend = "unknown"

    # Extrapolate scoped module breakdown to 1 full update (32 micro-steps + 1 optimizer step)
    def scaled_ms(
        scope_key: str, table: dict[str, float], is_opt: bool = False
    ) -> float:
        raw_ms = table.get(scope_key, 0.0) / 1000.0
        return round(raw_ms if is_opt else raw_ms * scale_to_full_update, 3)

    scoped_full_update_ms = {
        "batch_h2d_ms": scaled_ms("partb::batch_h2d", mod_scopes_dev_us),
        "mask_and_pack_device_ms": scaled_ms("partb::mask_and_pack", mod_scopes_dev_us),
        "mask_and_pack_cpu_ms": scaled_ms("partb::mask_and_pack", mod_scopes_cpu_us),
        "forward_total_device_ms": scaled_ms("partb::forward_total", mod_scopes_dev_us),
        "backward_total_device_ms": scaled_ms(
            "partb::backward_total", mod_scopes_dev_us
        ),
        "checkpoint_layers_bwd_incl_recompute_ms": round(
            (checkpoint_bwd_total_us / 1000.0) * scale_to_full_update, 3
        ),
        "lm_head_and_losses_bwd_ms": round(
            max(
                0.0,
                scaled_ms("partb::backward_total", mod_scopes_dev_us)
                - (checkpoint_bwd_total_us / 1000.0) * scale_to_full_update,
            ),
            3,
        ),
        "optimizer_step_device_ms": scaled_ms(
            "partb::optimizer_step", mod_scopes_dev_us, is_opt=True
        ),
        "optimizer_step_cpu_ms": scaled_ms(
            "partb::optimizer_step", mod_scopes_cpu_us, is_opt=True
        ),
        # Fine-grained forward & recompute module scopes
        "attn_qkv_proj_fwd_ms": scaled_ms("mod::attn_qkv_proj::fwd", mod_scopes_dev_us),
        "attn_qkv_proj_recompute_ms": scaled_ms(
            "mod::attn_qkv_proj::recompute", mod_scopes_dev_us
        ),
        "attn_sdpa_fwd_ms": scaled_ms("mod::attn_sdpa::fwd", mod_scopes_dev_us),
        "attn_sdpa_recompute_ms": scaled_ms(
            "mod::attn_sdpa::recompute", mod_scopes_dev_us
        ),
        "attn_o_proj_fwd_ms": scaled_ms("mod::attn_o_proj::fwd", mod_scopes_dev_us),
        "attn_o_proj_recompute_ms": scaled_ms(
            "mod::attn_o_proj::recompute", mod_scopes_dev_us
        ),
        "mlp_fwd_ms": scaled_ms("mod::mlp_block::fwd", mod_scopes_dev_us),
        "mlp_recompute_ms": scaled_ms("mod::mlp_block::recompute", mod_scopes_dev_us),
        "rmsnorm_fwd_ms": scaled_ms("mod::rmsnorm::fwd", mod_scopes_dev_us)
        + scaled_ms("mod::final_rmsnorm::fwd", mod_scopes_dev_us),
        "rmsnorm_recompute_ms": scaled_ms("mod::rmsnorm::recompute", mod_scopes_dev_us),
        "embed_tokens_fwd_ms": scaled_ms("mod::embed_tokens::fwd", mod_scopes_dev_us),
        "lm_head_fwd_ms": scaled_ms("mod::lm_head::fwd", mod_scopes_dev_us),
        "ntp_cross_entropy_fwd_ms": scaled_ms(
            "mod::ntp_cross_entropy::fwd", mod_scopes_dev_us
        ),
        "jepa_cosine_loss_fwd_ms": scaled_ms(
            "partb::jepa_cosine_loss", mod_scopes_dev_us
        ),
    }

    # Derived high-level forward share percentages
    fwd_tot = max(1e-6, scoped_full_update_ms["forward_total_device_ms"])
    attn_fwd_all = (
        scoped_full_update_ms["attn_qkv_proj_fwd_ms"]
        + scoped_full_update_ms["attn_sdpa_fwd_ms"]
        + scoped_full_update_ms["attn_o_proj_fwd_ms"]
    )
    head_and_loss_fwd = (
        scoped_full_update_ms["lm_head_fwd_ms"]
        + scoped_full_update_ms["ntp_cross_entropy_fwd_ms"]
        + scoped_full_update_ms["jepa_cosine_loss_fwd_ms"]
    )
    scoped_full_update_ms["forward_component_shares_pct"] = {
        "attention_sdpa_only_pct": round(
            100.0 * scoped_full_update_ms["attn_sdpa_fwd_ms"] / fwd_tot, 2
        ),
        "attention_with_qkv_o_proj_pct": round(100.0 * attn_fwd_all / fwd_tot, 2),
        "mlp_block_pct": round(
            100.0 * scoped_full_update_ms["mlp_fwd_ms"] / fwd_tot, 2
        ),
        "lm_head_only_pct": round(
            100.0 * scoped_full_update_ms["lm_head_fwd_ms"] / fwd_tot, 2
        ),
        "lm_head_plus_losses_pct": round(100.0 * head_and_loss_fwd / fwd_tot, 2),
        "embed_and_rmsnorm_pct": round(
            100.0
            * (
                scoped_full_update_ms["embed_tokens_fwd_ms"]
                + scoped_full_update_ms["rmsnorm_fwd_ms"]
            )
            / fwd_tot,
            2,
        ),
    }

    total_self_dev_us = max(1.0, sum(kernel_categories.values()))
    kernel_breakdown_pct = {
        k: round(100.0 * v / total_self_dev_us, 2)
        for k, v in sorted(
            kernel_categories.items(), key=lambda kv: kv[1], reverse=True
        )
    }
    kernel_breakdown_scaled_ms = {
        k: round((v / 1000.0) * scale_to_full_update, 3)
        for k, v in sorted(
            kernel_categories.items(), key=lambda kv: kv[1], reverse=True
        )
    }

    return {
        "profiled_micro_steps": profiled_micro_steps,
        "extrapolation_scale_to_32_micro_steps": scale_to_full_update,
        "sdpa_dispatched_backend": dispatched_backend,
        "sdpa_kernels_observed": sdpa_kernels,
        "gqa_path": {
            "sdpa_forward_invocations": hook_state["sdpa_calls"],
            "repeat_kv_invocations": hook_state["repeat_kv_calls"],
            "native_enable_gqa_invocations": hook_state["gqa_native_calls"],
            "uses_repeat_kv_expansion": hook_state["repeat_kv_calls"] > 0,
        },
        "cuda_sync_and_scalar_Copy": {
            "profiled_window_calls": sync_calls,
            "estimated_calls_per_full_update": int(
                round(sync_calls * scale_to_full_update)
            ),
            "estimated_cpu_sync_ms_per_full_update": round(
                (sync_time_us / 1000.0) * scale_to_full_update, 3
            ),
        },
        "scoped_full_update_estimates_ms": scoped_full_update_ms,
        "self_device_kernel_category_pct": kernel_breakdown_pct,
        "self_device_kernel_category_scaled_ms": kernel_breakdown_scaled_ms,
        "profiler_reported_flops_scaled_tflops": round(
            (total_profiler_flops * scale_to_full_update) / 1e12, 4
        ),
        "top_20_operators": top_ops[:20],
    }


def main() -> None:
    t_script_start = time.perf_counter()
    args = parse_args()
    out_dir = Path(args.out_dir)
    traces_dir = out_dir / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_cpu:
        device = torch.device("cpu")
        model_dtype = torch.float32
        if not torch.cuda.is_available():
            torch.cuda.current_device = lambda: 0  # Allow upstream print guards on CPU
        args.grad_accum = 4
        args.num_blocks = 3
        args.updates_per_block = 1
        args.warmup_updates = 1
        args.profile_micro_steps = 4
        args.trace_micro_steps = 2
    else:
        assert torch.cuda.is_available(), "CUDA GPU required unless --smoke-cpu is set."
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
        if not args.allow_non_a100:
            assert "A100" in gpu_name, f"Expected NVIDIA A100 GPU, got {gpu_name!r}"
        assert torch.cuda.is_bf16_supported(), "Native BF16 support required."
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model_dtype = torch.bfloat16

    assert args.num_blocks >= 3, "At least 3 alternating blocks required by protocol."

    ledger: dict[str, float] = {}
    t0 = time.perf_counter()
    finetune_mod = import_upstream("finetune")
    model, tokenizer = build_model_and_tokenizer(
        args, finetune_mod, device, model_dtype
    )
    sync_device(device)
    ledger["model_load_s"] = round(time.perf_counter() - t0, 3)

    weights_alloc_gib = (
        round(torch.cuda.memory_allocated(device) / (1024**3), 4)
        if device.type == "cuda"
        else 0.0
    )

    t0 = time.perf_counter()
    micro_batches, dataset_stats = prepare_synth_dataset_and_stats(
        args, finetune_mod, tokenizer
    )
    ledger["dataset_prep_s"] = round(time.perf_counter() - t0, 3)

    # Snapshot initial model weights on CPU so every layout/block starts from identical weights
    init_state_cpu = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }

    def reset_model_and_optimizer() -> torch.optim.Optimizer:
        model.load_state_dict(init_state_cpu)
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Precompute analytical FLOPs for each layout
    flops_by_layout = {
        lay: compute_analytical_flops_per_update(model, micro_batches, lay, args)
        for lay in LAYOUT_ORDER
    }

    # =========================================================================
    # Phase 1: Unprofiled Alternating-Block Timing + Exact Peak Memory
    # =========================================================================
    print("\n[Phase 1] Running unprofiled alternating-block full-update timing...")
    t_phase1 = time.perf_counter()

    # Latin-square cyclic schedules across blocks to cancel order & thermal drift
    block_schedules = [
        LAYOUT_ORDER[b % len(LAYOUT_ORDER) :] + LAYOUT_ORDER[: b % len(LAYOUT_ORDER)]
        for b in range(args.num_blocks)
    ]

    unprofiled_times: dict[str, list[float]] = {lay: [] for lay in LAYOUT_ORDER}
    block_records: list[dict[str, Any]] = []
    memory_by_layout: dict[str, dict[str, float]] = {}
    sample_losses: dict[str, dict[str, float]] = {}

    for b_idx, sched in enumerate(block_schedules):
        for lay in sched:
            opt = reset_model_and_optimizer()
            mb_cursor = 0

            # Warmup updates (initializes AdamW state buffers on update 0)
            for _ in range(args.warmup_updates):
                for _ in range(args.grad_accum):
                    bgpu = clone_batch_to_device(micro_batches[mb_cursor], device, lay)
                    mb_cursor += 1
                    lm_l, jepa_l = run_micro_step(
                        model, bgpu, lay, args, model_dtype, profile_scopes=False
                    )
                    del bgpu
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            sync_device(device)

            # Record steady-state memory right after warmup (weights + initialized AdamW states)
            if device.type == "cuda":
                steady_alloc_gib = torch.cuda.memory_allocated(device) / (1024**3)
                torch.cuda.reset_peak_memory_stats(device)
            else:
                steady_alloc_gib = 0.0

            # Timed full optimizer updates (Profiler STRICTLY OFF)
            for u_idx in range(args.updates_per_block):
                sync_device(device)
                t_u0 = time.perf_counter()
                last_lm, last_jepa = 0.0, 0.0
                for _ in range(args.grad_accum):
                    bgpu = clone_batch_to_device(micro_batches[mb_cursor], device, lay)
                    mb_cursor += 1
                    last_lm, last_jepa = run_micro_step(
                        model, bgpu, lay, args, model_dtype, profile_scopes=False
                    )
                    del bgpu
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sync_device(device)
                dt = time.perf_counter() - t_u0

                unprofiled_times[lay].append(dt)
                sample_losses[lay] = {
                    "lm_loss": round(last_lm, 5),
                    "jepa_loss": round(last_jepa, 5),
                }
                telem = query_gpu_telemetry()
                block_records.append(
                    {
                        "block": b_idx,
                        "layout": lay,
                        "update_in_block": u_idx,
                        "step_s": round(dt, 4),
                        "telemetry": telem,
                    }
                )
                print(
                    f"  block={b_idx} layout={lay:12s} upd={u_idx} -> {dt:.4f}s "
                    f"(lm={last_lm:.4f}, jepa={last_jepa:.4f})",
                    flush=True,
                )

            if device.type == "cuda":
                peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**3)
                peak_res = torch.cuda.max_memory_reserved(device) / (1024**3)
                prev = memory_by_layout.get(lay)
                if prev is None or peak_alloc > prev["peak_allocated_gib"]:
                    memory_by_layout[lay] = {
                        "model_weights_gib": round(weights_alloc_gib, 4),
                        "weights_plus_adamw_states_gib": round(steady_alloc_gib, 4),
                        "peak_allocated_gib": round(peak_alloc, 4),
                        "peak_reserved_gib": round(peak_res, 4),
                        "peak_activation_and_grad_overhead_gib": round(
                            peak_alloc - steady_alloc_gib, 4
                        ),
                    }
            else:
                memory_by_layout[lay] = {
                    "model_weights_gib": 0.0,
                    "weights_plus_adamw_states_gib": 0.0,
                    "peak_allocated_gib": 0.0,
                    "peak_reserved_gib": 0.0,
                    "peak_activation_and_grad_overhead_gib": 0.0,
                }

            del opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

    ledger["phase1_unprofiled_timing_s"] = round(time.perf_counter() - t_phase1, 3)

    # Summarize unprofiled speeds, throughput, and dual MFU
    ntp_mean_s = statistics.fmean(unprofiled_times["ntp"])
    b0_mean_s = statistics.fmean(unprofiled_times["jepa_3seq"])
    timing_summary: dict[str, Any] = {}

    for lay in LAYOUT_ORDER:
        ts = unprofiled_times[lay]
        mean_s = statistics.fmean(ts)
        std_s = statistics.stdev(ts) if len(ts) > 1 else 0.0
        sorted_ts = sorted(ts)
        med_s = statistics.median(sorted_ts)
        iqr_s = (
            sorted_ts[int(0.75 * (len(sorted_ts) - 1))]
            - sorted_ts[int(0.25 * (len(sorted_ts) - 1))]
        )
        fl = flops_by_layout[lay]
        pad_tok = fl["padded_tokens_per_update"]
        eff_tok = fl["effective_tokens_per_update"]

        pad_6n_tflops_s = fl["padded_flops"]["train_6n_tflops"] / mean_s
        eff_6n_tflops_s = fl["effective_flops"]["train_6n_tflops"] / mean_s
        pad_hfu_tflops_s = (
            fl["padded_flops"]["train_hfu_with_recompute_tflops"] / mean_s
        )
        eff_hfu_tflops_s = (
            fl["effective_flops"]["train_hfu_with_recompute_tflops"] / mean_s
        )

        timing_summary[lay] = {
            "n_timed_updates": len(ts),
            "all_step_s": [round(x, 4) for x in ts],
            "mean_step_s": round(mean_s, 4),
            "std_step_s": round(std_s, 4),
            "cv_pct": round(100.0 * std_s / mean_s, 2),
            "median_step_s": round(med_s, 4),
            "iqr_step_s": round(iqr_s, 4),
            "min_step_s": round(min(ts), 4),
            "max_step_s": round(max(ts), 4),
            "ratio_vs_ntp": round(mean_s / ntp_mean_s, 4),
            "ratio_vs_jepa_3seq": round(mean_s / b0_mean_s, 4),
            "extrapolated_252_updates_min": round(mean_s * 252.0 / 60.0, 2),
            "examples_per_s": round((args.batch_size * args.grad_accum) / mean_s, 2),
            "padded_tokens_per_s": round(pad_tok / mean_s, 1),
            "effective_tokens_per_s": round(eff_tok / mean_s, 1),
            "achieved_tflops_per_s": {
                "alg_6n_padded": round(pad_6n_tflops_s, 2),
                "alg_6n_effective": round(eff_6n_tflops_s, 2),
                "hw_recompute_padded": round(pad_hfu_tflops_s, 2),
                "hw_recompute_effective": round(eff_hfu_tflops_s, 2),
            },
            "a100_312tflops_utilization_pct": (
                {
                    "mfu_6n_padded_pct": round(
                        100.0 * pad_6n_tflops_s / A100_BF16_PEAK_TFLOPS, 2
                    ),
                    "mfu_6n_effective_pct": round(
                        100.0 * eff_6n_tflops_s / A100_BF16_PEAK_TFLOPS, 2
                    ),
                    "hfu_recompute_padded_pct": round(
                        100.0 * pad_hfu_tflops_s / A100_BF16_PEAK_TFLOPS, 2
                    ),
                    "hfu_recompute_effective_pct": round(
                        100.0 * eff_hfu_tflops_s / A100_BF16_PEAK_TFLOPS, 2
                    ),
                }
                if not args.smoke_cpu
                else None
            ),
            "sample_losses": sample_losses[lay],
        }

    # =========================================================================
    # Phase 2: Short-Window PyTorch Profiler Operator Attribution & Chrome Trace
    # =========================================================================
    print(
        "\n[Phase 2] Running short-window PyTorch Profiler attribution & trace export..."
    )
    t_phase2 = time.perf_counter()
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    profiler_summary: dict[str, Any] = {}
    trace_files: dict[str, str] = {}

    for lay in LAYOUT_ORDER:
        opt = reset_model_and_optimizer()
        # 2 micro-steps warmup to populate AdamW states cleanly
        for w_idx in range(2):
            bgpu = clone_batch_to_device(micro_batches[w_idx], device, lay)
            run_micro_step(model, bgpu, lay, args, model_dtype, profile_scopes=False)
            del bgpu
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sync_device(device)

        # 2a. Attribution run (with_flops=True, record_shapes=True, submodule scopes)
        with install_SubmoduleProfilerHooks(model) as hook_state:
            # Hook backward flag around loss.backward()
            orig_backward = torch.Tensor.backward

            def tracked_backward(self_t, *ba, **bkw):
                hook_state["in_backward"] = True
                try:
                    return orig_backward(self_t, *ba, **bkw)
                finally:
                    hook_state["in_backward"] = False

            torch.Tensor.backward = tracked_backward
            try:
                with profile(
                    activities=activities,
                    record_shapes=True,
                    with_flops=True,
                ) as prof:
                    for m_idx in range(args.profile_micro_steps):
                        with record_function("partb::batch_h2d"):
                            bgpu = clone_batch_to_device(
                                micro_batches[m_idx], device, lay
                            )
                        run_micro_step(
                            model, bgpu, lay, args, model_dtype, profile_scopes=True
                        )
                        del bgpu
                    with record_function("partb::optimizer_step"):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                    sync_device(device)
            finally:
                torch.Tensor.backward = orig_backward

        profiler_summary[lay] = extract_profiler_breakdown(
            prof, hook_state, args.profile_micro_steps, args.grad_accum, device
        )

        # 2b. Compact Chrome trace export (.json.gz)
        trace_path = traces_dir / f"trace_{lay}.json.gz"
        with install_SubmoduleProfilerHooks(model) as trace_hook_state:
            orig_backward = torch.Tensor.backward

            def tracked_backward_tr(self_t, *ba, **bkw):
                trace_hook_state["in_backward"] = True
                try:
                    return orig_backward(self_t, *ba, **bkw)
                finally:
                    trace_hook_state["in_backward"] = False

            torch.Tensor.backward = tracked_backward_tr
            try:
                with profile(activities=activities, record_shapes=False) as trace_prof:
                    for m_idx in range(args.trace_micro_steps):
                        with record_function("partb::batch_h2d"):
                            bgpu = clone_batch_to_device(
                                micro_batches[m_idx], device, lay
                            )
                        run_micro_step(
                            model, bgpu, lay, args, model_dtype, profile_scopes=True
                        )
                        del bgpu
                    with record_function("partb::optimizer_step"):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                    sync_device(device)
            finally:
                torch.Tensor.backward = orig_backward

        raw_trace_json = traces_dir / f"_tmp_trace_{lay}.json"
        trace_prof.export_chrome_trace(str(raw_trace_json))
        with (
            open(raw_trace_json, "rb") as f_in,
            gzip.open(trace_path, "wb", compresslevel=6) as f_out,
        ):
            f_out.writelines(f_in)
        raw_trace_json.unlink(missing_ok=True)
        trace_files[lay] = (
            str(trace_path.relative_to(REPO_ROOT))
            if trace_path.is_relative_to(REPO_ROOT)
            else str(trace_path)
        )
        print(
            f"  profiled {lay:12s}: SDPA={profiler_summary[lay]['sdpa_dispatched_backend']}, "
            f"repeat_kv={profiler_summary[lay]['gqa_path']['repeat_kv_invocations']}, "
            f"trace={trace_path.name} ({trace_path.stat().st_size / 1024:.1f} KiB)",
            flush=True,
        )
        del opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ledger["phase2_profiler_and_traces_s"] = round(time.perf_counter() - t_phase2, 3)
    ledger["total_wall_s"] = round(time.perf_counter() - t_script_start, 3)
    ledger["total_gpu_hours"] = round(
        (ledger["total_wall_s"] / 3600.0) if device.type == "cuda" else 0.0, 4
    )

    # Evaluate H1 vs H2 vs H3 hypothesis ranking from measured B1 data
    b1_prof = profiler_summary["jepa_packed"]
    b1_fl = flops_by_layout["jepa_packed"]
    b1_scopes = b1_prof["scoped_full_update_estimates_ms"]
    hypothesis_diagnosis = {
        "H1_padding_waste": {
            "packed_effective_token_ratio_pct": b1_fl["effective_token_ratio_pct"],
            "packed_aux_max_active_len": dataset_stats["packed_aux_active_mask_span"][
                "max"
            ],
            "packed_aux_mean_active_len": dataset_stats["packed_aux_active_mask_span"][
                "mean"
            ],
            "gemm_linear_share_of_device_time_pct": b1_prof[
                "self_device_kernel_category_pct"
            ].get("gemm_linear_projections_mlp_head", 0.0),
        },
        "H2_auxiliary_view_lm_head_logits": {
            "lm_head_plus_losses_share_of_fwd_pct": b1_scopes[
                "forward_component_shares_pct"
            ]["lm_head_plus_losses_pct"],
            "lm_head_only_share_of_fwd_pct": b1_scopes["forward_component_shares_pct"][
                "lm_head_only_pct"
            ],
            "analytical_lm_head_fwd_share_pct": b1_fl["padded_flops"][
                "fwd_lm_head_share_of_total_fwd_pct"
            ],
        },
        "H3_attention_and_mask_construction": {
            "sdpa_kernel_share_of_device_time_pct": b1_prof[
                "self_device_kernel_category_pct"
            ].get("attention_sdpa_kernel", 0.0),
            "mask_and_pack_cpu_ms_per_update": b1_scopes["mask_and_pack_cpu_ms"],
            "mask_and_pack_share_of_unprofiled_step_pct": round(
                100.0
                * (b1_scopes["mask_and_pack_cpu_ms"] / 1000.0)
                / timing_summary["jepa_packed"]["mean_step_s"],
                2,
            ),
            "estimated_cuda_sync_calls_per_update": b1_prof[
                "cuda_sync_and_scalar_Copy"
            ]["estimated_calls_per_full_update"],
        },
    }

    report = {
        "stage": "Part B-1 Single-Session Profiling & Cost Decomposition",
        "mode": "smoke_cpu" if args.smoke_cpu else "formal_a100",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_info": collect_run_info(),
        "settings": vars(args),
        "gpu_time_ledger": ledger,
        "dataset_token_length_stats": dataset_stats,
        "analytical_flops_per_update": flops_by_layout,
        "unprofiled_timing": timing_summary,
        "alternating_block_log": block_records,
        "memory_footprint_gib": memory_by_layout,
        "profiler_attribution": profiler_summary,
        "hypothesis_diagnosis_b1": hypothesis_diagnosis,
        "chrome_traces": trace_files,
    }

    out_name = (
        "part_b1_smoke_cpu.json" if args.smoke_cpu else "part_b1_a100_results.json"
    )
    out_json = out_dir / out_name
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[Done] Wrote {out_json} (total wall time: {ledger['total_wall_s']:.2f}s)")


if __name__ == "__main__":
    main()
