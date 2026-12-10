"""Part B-2 (Stage 3b) — Full 4-Epoch Training & 2,000-Example Evaluation for H1 Tail Trimming.

Trains either:
  - ``jepa_packed_tail_trim`` (B2_H1: official 2-seq packed JEPA + H1 tail trimming + vectorized mask)
  - ``ntp_tail_trim`` (M1_tail_trim: fair-comparison standard NTP + H1 tail trimming)

Matches Part A & upstream ``finetune.py`` / ``evaluate.py`` 1-to-1:
  - Model: Llama-3.2-1B-Instruct (BF16 full-parameter fine-tuning, gradient checkpointing ON, tf32=False)
  - Dataset: NL-RX-SYNTH (8,000 train / 2,000 test), seed=82, data_seed=82
  - Batch: micro_batch=4, grad_accum=32 (eff_batch=128), 4 epochs -> 252 optimizer updates
  - Optimizer / Schedule: HF Trainer defaults (AdamW, lr=2e-5, linear decay)
  - JEPA hyperparams: predictors=1, lbd=1.0, gamma=1.0, last_token=-2, jepa_ratio=-1.0
  - Timing: exact training wall-clock time EXCLUDING checkpoint writes (matching Part A "训练时间（扣保存）"),
    plus separate logging of model load, dataset prep, checkpoint save, and evaluation wall time.
  - Evaluation: exact upstream ``evaluate.py`` greedy generation (batch=1, do_sample=False,
    max_new_tokens=128, max_length=512), saving ``predictions.jsonl`` with identical schema to
    ``part-a-predictions/*/predictions.jsonl`` plus ``eval_metrics.json`` and ``run_summary.json``.

Local CPU smoke test:
    .venv/bin/python scripts/part_b2_full_train_eval.py --mode jepa_packed_tail_trim --smoke-cpu --out-dir /tmp/part_b2_full_smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import (
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from jepa_hpml.env import collect_run_info  # noqa: E402
from jepa_hpml.optimizations import (  # noqa: E402
    forward_jepa_packed_h2,
    forward_ntp_active_lm_head,
    forward_ntp_h1_h2b,
)
from jepa_hpml.tail_trim import (  # noqa: E402
    build_ntp_tail_trimmed_inputs,
    build_packed_tail_trimmed_inputs,
)
from jepa_hpml.upstream import DATASETS_DIR, import_upstream  # noqa: E402
from scripts.part_b1_profile import (  # noqa: E402
    build_model_and_tokenizer,
    query_gpu_telemetry,
    sync_device,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--mode",
        required=True,
        choices=[
            "ntp",
            "jepa_packed",
            "jepa_packed_h2a_aux_hidden_only",
            "jepa_packed_h2b_active_lm_head",
            "ntp_active_lm_head",
            "jepa_packed_tail_trim",
            "ntp_tail_trim",
            "jepa_packed_h1_h2b",
            "ntp_h1_h2b",
        ],
        help="Training configuration to run.",
    )
    p.add_argument("--model", default="unsloth/Llama-3.2-1B-Instruct")
    p.add_argument("--train-file", default=str(DATASETS_DIR / "synth_train.jsonl"))
    p.add_argument("--test-file", default=str(DATASETS_DIR / "synth_test.jsonl"))
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=32)
    p.add_argument("--num-epochs", type=float, default=4.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=82)
    p.add_argument("--predictors", type=int, default=1)
    p.add_argument("--lbd", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--last-token", type=int, default=-2)
    p.add_argument("--align-to", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument(
        "--max-eval-examples",
        type=int,
        default=0,
        help="0 = evaluate all test examples.",
    )
    p.add_argument(
        "--save-checkpoint",
        action="store_true",
        help="Save final model weights after training.",
    )
    p.add_argument(
        "--skip-eval", action="store_true", help="Skip test-set generation evaluation."
    )
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--fixed-date",
        default="03 Dec 2026",
        help="Pin Llama-3.2 chat_template Today Date string (pass '' to disable).",
    )
    p.add_argument(
        "--supervise-eot",
        action="store_true",
        help="Restore turn-ending <|eot_id|> labels masked out by DataCollatorForLanguageModeling (pad_token == eos_token).",
    )
    p.add_argument("--smoke-cpu", action="store_true")
    p.add_argument("--allow-non-a100", action="store_true")
    return p.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class EotSupervisedCollator:
    """Wrap DataCollatorForLanguageModeling so real non-padding tokens retain input_ids as labels."""

    def __init__(self, base: Any):
        self.base = base

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = self.base(features)
        batch["labels"] = torch.where(
            batch["attention_mask"] == 1,
            batch["input_ids"],
            torch.full_like(batch["labels"], -100),
        )
        return batch


def make_tail_trimmed_trainers(finetune_mod: Any):
    """Build Trainer subclasses without mutating ``upstream/``."""

    class UnoptimizedPackedJEPATrainer(finetune_mod.RepresentationTrainer):
        """Official upstream 2-seq packed JEPA with minimal BF16 4D mask dtype cast."""

        def __init__(self, *args, **kwargs):
            self.s_trim_history: list[int] = []
            super().__init__(*args, **kwargs)

        def build_with_additive_mask(self, inputs):
            llm_inputs, skip_jepa = super().build_with_additive_mask(inputs)
            model_dtype = next(self.model.parameters()).dtype
            llm_inputs["attention_mask"] = llm_inputs["attention_mask"].to(
                dtype=model_dtype
            )
            self.s_trim_history.append(int(inputs["input_ids"].shape[-1]))
            return llm_inputs, skip_jepa

    class UnoptimizedNTPTrainer(Trainer):
        """Official upstream --regular NTP Trainer with s_trim_history tracking."""

        def __init__(self, *args, **kwargs):
            self.s_trim_history: list[int] = []
            super().__init__(*args, **kwargs)

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            self.s_trim_history.append(int(inputs["input_ids"].shape[-1]))
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

    class TailTrimmedPackedJEPATrainer(finetune_mod.RepresentationTrainer):
        def __init__(self, *args, align_to: int = 16, **kwargs):
            self.align_to = align_to
            self.s_trim_history: list[int] = []
            super().__init__(*args, **kwargs)

        def build_with_additive_mask(self, inputs):
            model_dtype = next(self.model.parameters()).dtype
            llm_inputs, idx_u, idx_a, s_trim = build_packed_tail_trimmed_inputs(
                inputs,
                last_token=self.last_token,
                align_to=self.align_to,
                mask_dtype=model_dtype,
                trim_tail=True,
                vectorized_mask=True,
            )
            self._last_token_user = idx_u
            self._last_token_assistant = idx_a
            self.s_trim_history.append(int(s_trim))
            return llm_inputs, False

    class TailTrimmedNTPTrainer(Trainer):
        def __init__(self, *args, align_to: int = 16, **kwargs):
            self.align_to = align_to
            self.s_trim_history: list[int] = []
            super().__init__(*args, **kwargs)

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            trimmed, s_trim = build_ntp_tail_trimmed_inputs(
                inputs, align_to=self.align_to
            )
            self.s_trim_history.append(int(s_trim))
            return super().compute_loss(
                model,
                trimmed,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

    class H2PackedJEPATrainer(finetune_mod.RepresentationTrainer):
        def __init__(
            self,
            *args,
            active_lm_head_only: bool = False,
            trim_tail: bool = False,
            align_to: int = 16,
            **kwargs,
        ):
            self.active_lm_head_only = active_lm_head_only
            self.trim_tail = trim_tail
            self.align_to = align_to
            self.s_trim_history: list[int] = []
            super().__init__(*args, **kwargs)

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            model_dtype = next(self.model.parameters()).dtype
            res = forward_jepa_packed_h2(
                model,
                inputs,
                last_token=self.last_token,
                lbd=self.lbd,
                gamma=self.gamma,
                active_lm_head_only=self.active_lm_head_only,
                trim_tail=self.trim_tail,
                align_to=self.align_to,
                mask_dtype=model_dtype,
            )
            self.s_trim_history.append(int(res["s_trim"]))
            total_loss = res["total_loss"]
            return (total_loss, res) if return_outputs else total_loss

    class ActiveLMHeadNTPTrainer(Trainer):
        def __init__(
            self, *args, trim_tail: bool = False, align_to: int = 16, **kwargs
        ):
            self.trim_tail = trim_tail
            self.align_to = align_to
            self.s_trim_history: list[int] = []
            super().__init__(*args, **kwargs)

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            if self.trim_tail:
                lm_loss, last_h, s_trim = forward_ntp_h1_h2b(
                    model,
                    inputs,
                    align_to=self.align_to,
                    num_items_in_batch=num_items_in_batch,
                )
                self.s_trim_history.append(int(s_trim))
            else:
                lm_loss, last_h = forward_ntp_active_lm_head(
                    model, inputs, num_items_in_batch=num_items_in_batch
                )
                self.s_trim_history.append(int(inputs["input_ids"].shape[-1]))
            return (
                (lm_loss, {"last_hidden_state": last_h}) if return_outputs else lm_loss
            )

    return (
        UnoptimizedPackedJEPATrainer,
        UnoptimizedNTPTrainer,
        TailTrimmedPackedJEPATrainer,
        TailTrimmedNTPTrainer,
        H2PackedJEPATrainer,
        ActiveLMHeadNTPTrainer,
    )


def run_exact_upstream_eval(
    model: torch.nn.Module,
    tokenizer: Any,
    test_file: Path,
    out_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    """Exact reproduction of upstream ``evaluate.py`` greedy generation & scoring on SYNTH."""
    eval_mod = import_upstream("evaluate")

    # Re-enable KV cache and disable gradient checkpointing for greedy decoding
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    examples = []
    with test_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    if args.max_eval_examples and args.max_eval_examples > 0:
        examples = examples[: args.max_eval_examples]

    pred_jsonl_path = out_dir / "predictions.jsonl"
    pred_json_path = out_dir / "predictions.json"

    records: list[dict[str, Any]] = []
    correct_count = 0
    sync_device(device)
    t_eval_start = time.perf_counter()

    with pred_jsonl_path.open("w", encoding="utf-8") as fout:
        for idx, ex in enumerate(examples):
            messages = ex["messages"]
            target = messages[2]["content"]
            full_messages = eval_mod.get_messages(args.model, messages)
            prompt = eval_mod.format_conversation(
                full_messages, tokenizer, include_assistant=False, plain=False
            )

            t0 = time.perf_counter()
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_length,
                add_special_tokens=True,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    do_sample=False,
                    max_new_tokens=args.max_new_tokens,
                )
            gen_tokens = outputs[0][len(inputs["input_ids"][0]) :]
            prediction = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            if prediction.endswith("<|end|>"):
                prediction = prediction[:-7].strip()
            dt = time.perf_counter() - t0

            is_correct = bool(prediction == target)
            if is_correct:
                correct_count += 1
            rec = {
                "index": idx,
                "prediction": prediction,
                "target": target,
                "correct": is_correct,
                "seconds": dt,
            }
            records.append(rec)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if (idx + 1) % 200 == 0 or (idx + 1) == len(examples):
                elapsed = time.perf_counter() - t_eval_start
                print(
                    f"  [eval {args.mode}] {idx + 1}/{len(examples)} "
                    f"EM={correct_count}/{idx + 1} ({100.0 * correct_count / (idx + 1):.2f}%) "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

    sync_device(device)
    eval_wall_s = time.perf_counter() - t_eval_start

    with pred_json_path.open("w", encoding="utf-8") as fj:
        json.dump(records, fj, indent=2, ensure_ascii=False)

    exact_match = correct_count / max(1, len(records))
    eval_metrics = {
        "status": "EVAL_COMPLETE",
        "phase": "part_b2_full" if not args.smoke_cpu else "smoke_cpu",
        "mode": args.mode,
        "seed": args.seed,
        "examples": len(records),
        "correct": correct_count,
        "exact_match": round(exact_match, 6),
        "exact_match_pct": round(100.0 * exact_match, 4),
        "max_new_tokens": args.max_new_tokens,
        "max_prompt_length": args.max_length,
        "evaluation_batch": 1,
        "greedy": True,
        "eval_wall_s": round(eval_wall_s, 3),
        "test_sha256": sha256_file(test_file),
        "predictions_jsonl_sha256": sha256_file(pred_jsonl_path),
    }
    with (out_dir / "eval_metrics.json").open("w", encoding="utf-8") as fm:
        json.dump(eval_metrics, fm, indent=2)
    return eval_metrics


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_script_start = time.perf_counter()
    set_seed(args.seed)

    if args.smoke_cpu:
        device = torch.device("cpu")
        model_dtype = torch.float32
        args.grad_accum = 2
        args.num_epochs = 1.0
        args.max_new_tokens = 12
        args.max_eval_examples = 4
        # Make a tiny 16-example train file for fast smoke test
        smoke_train = out_dir / "_smoke_train.jsonl"
        with (
            open(args.train_file, "r", encoding="utf-8") as fin,
            smoke_train.open("w", encoding="utf-8") as fout,
        ):
            for i, line in enumerate(fin):
                if i >= 16:
                    break
                fout.write(line)
        args.train_file = str(smoke_train)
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

    print(
        f"=== Part B-2 Full Train & Eval | mode={args.mode} | model={args.model} | seed={args.seed} ===",
        flush=True,
    )

    # 1. Load model & tokenizer (enforces right-padding & eos pad_token)
    t_load0 = time.perf_counter()
    model, tokenizer = build_model_and_tokenizer(
        args, finetune_mod, device, model_dtype
    )
    sync_device(device)
    model_load_s = time.perf_counter() - t_load0

    # 2. Load & tokenize dataset using upstream loader
    t_data0 = time.perf_counter()
    is_regular = args.mode in (
        "ntp",
        "ntp_tail_trim",
        "ntp_active_lm_head",
        "ntp_h1_h2b",
    )
    train_dataset = finetune_mod.load_and_prepare_dataset(
        args.train_file,
        tokenizer,
        args.model,
        args.max_length,
        predictors=0 if is_regular else args.predictors,
        regular=is_regular,
        debug=0,
        train_all=False,
        plain=False,
        front_pred=False,
        reverse_pred=False,
        unmask_assistant_special_tokens=False,
    )
    dataset_prep_s = time.perf_counter() - t_data0
    print(
        f"Prepared train_dataset: {len(train_dataset)} examples in {dataset_prep_s:.2f}s",
        flush=True,
    )

    data_collator: Any = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=None,
    )
    if args.supervise_eot:
        data_collator = EotSupervisedCollator(data_collator)
        print("[info] Enabled EotSupervisedCollator (--supervise-eot).", flush=True)

    trainer_out_dir = out_dir / "trainer_work"
    training_args = TrainingArguments(
        output_dir=str(trainer_out_dir),
        overwrite_output_dir=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.num_epochs,
        eval_strategy="no",
        save_strategy="no",  # Exclude checkpoint I/O from training wall-clock time
        logging_steps=10 if not args.smoke_cpu else 1,
        fp16=False,
        bf16=(not args.smoke_cpu),
        gradient_checkpointing=True,
        dataloader_drop_last=True,
        dataloader_num_workers=0,
        ddp_find_unused_parameters=False,
        fsdp="",
        fsdp_config={},
        report_to="none",
        remove_unused_columns=False,
        tf32=False,
        seed=args.seed,
        data_seed=args.seed,
        use_cpu=args.smoke_cpu,
    )

    (
        UnoptimizedPackedJEPATrainer,
        UnoptimizedNTPTrainer,
        TailTrimmedPackedJEPATrainer,
        TailTrimmedNTPTrainer,
        H2PackedJEPATrainer,
        ActiveLMHeadNTPTrainer,
    ) = make_tail_trimmed_trainers(finetune_mod)
    if args.mode == "ntp":
        trainer = UnoptimizedNTPTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            data_collator=data_collator,
        )
    elif args.mode == "jepa_packed":
        trainer = UnoptimizedPackedJEPATrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            data_collator=data_collator,
            lbd=args.lbd,
            gamma=args.gamma,
            last_token=args.last_token,
            debug=0,
            additive_mask=True,
            jepa_l2=False,
            jepa_mse=False,
            infonce=False,
            jepa_ratio=-1.0,
        )
    elif args.mode == "ntp_tail_trim":
        trainer = TailTrimmedNTPTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            data_collator=data_collator,
            align_to=args.align_to,
        )
    elif args.mode in ("ntp_active_lm_head", "ntp_h1_h2b"):
        trainer = ActiveLMHeadNTPTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            data_collator=data_collator,
            trim_tail=(args.mode == "ntp_h1_h2b"),
            align_to=args.align_to,
        )
    elif args.mode in (
        "jepa_packed_h2a_aux_hidden_only",
        "jepa_packed_h2b_active_lm_head",
        "jepa_packed_h1_h2b",
    ):
        trainer = H2PackedJEPATrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            data_collator=data_collator,
            lbd=args.lbd,
            gamma=args.gamma,
            last_token=args.last_token,
            debug=0,
            additive_mask=True,
            jepa_l2=False,
            jepa_mse=False,
            infonce=False,
            jepa_ratio=-1.0,
            active_lm_head_only=(args.mode != "jepa_packed_h2a_aux_hidden_only"),
            trim_tail=(args.mode == "jepa_packed_h1_h2b"),
            align_to=args.align_to,
        )
    elif args.mode == "jepa_packed_tail_trim":
        trainer = TailTrimmedPackedJEPATrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            data_collator=data_collator,
            lbd=args.lbd,
            gamma=args.gamma,
            last_token=args.last_token,
            debug=0,
            additive_mask=True,
            jepa_l2=False,
            jepa_mse=False,
            infonce=False,
            jepa_ratio=-1.0,
            align_to=args.align_to,
        )
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    gpu_tel_before = query_gpu_telemetry()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    sync_device(device)

    t_train0 = time.perf_counter()
    train_output = trainer.train()
    sync_device(device)
    train_wall_no_save_s = time.perf_counter() - t_train0

    gpu_tel_after = query_gpu_telemetry()
    peak_alloc_gib = (
        float(torch.cuda.max_memory_allocated(device)) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    peak_res_gib = (
        float(torch.cuda.max_memory_reserved(device)) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )

    s_hist = trainer.s_trim_history
    s_stats = {
        "micro_steps": len(s_hist),
        "mean_s_trim": round(sum(s_hist) / max(1, len(s_hist)), 3),
        "min_s_trim": min(s_hist) if s_hist else 0,
        "max_s_trim": max(s_hist) if s_hist else 0,
    }
    print(
        f"\n[Train Complete] mode={args.mode} | updates={trainer.state.global_step} | "
        f"train_wall_no_save={train_wall_no_save_s:.2f}s ({train_wall_no_save_s / 60.0:.2f} min) | "
        f"peak_alloc={peak_alloc_gib:.2f} GiB | peak_res={peak_res_gib:.2f} GiB | "
        f"mean_s_trim={s_stats['mean_s_trim']}",
        flush=True,
    )

    # 3. Optional checkpoint save (timed separately)
    save_wall_s = 0.0
    if args.save_checkpoint:
        ckpt_dir = out_dir / f"checkpoint-{trainer.state.global_step}"
        t_save0 = time.perf_counter()
        trainer.save_model(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))
        sync_device(device)
        save_wall_s = time.perf_counter() - t_save0
        print(f"Saved checkpoint to {ckpt_dir} in {save_wall_s:.2f}s", flush=True)

    # 4. Full test-set evaluation
    eval_metrics = None
    if not args.skip_eval:
        print(f"\n[Eval Start] Evaluating on {args.test_file}...", flush=True)
        eval_metrics = run_exact_upstream_eval(
            model=model,
            tokenizer=tokenizer,
            test_file=Path(args.test_file),
            out_dir=out_dir,
            args=args,
            device=device,
        )
        print(
            f"[Eval Complete] mode={args.mode} | EM={eval_metrics['correct']}/{eval_metrics['examples']} "
            f"({eval_metrics['exact_match_pct']:.2f}%) | eval_wall={eval_metrics['eval_wall_s']:.1f}s",
            flush=True,
        )

    total_wall_s = time.perf_counter() - t_script_start
    summary = {
        "stage": "Part B-2 (Stage 3b) — Full 4-Epoch Validation & Fair-Comparison Eval",
        "mode": args.mode,
        "smoke_cpu": args.smoke_cpu,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_info": collect_run_info(),
        "settings": vars(args),
        "training": {
            "global_step": int(trainer.state.global_step),
            "epochs_completed": float(trainer.state.epoch or 0.0),
            "train_loss": float(train_output.training_loss),
            "train_wall_no_save_s": round(train_wall_no_save_s, 3),
            "train_wall_no_save_min": round(train_wall_no_save_s / 60.0, 4),
            "sec_per_update": round(
                train_wall_no_save_s / max(1, int(trainer.state.global_step)), 4
            ),
            "peak_allocated_gib": round(peak_alloc_gib, 4),
            "peak_reserved_gib": round(peak_res_gib, 4),
            "s_trim_stats": s_stats,
            "log_history": trainer.state.log_history,
        },
        "evaluation": eval_metrics,
        "gpu_telemetry": {
            "before_train": gpu_tel_before,
            "after_train": gpu_tel_after,
        },
        "gpu_time_ledger": {
            "model_load_s": round(model_load_s, 3),
            "dataset_prep_s": round(dataset_prep_s, 3),
            "train_wall_no_save_s": round(train_wall_no_save_s, 3),
            "save_wall_s": round(save_wall_s, 3),
            "eval_wall_s": round(eval_metrics["eval_wall_s"], 3)
            if eval_metrics
            else 0.0,
            "total_wall_s": round(total_wall_s, 3),
            "total_gpu_hours": round(total_wall_s / 3600.0, 4)
            if device.type == "cuda"
            else 0.0,
        },
    }

    out_json = out_dir / "run_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Done] Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
