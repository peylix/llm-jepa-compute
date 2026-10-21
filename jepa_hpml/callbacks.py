"""Trainer callbacks for measuring LLM-JEPA training cost."""

import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import TrainerCallback


def _synced_now():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


class StepTimerCallback(TrainerCallback):
    """Wall time of every optimizer step, plus peak GPU memory.

    A step's time is the interval between consecutive ``on_step_end`` calls
    (after a CUDA sync), so it covers data loading, every gradient-accumulation
    micro-batch and the optimizer update. The first ``warmup_steps`` intervals
    are excluded from the summary.

    Args:
        output_file: JSON file written at the end of training (rank 0 only).
        warmup_steps: leading steps left out of the mean.
        max_steps: stop training after this many optimizer steps.
        disable_saving: suppress checkpoint saves so they don't distort timing.
        exit_on_end: exit the process once results are written, skipping the
            caller's final model save.
        run_info: extra metadata stored alongside the timings.
    """

    def __init__(
        self,
        output_file,
        warmup_steps=2,
        max_steps=None,
        disable_saving=False,
        exit_on_end=False,
        run_info=None,
    ):
        self.output_file = Path(output_file)
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.disable_saving = disable_saving
        self.exit_on_end = exit_on_end
        self.run_info = run_info or {}
        self.step_ends = []

    def on_train_begin(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.step_ends = [_synced_now()]

    def on_step_end(self, args, state, control, **kwargs):
        self.step_ends.append(_synced_now())
        if state.is_world_process_zero:
            print(
                f"[step-timer] step {state.global_step}: "
                f"{self.step_ends[-1] - self.step_ends[-2]:.2f}s",
                flush=True,
            )
        if self.disable_saving:
            control.should_save = False
        if self.max_steps is not None and state.global_step >= self.max_steps:
            control.should_training_stop = True
        return control

    def summary(self, args):
        step_s = [b - a for a, b in zip(self.step_ends, self.step_ends[1:])]
        timed = step_s[self.warmup_steps :]
        samples_per_step = (
            args.per_device_train_batch_size
            * args.gradient_accumulation_steps
            * args.world_size
        )
        result = {
            "samples_per_step": samples_per_step,
            "warmup_steps": self.warmup_steps,
            "timed_steps": len(timed),
            "all_step_s": [round(s, 4) for s in step_s],
            "peak_mem_gb": (
                round(torch.cuda.max_memory_allocated() / 1e9, 2)
                if torch.cuda.is_available()
                else None
            ),
        }
        if timed:
            mean = statistics.fmean(timed)
            result.update(
                step_s=round(mean, 4),
                step_s_std=round(statistics.stdev(timed), 4) if len(timed) > 1 else 0.0,
                samples_per_s=round(samples_per_step / mean, 2),
            )
        return result

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.output_file.parent.mkdir(parents=True, exist_ok=True)
            self.output_file.write_text(
                json.dumps(
                    {"run_info": self.run_info, "timing": self.summary(args)}, indent=2
                )
            )
            print(f"[step-timer] wrote {self.output_file}", flush=True)
        if self.exit_on_end:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
