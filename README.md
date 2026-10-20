# Is LLM-JEPA Worth Its Compute? Compute-Matched Evaluation and Attention-Kernel Optimization.

ECE-GY 9143 Final Project.

## Layout

- `upstream/` — [LLM-JEPA](https://github.com/galilai-group/llm-jepa) as a git submodule (our fork), pinned to a fixed commit and left unmodified. It is the reference implementation.
- `jepa_hpml/` — our code, which imports from `upstream/` instead of copying it.
  - `train.py` — runs upstream `finetune.py` with extra Trainer callbacks injected.
  - `callbacks.py` — `StepTimerCallback`: per-step wall time and peak memory.
  - `env.py` — records commits (repo + upstream), GPU, driver and library versions for each run.
- `scripts/` — `timing_pilot.py` (cost measurement on any GPU machine), `colab_timing.sh` (runs it on Colab).
- `results/` — run records (JSON), committed.

## Setup

```bash
git clone --recurse-submodules https://github.com/peylix/llm-jepa-compute.git
# or, in an existing clone:
git submodule update --init
```

Install torch for your CUDA version, then `pip install -r requirements.txt`. `upstream/spider_data.zip` comes via git-lfs; unzip it inside `upstream/` before evaluating on Spider. The official Llama models are gated: run `huggingface-cli login` first.

## Timing pilot

Times a few optimizer steps of baseline, LLM-JEPA (3 passes) and LLM-JEPA (additive mask) at the paper's global batch of 128, plus eval generation, and extrapolates to a full 4-epoch run:

```bash
python scripts/timing_pilot.py --dataset synth            # on a GPU machine
scripts/colab_timing.sh --dataset synth                   # on a fresh Colab A100
GPU=L4 scripts/colab_timing.sh --configs regular --steps 4 --eval-examples 10
```

`colab_timing.sh` uses the ungated mirror `unsloth/Llama-3.2-1B-Instruct` and forces right padding to match the official tokenizer. Fine for timing, but not for reproduction runs: its pad token differs from the official model's.

To add timing to any run:

```bash
python -m jepa_hpml.train --timing-out results/run.json -- <finetune.py args>
```

## Upstream pitfalls

- `evaluate.py` picks the scoring rule from the start of `--input_file` (`gsm8k...`, `spider...`), so run it from `upstream/datasets/` with a bare file name. It only generates and scores under `--split_tune_untune`.
- `--jepa_ratio` (JEPA-loss dropout) only takes effect together with `--additive_mask`.
- `--additive_mask` breaks with left-padding tokenizers.
