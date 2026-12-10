# Is LLM-JEPA Worth Its Training Time? Accuracy, Cost Decomposition and Targeted Optimization

ECE-GY 9143 High Performance Machine Learning, Fall 2026, final project.

**Team:** Sichen Li (sl12693), Helin Wang (hw4103)

## 1. Project description

[LLM-JEPA](https://arxiv.org/abs/2509.14252) (Huang, LeCun and Balestriero) adds an embedding-prediction loss to next-token prediction (NTP). Each training example is seen as two views, here a natural-language description and its regular expression, and the model is trained to match their embeddings with a cosine loss on top of the usual NTP loss. It scores higher than NTP, and it costs two to three times the training time.

We ask three questions about that trade on one task and one GPU:

- **RQ1.** How much accuracy does JEPA buy for its extra training time and memory?
- **RQ2.** Where does the extra cost come from?
- **RQ3.** Which measured bottleneck, once removed, gives the largest end-to-end gain?

The work has three parts:

| Part                              | What it does                                                                                                                                                                                                           |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **A. Accuracy vs. measured cost** | Full training runs of NTP, 3-sequence JEPA, packed JEPA and a time-matched longer NTP run. Scored by exact match, DFA equivalence of the regex and prefix match, with paired McNemar tests on per-example predictions. |
| **B-1. Cost decomposition**       | One-session A100 profiling of all three layouts. Non-overlapping CUDA kernel time per category, padded vs. effective tokens, MFU.                                                                                      |
| **B-2. Targeted optimization**    | Implement the largest measured component behind correctness gates fixed in advance, then validate with full 4-epoch training and a 2,000-example evaluation.                                                           |

**Setup used for every reported number**

|               |                                                                                                                                                   |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hardware      | One NVIDIA A100-SXM4-40GB on NYU HPC Burst (SLURM partition `c12m85-a100-1`)                                                                      |
| Software      | Python 3.11, PyTorch 2.7.1 + CUDA 12.6, Transformers 4.55.2, `torch.profiler`                                                                     |
| Model         | Llama-3.2-1B-Instruct, BF16 full fine-tuning, gradient checkpointing on                                                                           |
| Training      | Micro-batch 4 × gradient accumulation 32 = 128, max length 512, 4 epochs = 252 updates, lr 2e-5, seeds 82 and 23                                  |
| Dataset       | NL-RX-SYNTH (natural language → regex), 8,000 train / 2,000 test                                                                                  |
| Baseline code | Official [`galilai-group/llm-jepa`](https://github.com/galilai-group/llm-jepa) at commit `ea0017c`, as an unmodified git submodule in `upstream/` |

## 2. Milestones and completion status

These are the three milestones from our midpoint checkpoint report (November 13, 2026). That report names them Part A, Part B and Part C. In this repository Part B is called B-1 (`results/part_b1/`) and Part C is called B-2 (`results/part_b2/`).

| #   | Milestone                                 | Status at the midpoint    | Final status                                                                                                      |
| --- | ----------------------------------------- | ------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| 1   | **Part A: accuracy versus measured cost** | Single-seed runs complete | **Completed**                                                                                                     |
| 2   | **Part B: cost decomposition**            | In progress               | **Completed**                                                                                                     |
| 3   | **Part C: targeted optimization**         | Planned                   | **Completed.** One candidate promoted, one implemented but not promoted, one ruled out by the Part B measurements |

What each milestone promised, and how it ended:

| Milestone | Planned item                                                                                                                                                                  | Status                                | Outcome                                                                                                                                             |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Part A | Four baselines, each evaluated on the full 2,000-example test set: NTP, three-sequence JEPA, official packed JEPA, and NTP given the wall-clock budget of three-sequence JEPA | Done                                  | Exact match 52.45%, 70.30%, 69.40% and 49.70% (section 5.4)                                                                                         |
|           | Paired McNemar test on per-example predictions                                                                                                                                | Done                                  | `scripts/part_a_stage1_analysis.py`                                                                                                                 |
|           | DFA-equivalence scoring of the generated regexes ("where tooling permits")                                                                                                    | Done                                  | `jepa_hpml/regex_dfa.py`                                                                                                                            |
|           | Paired second seed (optional)                                                                                                                                                 | Done                                  | Seed 23 for the December NTP / JEPA pairs                                                                                                           |
| 2. Part B | Profile NTP, three-sequence JEPA and packed JEPA in a single A100 session, with profiler traces for attribution and separate unprofiled runs for timing                       | Done                                  | SLURM job 54350, 0.19 A100-hours against a budget of about one                                                                                      |
|           | Break time down into model computation, logits and loss, optimizer step, mask construction, transfers, synchronization and gradient-checkpointing recomputation               | Done                                  | Section 5.1 and the [Part B-1 report](results/part_b1/PART_B1_REPORT.zh-CN.md)                                                                      |
|           | Report effective-token throughput, attention backend, MFU, and peak allocated and reserved memory                                                                             | Done                                  | Same report                                                                                                                                         |
|           | Timing with warm-up, CUDA synchronization, identical batches and at least three alternating blocks on one GPU                                                                 | Done                                  | Four alternating blocks, CV ≤ 0.10%                                                                                                                 |
| 3. Part C | Validate losses and gradients before any timing                                                                                                                               | Done                                  | FP32 and BF16 gates with thresholds fixed in advance; none relaxed (section 5.2)                                                                    |
|           | Candidate: hidden-state-only forward passes for the auxiliary views                                                                                                           | Done, promoted                        | Implemented as H2a and extended to H2b (output head only where a label exists). Passed every gate, −35.0% per update                                |
|           | Candidate: tail trimming or length bucketing                                                                                                                                  | Tail trimming done, not promoted      | Exact in FP32 but misses the BF16 gradient gate (5.4–5.7% against 5%). Reported as a separate post-gate study. Length bucketing was not implemented |
|           | Candidate: FlexAttention block masks                                                                                                                                          | Not implemented, by the decision rule | Attention is 6.0% of the update, so the ceiling is below the 10% bar                                                                                |
|           | A correct candidate that cuts update time by at least 10% gets a full four-epoch run and test-set evaluation                                                                  | Done                                  | H2b: 55.55 → 34.77 min, validated on two seeds (section 5.3)                                                                                        |
|           | Improvements that apply to NTP are also applied to the NTP baseline                                                                                                           | Done                                  | `ntp_active_lm_head`, `ntp_tail_trim`, `ntp_h1_h2b` modes                                                                                           |

Work added after the midpoint, not part of the three milestones:

- Same-day unoptimized controls with a fixed chat-template date, so every optimization comparison uses runs from one script.
- A mechanism study of the accuracy gap: end-of-turn supervision and a λ = 0 control (section 5.4). One seed each.
- A live short-run demo of baseline vs. optimized on identical batches (`scripts/demo_short_bench.py`, SLURM job 68710).

## 3. Repository and code structure

```
upstream/                 Official LLM-JEPA (git submodule, pinned to ea0017c, unmodified)
jepa_hpml/                Our code. Imports from upstream/ instead of copying it
  train.py                Runs upstream finetune.py with timing callbacks injected
  callbacks.py            StepTimerCallback: per-step wall time and peak GPU memory
  env.py                  Records git commits, GPU, driver and library versions per run
  upstream.py             Path and import helpers for the pinned submodule
  optimizations.py        H2a / H2b: vectorized GPU mask, output head only where labels exist
  tail_trim.py            H1: per-micro-batch tail trimming for JEPA and NTP
  regex_dfa.py            Regex → minimized DFA compiler and semantic-equivalence checker
scripts/
  timing_pilot.py         Quick cost estimate of NTP / JEPA layouts on any GPU
  part_a_stage1_analysis.py       Part A: McNemar tests, DFA scoring, figures (CPU)
  part_b1_profile.py              Part B-1: alternating timing + profiler traces
  part_b1_analyze.py              Part B-1: figures from the profiling JSON (CPU)
  part_b2_validate_and_bench.py   Part B-2: gates and benchmark for H1
  part_b2_h2_validate_and_bench.py  Part B-2: gates and benchmark for H2a / H2b
  part_b2_full_train_eval.py      Full 4-epoch training + 2,000-example evaluation, all modes
  part_b2_analyze.py              Part B-2: gate summary and figures (CPU)
  review_followup_analyze.py      Final analysis over all 19 runs, final figures (CPU)
  demo_short_bench.py             Live demo: baseline vs. optimized on identical batches
  setup_nyu_env.sh, *.sbatch      NYU HPC environment setup and SLURM job files
results/
  part_a/                 Part A summary JSON, per-example CSV, figures
  part_b1/                Profiling JSON, kernel breakdown JSON, Chrome traces, figures
  part_b2/                Gate and benchmark JSON; one folder per full run with
                          run_summary.json, eval_metrics.json, predictions.jsonl; SLURM logs
  final/                  Summary JSON over all runs, final figures, final report
  demo/                   Demo benchmark output from the A100
part-a-predictions/       Part A per-example predictions with a SHA-256 manifest
slides/                   Presentation (Slidev source and exported PDF)
```

Detailed write-ups (in Chinese): [final report](results/final/FINAL_REPORT.zh-CN.md), [Part A](results/part_a/STAGE1_REPORT.zh-CN.md), [Part B-1](results/part_b1/PART_B1_REPORT.zh-CN.md), [Part B-2](results/part_b2/PART_B2_REPORT.zh-CN.md).

## 4. Example commands

### Setup

```bash
git clone --recurse-submodules https://github.com/peylix/llm-jepa-compute.git
cd llm-jepa-compute
# or, in an existing clone:
git submodule update --init

pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

On NYU HPC, `bash scripts/setup_nyu_env.sh` builds the same environment under `/scratch/$USER` and caches the model. The scripts default to the ungated mirror `unsloth/Llama-3.2-1B-Instruct`, whose weights are byte-identical to the official ones. To use `meta-llama/Llama-3.2-1B-Instruct`, run `huggingface-cli login` first and pass `--model`.

Every GPU script refuses to run on anything other than an A100 unless you pass `--allow-non-a100`, and has a `--smoke-cpu` mode that checks the logic on a laptop.

### Demo: baseline vs. optimized on identical batches (about 3 minutes on an A100)

```bash
python scripts/demo_short_bench.py --out-dir results/demo
python scripts/demo_short_bench.py --smoke-cpu --out-dir /tmp/demo_smoke   # CPU check
```

### Part B-1: profile the three layouts

```bash
python scripts/part_b1_profile.py --out-dir results/part_b1
python scripts/part_b1_analyze.py --input results/part_b1/part_b1_a100_results.json
```

### Part B-2: correctness gates and single-session benchmark

```bash
python scripts/part_b2_h2_validate_and_bench.py --out-dir results/part_b2     # H2a, H2b
python scripts/part_b2_validate_and_bench.py --out-dir results/part_b2        # H1
python scripts/part_b2_validate_and_bench.py --bench-despite-gate-fail --out-dir results/part_b2   # H1 post-gate timing
```

### Full 4-epoch training and 2,000-example evaluation

```bash
# Promoted optimization (H2b) and its fair NTP control
python scripts/part_b2_full_train_eval.py --mode jepa_packed_h2b_active_lm_head \
    --out-dir results/part_b2/full_jepa_packed_h2b_active_lm_head
python scripts/part_b2_full_train_eval.py --mode ntp_active_lm_head \
    --out-dir results/part_b2/full_ntp_active_lm_head

# Unoptimized baselines
python scripts/part_b2_full_train_eval.py --mode jepa_packed --out-dir results/part_b2/sameday_jepa_packed
python scripts/part_b2_full_train_eval.py --mode ntp --out-dir results/part_b2/sameday_ntp

# Post-gate tail trimming, second seed
python scripts/part_b2_full_train_eval.py --mode jepa_packed_tail_trim --seed 23 \
    --out-dir results/part_b2/seed23_jepa_h1

# Mechanism controls: supervise the end-of-turn token; switch the JEPA loss off
python scripts/part_b2_full_train_eval.py --mode ntp_active_lm_head --supervise-eot \
    --out-dir results/part_b2/eot_ntp_active_lm_head
python scripts/part_b2_full_train_eval.py --mode jepa_packed_h2b_active_lm_head --lbd 0.0 \
    --out-dir results/part_b2/lbd0_jepa_h2b
```

Available `--mode` values: `ntp`, `ntp_active_lm_head`, `ntp_tail_trim`, `ntp_h1_h2b`, `jepa_packed`, `jepa_packed_h2a_aux_hidden_only`, `jepa_packed_h2b_active_lm_head`, `jepa_packed_tail_trim`, `jepa_packed_h1_h2b`.

### Analysis and figures (CPU only, from the committed results)

```bash
python scripts/part_a_stage1_analysis.py     # Part A tests and figures
python scripts/part_b2_analyze.py            # gate summary and ablation figures
python scripts/review_followup_analyze.py    # all 19 runs, final figures
```

### On SLURM

```bash
sbatch scripts/part_b1_a100.sbatch
sbatch scripts/part_b2_h2_a100.sbatch
sbatch scripts/run_demo_a100.sbatch
sbatch scripts/run_full_a100.sbatch jepa_packed_h2b_active_lm_head results/part_b2/full_jepa_packed_h2b_active_lm_head
sbatch scripts/run_full_a100.sbatch ntp_active_lm_head results/part_b2/eot_ntp_active_lm_head --supervise-eot
```

The `.sbatch` files carry our course account and partition, and some hard-code a `/scratch/<netid>` project path. Edit those lines before submitting from another account.

### Timing any upstream run

```bash
python scripts/timing_pilot.py --dataset synth
python -m jepa_hpml.train --timing-out results/timing/run.json -- <finetune.py args>
```

## 5. Results and observations

All numbers are from one A100-40GB. Timing comparisons run inside a single GPU session with alternating blocks. Accuracy is on the 2,000 test examples.

### 5.1 Where JEPA's extra time goes (RQ2)

| Layout                  | Batch shape | s / update | vs. NTP | Peak allocated |
| ----------------------- | ----------- | ---------: | ------: | -------------: |
| NTP                     | [4, 512]    |       6.00 |   1.00× |      12.81 GiB |
| JEPA, 3 sequences       | [12, 512]   |      17.12 |   2.85× |      20.00 GiB |
| JEPA, packed (official) | [8, 512]    |      12.54 |   2.09× |      16.41 GiB |

Breakdown of one packed-JEPA update (12.54 s, 32 micro-steps), non-overlapping CUDA kernel time:

| Category                                                               |    ms | Share of wall time |
| ---------------------------------------------------------------------- | ----: | -----------------: |
| Backbone matmuls (QKV/O projections, MLP)                              | 4,286 |              34.2% |
| Pointwise ops (RMSNorm, SiLU, RoPE, copies)                            | 2,927 |              23.3% |
| 128K-vocabulary output head matmul                                     | 2,818 |              22.5% |
| Host gap: Python mask loop, about 44,000 `cudaStreamSynchronize` calls | 1,036 |               8.3% |
| Attention kernel (SDPA, already a fused CUTLASS kernel)                |   749 |               6.0% |
| Loss kernels                                                           |   404 |               3.2% |
| Memcpy, optimizer, gradient clipping                                   |   321 |               2.6% |

![Part B-1 cost decomposition](results/part_b1/figures/part_b1_cost_decomposition.png)

- **84.1% of batch positions are tail padding.** The mean real length is 81.4 of 512, and the longest example in the whole training set spans 113 positions.
- 90.7% of GPU time scales with sequence length, so most of the update is spent on padding. Model FLOPs utilization is 25.2% counting padding and 3.95% counting real tokens only.
- Attention is 6.0% of the update. Replacing its kernel cannot reach a 10% gain, so we did not build the FlexAttention variant.

### 5.2 Correctness gates

Each candidate is compared with the unoptimized layout at fixed weights on short, long and mixed real batches. The table shows the worst case.

| Candidate                                  | FP32 grad diff (≤ 1e-4) | BF16 hidden diff (≤ 2%) | BF16 grad diff (≤ 5%) | Verdict        |
| ------------------------------------------ | ----------------------: | ----------------------: | --------------------: | -------------- |
| H2a: auxiliary rows skip the output head   |                       0 |                   0.00% |                 1.22% | Pass           |
| H2b: output head only where a label exists |                  3.6e-5 |                   0.00% |                 1.31% | Pass, promoted |
| NTP with H2b (fair control)                |                  3.7e-5 |                   0.00% |                 1.01% | Pass           |
| H1: tail trimming                          |                  2.3e-5 |                   2.87% |                 5.68% | Fail           |
| NTP with tail trimming (control)           |                  2.4e-5 |                   2.61% |                 5.76% | Fail           |

H1 is exact in FP32. Its BF16 difference also appears when trimming plain NTP with no custom code, so we attribute it to BF16 rounding under a different tensor shape, not to a bug. We kept the gate and report H1 separately.

![Part B-2 correctness gates](results/part_b2/figures/part_b2_correctness_gates.png)

### 5.3 What the optimizations buy (RQ3)

Seconds per optimizer update, single A100 session:

| Configuration                | s / update | vs. official packed JEPA | JEPA / NTP at the same optimization |
| ---------------------------- | ---------: | -----------------------: | ----------------------------------: |
| NTP                          |       6.03 |                          |                               1.00× |
| NTP + H2b                    |       4.75 |                          |                               1.00× |
| NTP + H1                     |       3.35 |                          |                               1.00× |
| Official packed JEPA         |      12.62 |                       0% |                               2.09× |
| + vectorized GPU mask        |      11.19 |                   −11.3% |                               1.86× |
| + H2a                        |       9.47 |                   −24.7% |                               1.57× |
| **+ H2b (promoted)**         |   **8.20** |               **−35.0%** |                           **1.72×** |
| H1 tail trimming (post-gate) |       3.62 |                   −71.3% |          1.08× (micro-batch 4 only) |
| H1 + H2b (post-gate)         |       3.57 |                   −71.7% |          0.98× (micro-batch 4 only) |

Full 4-epoch training, same script and template date, seed 82:

| Optimization           | JEPA minutes | NTP minutes | JEPA / NTP | JEPA peak allocated |
| ---------------------- | -----------: | ----------: | ---------: | ------------------: |
| None (official packed) |        55.55 |       25.76 |      2.16× |           15.43 GiB |
| **H2b (gated)**        |    **34.77** |   **20.36** |  **1.71×** |       **11.53 GiB** |
| H1 (post-gate)         |        14.99 |       14.01 |      1.07× |           11.56 GiB |

![Post-gate speed and accuracy](results/final/figures/fig3_postgate_h1_speed_and_accuracy.png)

- H2b cuts full training time by 37.4% and peak memory by 3.9 GiB with every gate passed and no compilation step. On seed 23 the times are 34.82 min (H2b) and 15.09 min (H1).
- H1 is 3.7× faster end to end. No accuracy drop was observed on two seeds, but it did not pass its gate, so it is not our promoted result.
- The near-1× JEPA / NTP ratio after trimming holds only at micro-batch 4. A trimmed micro-step takes 105–114 ms whether it holds about 344 tokens (NTP) or 848 (JEPA), so fixed per-step overhead dominates and the GPU uses 11.5 of 40 GiB. With a larger micro-batch we expect the ratio to return toward 2.2–2.5×.
- Gains do not add. On top of H1, H2b saves 0.05 s per update for JEPA and costs 0.29 s for NTP.

### 5.4 What the accuracy gain is made of (RQ1)

All 19 full runs. EM = exact match. DFA = the predicted regex is semantically equivalent to the target. Prefix = the output starts with the target. Tails = outputs with the correct prefix followed by extra text.

| Run                                                | Seed | EOT supervised | Minutes |         EM |        DFA | Prefix | Tails |
| -------------------------------------------------- | ---: | :------------: | ------: | ---------: | ---------: | -----: | ----: |
| _Part A, October (earlier script, reference only)_ |      |                |         |            |            |        |       |
| NTP                                                |   82 |       no       |   25.55 |     52.45% |     85.30% | 84.75% |   646 |
| NTP, JEPA's time budget (724 updates)              |   82 |       no       |   73.40 |     49.70% |     79.00% | 87.10% |   748 |
| JEPA, 3 sequences                                  |   82 |       no       |   73.39 |     70.30% |     89.30% | 84.85% |   291 |
| JEPA, packed                                       |   82 |       no       |   55.18 |     69.40% |     89.30% | 84.90% |   310 |
| _December, same script and fixed template date_    |      |                |         |            |            |        |       |
| NTP                                                |   82 |       no       |   25.76 |     48.95% |     86.10% | 84.75% |   716 |
| JEPA, packed                                       |   82 |       no       |   55.55 |     55.05% |     85.95% | 84.10% |   581 |
| NTP + H2b                                          |   82 |       no       |   20.36 |     46.90% |     85.05% | 84.55% |   753 |
| **JEPA + H2b**                                     |   82 |       no       |   34.77 |     64.95% |     87.50% | 84.30% |   387 |
| NTP + H1                                           |   82 |       no       |   14.01 |     49.70% |     85.35% | 84.40% |   694 |
| JEPA + H1                                          |   82 |       no       |   14.99 |     63.95% |     87.50% | 84.30% |   407 |
| NTP + H1 + H2b                                     |   82 |       no       |   14.98 |     50.35% |     85.85% | 84.60% |   685 |
| JEPA + H1 + H2b                                    |   82 |       no       |   15.22 |     65.00% |     87.80% | 84.25% |   385 |
| NTP + H2b                                          |   23 |       no       |   20.24 |     50.35% |     87.25% | 84.35% |   680 |
| JEPA + H2b                                         |   23 |       no       |   34.82 |     70.00% |     88.95% | 84.30% |   286 |
| NTP + H1                                           |   23 |       no       |   13.71 |     51.50% |     86.80% | 83.95% |   649 |
| JEPA + H1                                          |   23 |       no       |   15.09 |     73.40% |     89.25% | 84.95% |   231 |
| _Mechanism controls_                               |      |                |         |            |            |        |       |
| JEPA + H2b with λ = 0                              |   82 |       no       |   34.81 |     47.00% |     85.40% | 84.70% |   754 |
| **NTP + H2b**                                      |   82 |    **yes**     |   20.41 | **84.45%** | **89.15%** | 84.55% |     2 |
| **JEPA + H2b**                                     |   82 |    **yes**     |   34.97 | **84.25%** | **88.95%** | 84.30% |     1 |

![Accuracy vs. training time](results/final/figures/fig1_accuracy_time_pareto.png)

![End-of-turn supervision and λ = 0 control](results/final/figures/fig2_eot_supervision_breakdown.png)

- **Same regex, different stopping.** Prefix match is 83.95–84.95% in all 18 four-epoch runs, NTP or JEPA. The exact-match gap is made of answers that are correct and then keep generating, usually a trailing `.*`.
- **Cause.** The upstream setup sets `pad_token = eos_token = <|eot_id|>`, and the data collator masks every pad id. The three real end-of-turn tokens in each example are never supervised, so no run is trained on when to stop.
- **Fix.** `--supervise-eot` restores those three labels per example. Extra tails drop from hundreds to 1–2, and NTP reaches 84.45% exact match in 20.4 min against 84.25% for JEPA in 35.0 min (McNemar p = 0.70 for EM, p = 0.66 for DFA). NTP needs 58% of the time.
- **JEPA's effect is real but replaceable.** With λ = 0 the JEPA code path, with the same loss scale and gradient clipping, behaves like NTP (47.00% vs. 46.90% EM, 754 vs. 753 tails). So in the default setup it is the cosine loss itself that suppresses over-generation. Supervising the stop token does the same job directly.
- **Size of the default-setup gap.** Over the six same-script pairs, JEPA − NTP is +6.1 to +21.9 pp on exact match. On DFA equivalence it is −0.15 to +2.45 pp, inside the 1.5–3.5 pp run-to-run spread, so we do not claim a semantic advantage for JEPA.
- **Run-to-run noise is large.** Unoptimized packed JEPA and JEPA + H2b are mathematically almost the same model, yet differ by 9.9 pp exact match in one pair of runs. McNemar p-values condition on the two trained checkpoints and do not cover this training randomness.

### 5.5 Observations

1. **Profile first.** Attention-kernel work was one of our three candidates. One profiling session showed attention is 6% of the update, so we never built it.
2. **The large gains came from not computing.** Padding positions, logits at ignored labels and a Python mask loop accounted for most of the avoidable cost. None of the fixes needed a custom kernel or compilation.
3. **Gates have to be fixed in advance.** Tail trimming is mathematically exact and is our fastest result, yet it misses a BF16 gate that plain NTP trimming also misses. Keeping the gate is what makes the promoted result (H2b) a clean claim.
4. **Speedups depend on the regime.** Once sequences are short, fixed per-step overhead dominates and optimizations stop adding up.
5. **Is LLM-JEPA worth its training time?** On NL-RX-SYNTH, not at 2–3×. A third of its cost was avoidable with exact-math changes, and its exact-match gain mostly disappears once the stop token is supervised, where plain NTP matches it in 58% of the time.

### 5.6 Limitations

- One task and one 1B model at length 512. The stop-token effect matters most for short structured outputs and may not carry over to long open-ended generation.
- Two seeds for the main results. The end-of-turn and λ = 0 controls ran on one seed and one configuration pair.
- With about 10 pp of run-to-run spread in exact match, we can say no accuracy drop was observed for H2b and H1, not that none exists below that spread.
- The mechanism behind the fixed per-step overhead after trimming is a hypothesis. We have step times but no profiler trace of the trimmed configurations.
- Part A ran in October with an earlier training script that is not in this repository. Its predictions are archived in `part-a-predictions/` with a SHA-256 manifest and are used as a reference only. Every optimization comparison uses the December same-script runs.
- Total compute: about 15.4 A100-hours.

## Upstream pitfalls

- `evaluate.py` picks the scoring rule from the start of `--input_file` (`gsm8k...`, `spider...`), so run it from `upstream/datasets/` with a bare file name. It only generates and scores under `--split_tune_untune`.
- `--jepa_ratio` (JEPA-loss dropout) only takes effect together with `--additive_mask`.
- `--additive_mask` breaks with left-padding tokenizers.
- The official tokenizer has no pad token, so upstream falls back to `pad_token = eos_token`. That is what masks the end-of-turn labels (see 5.4).
- Upstream's `RepresentationTrainer.compute_loss` ignores `num_items_in_batch`, so the logged JEPA loss and gradient norm are about 32× those of NTP at accumulation 32, and gradient clipping fires on every step.

## References

1. Huang, LeCun and Balestriero. _LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures._ arXiv:2509.14252.
2. Krell et al. _Efficient Sequence Packing without Cross-contamination._ arXiv:2107.02027.
3. Dong et al. _Flex Attention: A Programming Model for Generating Optimized Attention Kernels._ arXiv:2412.05496.
4. Locascio et al. _Neural Generation of Regular Expressions from Natural Language with Minimal Domain Knowledge._ EMNLP 2016.
