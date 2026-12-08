# Part B-1 单会话 A100 性能分析与成本拆解报告（NL-RX-SYNTH，Seed 82）

> **对应计划**：[next_steps.md](../../next_steps.md) 第 4 节「阶段 2：Part B-1 — 单会话 A100 性能分析与成本拆解」
> **采集环境**：NYU Burst 单张 `NVIDIA A100-SXM4-40GB`（节点 `b-19-186`，SLURM Job `54350`，分区 `c12m85-a100-1`，Python 3.11.18、PyTorch 2.7.1+cu126、Transformers 4.55.2、PEFT 0.17.0，单会话总墙钟 **10.61 分钟 / 0.1768 A100-hours**）
> **产物路径**：[part_b1_a100_results.json](part_b1_a100_results.json)、[slurm_job_54350_stdout.txt](slurm_job_54350_stdout.txt)、[traces/](traces)、[figures/](figures)

---

## 1. 单会话关 Profiler 端到端速度、显存与双口径 MFU 总表

在同一张 A100、同一进程内，从完全相同的初始权重与真实 `synth_train.jsonl` 微批次出发，按 **4 轮拉丁方交替顺序（每轮预热 1 次完整更新 + 正式计时 2 次完整更新，共 8 次完整 32 微步更新/布局）** 关闭 Profiler 实测：

| 指标 | `ntp`（标准 NTP，`[4, 512]`） | `jepa_3seq`（B0 三序列，`[12, 512]`） | `jepa_packed`（B1 官方二序列打包，`[8, 512]`） |
|---|---:|---:|---:|
| **完整更新时间（mean ± std）** | **6.0032 ± 0.0062 s** | **17.1221 ± 0.0172 s** | **12.5410 ± 0.0104 s** |
| **计时变异系数（CV）** | 0.10% | 0.10% | **0.08%** |
| **相对 NTP 时间倍率** | 1.000× | **2.852×** | **2.089×**（较 B0 **−26.76%**） |
| **外推 252 步（4 epochs）训练时间** | 25.21 min（Part A 实测 25.55m） | 71.91 min（Part A 实测 73.39m） | 52.67 min（Part A 实测 55.18m） |
| **峰值 Allocated / Reserved 显存** | **12.81 / 15.46 GiB** | **20.00 / 22.32 GiB** | **16.41 / 19.55 GiB**（较 B0 省 **3.59 GiB**） |
| **权重 / 权重+AdamW 稳态显存** | 2.31 / 6.92 GiB | 2.31 / 6.92 GiB | 2.31 / 6.92 GiB |
| **激活 + 梯度峰值增量显存** | 5.89 GiB | 13.08 GiB | **9.49 GiB**（较 B0 −27.5%） |
| **含 Padding 吞吐（tokens/s）** | 10,916.9 | 11,482.7 | 10,451.5 |
| **去 Padding 有效吞吐（eff. tokens/s）** | 1,532.2 | 1,231.4 | **1,660.8**（较 B0 **+34.9%**） |
| **含 Padding MFU（`6N` / 含重算 `HFU`）** | 26.30% / 33.22% | 27.66% / 34.95% | **25.18% / 31.81%** |
| **去 Padding 有效 MFU（`6N` / `HFU`）** | **3.65%** / 4.61% | **2.93%** / 3.70% | **3.95% / 4.99%** |
| **实际调度 SDPA 内核** | `fmha_cutlassF/B_bf16_sm80` | `fmha_cutlassF/B_bf16_sm80` | `fmha_cutlassF/B_bf16_sm80` |
| **GQA 执行路径** | `repeat_kv` 扩展（8→32 头） | `repeat_kv` 扩展（8→32 头） | `repeat_kv` 扩展（8→32 头） |

> **双口径 MFU 统计公式披露**（不依赖 Profiler 对融合算子的漏计，直接用闭式解析公式除以 A100 BF16 Tensor Core 峰值 `312 TFLOPS`）：设 $L=16, d=2048, d_{kv}=512, d_{ff}=8192, V=128267$，单次前向线性层计算量为 $N_{\text{tok}} \cdot L(4d^2 + 4dd_{kv} + 6dd_{ff}) = 1.9462\text{ GFLOPs/tok}$，注意力计算量为 $4Ld \cdot N_{\text{causal\_pairs}}$，输出头 `lm_head` 为 $2dV = 0.5254\text{ GFLOPs/tok}$（占单次前向总 FLOPs 的 **20.97%**）。标准算法口径 `6N MFU` 取 $3 \times (\text{Backbone} + \text{Head})$；含重算硬件口径 `HFU` 取 $4 \times \text{Backbone} + 3 \times \text{Head}$（因 16 层开启 Gradient Checkpointing 重算一次前向，而 `lm_head` 不重算）。PyTorch Profiler 实测非融合算子 FLOPs 为 `1227.16 TFLOPs/update`（B1），加上融合 SDPA 的 `17.6 TFLOPs` 后为 `1244.8 TFLOPs`，与我们的闭式 `HFU`（`1244.56 TFLOPs`）吻合至 **99.98%**。

---

## 2. 有效长度分布与 Padding 浪费核实（全量 8,000 条 `synth_train.jsonl`）

| 序列视图 | Min | P50 | P90 | P99 | **Max** | Mean | 固定张量长度 | **Padding 浪费占比** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 主序列 NTP（`Text + Code`） | 51 | 72 | 80 | 86 | **94** | 72.19 | 512 | **85.90%** |
| 独立辅助 `Text`（含 `<\|predictor_1\|>`） | 37 | 48 | 53 | 57 | **63** | 47.81 | 512 | **90.66%** |
| 独立辅助 `Code` | 33 | 45 | 50 | 54 | **61** | 45.38 | 512 | **91.14%** |
| **二序列打包辅助视图（`Text \| Code`）** | 70 | 91 | 99 | 105 | **113** | 91.19 | 512 | **82.19%** |

- 精确复核确认：**二序列打包辅助视图在全量 8,000 条训练样本上的最大有效跨度确为 `113 / 512`**，主 NTP 序列最大仅 `94 / 512`。
- 在 B1（`jepa_packed`）每次更新送入模型的 `131,072` 个位置中，真实有效位置仅 `20,828` 个（**有效率 `15.89%`，固定补齐到 512 造成 `84.11%` 的无效位置计算**）。

---

## 3. 单次完整更新耗时拆解与三大瓶颈假设（H1 / H2 / H3）实测裁定

结合子模块 `record_function` 作用域、`CheckpointFunctionBackward` 与 CUDA Self-Device Kernel 统计，三布局单次更新（32 微步 + 1 次优化器更新）耗时构成为：

| 耗时模块（折算至单次完整更新，秒） | `ntp`（6.00s） | `jepa_3seq` B0（17.12s） | `jepa_packed` B1（12.54s） | B1 占比 |
|---|---:|---:|---:|---:|
| **16 层反向梯度计算（不含重算）** | 2.06 s | 5.80 s | **4.00 s** | **31.9%** |
| **Gradient Checkpointing 前向重算（16 层）** | 1.00 s | 2.46 s | **1.69 s** | **13.5%** |
| **128K `lm_head` + Losses（前向 + 反向合计）** | 1.57 s | 4.85 s | **3.25 s** | **25.9%** |
| — 其中 `lm_head` 前向 + `dgrad` + `wgrad`（3 个 `align1` GEMM） | 1.28 s | 3.91 s | **2.61 s** | 20.8% |
| **16 层首次前向：MLP + Embed / RMSNorm** | 0.72 s | 1.84 s | **1.24 s** | **9.9%** |
| **16 层首次前向：Attention（QKV/O 投影 + SDPA）** | 0.46 s | 0.65 s | **0.47 s** | **3.7%** |
| **Host 数据搬运 / Mask 构造 / `.item()` 同步** | 0.01 s | 1.14 s | **1.52 s** | **12.1%** |
| **AdamW 更新 + 梯度裁剪（`clip_grad_norm_`）** | 0.18 s | 0.38 s | **0.38 s** | **3.0%** |

按 **Chrome Trace 原始 CUDA 设备端非重叠 Kernel 时间**（仅统计 `kernel` / `gpu_memcpy` / `gpu_memset` 事件，彻底消除 `aten::*` 与 CUDA kernel 重复计数）归类（B1 `jepa_packed`，GPU 活跃总计 `11.505 s` + Host/同步空隙 `1.036 s` = 实测 `12.541 s`）：
1. **Backbone GEMM（QKV/O 投影 + MLP，前向+重算+反向）**：**`37.26%`**（`4,286 ms`）
2. **逐点与拷贝算子（RMSNorm / SiLU / RoPE / elementwise）**：**`25.44%`**（`2,927 ms`）
3. **128K `lm_head` GEMM（`cutlass_75_*_align1`，前向+dgrad+wgrad）**：**`24.49%`**（`2,818 ms`）
4. **Attention SDPA 核心算子（`fmha_cutlassF` + `fmha_cutlassB` 合计）**：**仅 `6.51%`（`749 ms / update`，仅占总墙钟 `5.97%`）**！
5. **Loss 算子（LogSoftmax / NLL / Cosine）**：`3.51%`（`404 ms`）
6. **Memcpy / Memset（H2D + D2H + D2D）**：`1.49%`（`172 ms`）
7. **Other + Optimizer & Grad Clip 算子**：`1.29%`（`149 ms`，其中单次 AdamW 仅 `47.5 ms`）
8. **Host / Mask 构造与 CUDA 同步造成的 GPU 空闲（`44,432` 次 `cudaStreamSynchronize`）**：**`1.036 s`**（占总墙钟 **`8.26%`**）

### 对 H1 / H2 / H3 的明确结论（决定阶段 3 主攻方向）

1. **H3（Attention 内核替换：FlexAttention / FA2）被实测证伪为非主瓶颈**：
   - 三种布局在 A100 上**全部已经走上了 CUTLASS SM80 Memory-Efficient Attention 融合内核**（并未退化到未融合 Math 路径），4D `additive_mask` 并未打断融合注意力内核。
   - 在长度 512、1B 模型下，Attention SDPA 前向+重算+反向在 B1 中仅占 **6.51% 纯 GPU 内核时间（`749 ms`，占总墙钟 `5.97%`）**。由 Amdahl 定律，即便把注意力内核耗时降为 0 且零编译开销，端到端加速上限也不足 **6%**，**数学上不可能达到 10% 晋级线**。
2. **H2（辅助视图多余的 128K `lm_head` 计算）是显著次要瓶颈**：
   - 因新增 11 个特殊 token 后词表维度 `128,267` 为奇数，无法走 `ldg8` 对齐 Tensor Core 内核而回退至 `cutlass_75_*_align1`，整个 `lm_head` GEMM + Loss 占 B1 纯 GPU 时间的 **28.00%（`3.22 s`，占总墙钟 `25.7%`）**，其中一半（辅助打包序列）标签全为 `-100`，跳过可省约 1.3～1.6 秒（~10–13%）及约 2 GiB 显存。
3. **H1（固定 512 Padding 造成的全网络无效计算）是压倒性的第一大瓶颈（锁定为 Part B-2 唯一主攻方向）**：
   - B1 中 **90.7% 的纯 GPU 内核时间（Backbone GEMM `37.3%` + 逐点 `25.4%` + 128K `lm_head` `24.5%` + Loss `3.5%`）与序列长度线性成正比**，SDPA 与 4D Mask 更与长度平方相关；而全数据集最大有效长度仅 **113 / 512**（`84.11%` 全是尾部 Padding）。
   - 按照 Proposal 与 [next_steps.md](../../next_steps.md) 预先锁定的优先级规则，**阶段 3（Part B-2）选择方向 1：语义保持的按微批次动态尾部裁剪（Semantics-Preserving Tail Trimming，向上取整至 16 的倍数以保持 Tensor Core 与 `seqaligned_sm80` 对齐）**，并严格遵守公平对比规则**同步应用到 NTP 基线**。

---

## 4. GPU 耗时账本（阶段 2）

- CPU 环境构建与模型预缓存（Job `54349`，`n2c48m24`）：`12.88 min` CPU 墙钟，**`0.0000 A100-hours`**。
- Part B-1 单会话 A100 正式测速与 Trace 采集（Job `54350`，`c12m85-a100-1`，节点 `b-19-186`）：总计 **`11.60 min`（`0.1933 A100-hours`）**，其中脚本内加载模型与数据 `56.9 s`、Phase 1 关 Profiler 交替测速 `441.8 s`、Phase 2 Profiler 与 Chrome Trace 导出 `136.5 s`。
