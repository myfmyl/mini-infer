# 项目任务书：mini-infer

> 课程：2026 大模型技术基础 · 大作业  
> 项目名称：mini-infer —— 迷你 LLM 推理引擎（分页 KV Cache + 连续批处理）  
> 文档版本：v2.0（2026-12-22）  
> 提交截止：2027-01-06 23:59（Moodle 提交公开 GitHub 仓库链接）  
> 说明：本文档整合项目计划、团队分工、接口契约、任务清单与实验设计，是本项目的唯一执行依据。

## 1. 文档信息与团队成员

| 项目 | 内容 |
|---|---|
| 项目代号 | mini-infer v0.1 |
| 适用仓库 | `mini-infer`（公开 GitHub 仓库，主分支 `main` 可运行） |
| 团队规模 | 4 人（代号 A / B / C / D） |
| 技术栈 | Python 3.12、uv、PyTorch、HuggingFace Transformers、pytest、ruff、GitHub Actions |
| 运行环境 | 普通笔记本 CPU（可选 Apple Silicon MPS），不依赖 GPU |

| 代号 | 姓名 | 学号 | GitHub | 负责模块 | 代码目录 | 任务 |
|---|---|---|---|---|---|---|
| A | 慕杨帆 | 241250072 | @myfmyl | 块管理器与 KV 池；接口问题默认裁决人 | `src/mini_infer/cache/` | T1-01 ~ T1-03 |
| B | 刘子桁 | 241250092 | @Klay-Heng | 模型适配与分页注意力 | `src/mini_infer/model/` | T2-01 ~ T2-04 |
| C | 周立涛 | 241250098 | @ill-cypress | 调度器与引擎主循环 | `src/mini_infer/engine/`、`sampling.py`、`metrics.py` | T3-01 ~ T3-04 |
| D | 郭启涵 | 241250041 | @QIHAN-se | 基线、benchmark 与文档 | `baselines/`、`bench/`、`README.md`、`docs/` | T4-01 ~ T4-04 |

> 姓名、学号、GitHub 账号已同步到 `README.md` 分工表。

## 2. 项目背景与选题依据

大模型自回归推理逐 token 生成，性能瓶颈主要来自 KV Cache 的显存容量与带宽。朴素实现存在两类典型浪费：

1. **KV 显存浪费**：按 `max_seq_len` 为每个请求预分配连续 KV 缓存，而实际输出长度事先未知，造成严重内部碎片（预留未用）与外部碎片（放不下新请求）。vLLM 论文指出有效利用率往往只有 20–40%。
2. **调度浪费**：传统静态批处理必须等整批请求全部结束才能替换批次，短请求被长请求拖住，计算资源利用率低。

vLLM 提出的 **PagedAttention** 将 KV Cache 按固定大小 block 切分，通过 block table 与物理块池映射，把浪费压到很低的水平，并支撑按需分配、回收与抢占；Orca 提出的**连续批处理**（iteration-level scheduling）在每个解码步重新组 batch，完成的请求立刻退出、等待的请求立刻进入。

本项目在 GPT-2 124M 这一可在 CPU 上运行的模型上，用纯 PyTorch 完整复现上述两项核心机制，并通过四组对照实验定量验证其收益。

## 3. 项目目标

**一句话目标**：用纯 PyTorch 实现一个迷你推理引擎，在 GPT-2 124M 上支持分页 KV Cache 与连续批处理，贪心解码输出与 HuggingFace `generate` 逐 token 一致，并以四组对照实验定量展示两项机制带来的吞吐、延迟与显存利用率变化。

### 3.1 可验证目标

| 维度 | 目标 | 验证方式 |
|---|---|---|
| 正确性 | 引擎贪心输出与 HF `generate` 逐 token 完全一致；改变 `block_size` 不改变输出 | `pytest -m model` 等价性测试；block_size=4/16、E1/E2 与 B0 一致性测试 |
| 分页机制 | 实现 block 池、block table、按需分配/释放、池满报错与准入、LIFO 抢占重算 | 单元测试 + 小 `num_blocks` 抢占端到端测试 |
| 连续批处理 | 每步重组 batch，完成即回收、新请求即准入；保留静态批处理模式作为消融开关 | `tests/test_scheduler.py`、`test_bench_consistency.py` |
| 实验定量 | 完成 B0 / B1 / E1 / E2 四配置在并发、长度分布、block_size、块预算上的对照实验，产出 JSON 与 4 张图 | `results/bench/*.json`、`results/figures/*.png`、README 结果章节 |
| 工程规范 | 测试与 ruff 全绿、CI 绿色；干净 clone 按 README 可复跑 | 最终验收清单（§12.3） |

## 4. 项目范围

### 4.1 P0（v0.1 必须交付）

- **分页 KV Cache**：固定大小 block（默认 16 token）、空闲块池、block table（页表）、按需分配 / 释放、池满报错与准入控制、抢占（LIFO 重算）。
- **分页注意力**：按 block table 从物理池 gather K/V 做注意力，与 dense 参考实现数值对齐。
- **连续批处理调度器**：每步重新组 batch，完成的请求立刻回收、新请求立刻准入；保留静态批处理模式作为消融对照。
- **引擎**：`add_request` / `step` / `run`，贪心解码，EOS 与最大长度停止条件，逐请求时间戳与指标。
- **正确性**：与 HuggingFace 贪心输出逐 token 一致（不同 `block_size` 结果不变）。
- **实验**：四组配置（B0 / B1 / E1 / E2）对照，指标有吞吐、TTFT、TPOT、块利用率、碎片率，产出 JSON 与图表。
- **文档**：README（组员分工、背景、设计、环境与命令、结果、参考与许可证）、任务书、实验计划。

### 4.2 P1（时间富余再做）

- `gemv` / gather 版分页注意力的性能优化（减少每步复制）。
- Qwen2.5-0.5B（GQA）支持。
- chunked prefill。
- prefix caching。

### 4.3 明确不做

- CUDA / Triton 自定义 kernel。
- 多卡 / 分布式推理。
- 量化。
- 大规模预训练。
- 温度 / top-p 采样（v0 只做贪心，保证确定性与可对比性）。

## 5. 技术方案与系统架构

### 5.1 系统架构

```mermaid
flowchart TB
    CLI[cli / bench] -->|add_request| ENG[LLMEngine]
    ENG --> SCH[Scheduler]
    SCH <--> BM[BlockManager<br/>free list + block table]
    SCH -->|SchedulerOutput| ENG
    ENG -->|prefill / decode| MR[ModelRunner]
    MR --> ATT[paged_attention]
    ATT <-->|read / write| POOL[KVCachePool<br/>预分配 K/V 张量]
    SEQ[Sequence<br/>block_table · num_computed_tokens] -.-> SCH
    SEQ -.-> MR
    BASE[baselines / hf_baseline] -.->|对照| BENCH[bench / run_bench]
    ENG --> BENCH
```

一次引擎迭代的数据流：

1. `Scheduler.schedule()` 回收已完成序列的块，准入 waiting 队列里的新序列（分配 prompt 所需块），再为所有 running 序列检查 decode 所需的块（不足则抢占最后进入的序列并放回 waiting 队首）。
2. 对 `prefill_seqs` 调 `ModelRunner.prefill`：prompt 经过模型，每层 K/V 写入 `KVCachePool` 中 `block_table` 指向的槽位；返回每个序列最后一个 prompt 位置的 logits，贪心采样出第一个输出 token。
3. 对 `decode_seqs` 调 `ModelRunner.decode`：输入各序列的 `last_token_id`，位置为 `num_computed_tokens`，写入新 K/V，返回各序列下一个 token 的 logits 并采样。
4. 更新 `num_computed_tokens`、停止条件与时间戳；达到停止条件的序列标记 `FINISHED`，下一次 `schedule()` 回收其块。

### 5.2 关键设计决策

| 决策 | 选择 | 理由 |
|---|---|---|
| KV 存储 | `KVCachePool` 在初始化时一次性预分配全部块的张量 | "显存不足"表现为 `OutOfBlocksError`，可观测、可测试；也方便限制 `num_blocks` 模拟小显存 |
| 分页注意力实现 | 每层从池里 gather K/V 拼成连续张量，再调标准 SDPA / dense 参考实现 | 可读、可测、Python-only；相对 vLLM 的拷贝开销在报告中分析 |
| 模型 | GPT-2 124M（HF 权重，12 层、12 头、head_dim 64、KV 头 = 12） | 结构最简单；CPU / M1 可跑；输出可与 HF `generate` 逐 token 对齐 |
| 精度与解码 | v0 只做贪心（argmax），`float32` 默认 | 输出确定，便于判断浮点误差和调度是否改变了输出；不同配置结果必须完全一致 |
| prefill / decode 批处理 | prefill 允许逐序列执行；decode 必须支持批处理（`[B, vocab]` logits） | 降低 B 的实现风险；吞吐收益主要来自 decode 阶段的批处理 |
| 调度策略 | FCFS 准入、LIFO 抢占（重置序列、重新 prefill） | 实现简单、行为确定、可写单测；抢占后贪心输出与原输出相同 |
| 静态批处理对照 | `EngineConfig.continuous_batching=False`（同一引擎骨架） | E1 与 E2 只差一个调度开关，消融干净 |
| 包管理 | uv + Python 3.12 + pytest + ruff，GitHub Actions CI | 与小组已有项目习惯一致；CI 跑 `-m "not model"` 快速单元测试 |

### 5.3 KV 内存估算

每 token 的 KV 字节数：

```text
bytes_per_token = 2 (K 和 V) × num_layers × num_kv_heads × head_dim × bytes_per_element
```

GPT-2（`num_layers=12`, `num_kv_heads=12`, `head_dim=64`）：

- `float32`：2 × 12 × 12 × 64 × 4 B = 73,728 B = **72 KiB/token**（全模型所有层合计）
- `float16`：**36 KiB/token**

默认配置 `num_blocks=256`, `block_size=16` → 4096 个 token 槽位：

- `float32`：K 144 MiB + V 144 MiB = **288 MiB**
- `float16`：**144 MiB**

单序列最长 `max_model_len=1024` → 1024 × 72 KiB = 72 MiB（fp32），`ceil(1024/16)=64` 块。因此约束 `ceil(max_model_len / block_size) <= num_blocks` 在 `add_request` 中校验。

### 5.4 模块划分

| 模块 | 目录 | 职责 |
|---|---|---|
| 配置与公共 | `src/mini_infer/config.py`、`sampling.py`、`metrics.py`、`cli.py` | `EngineConfig`、贪心采样、指标结构与命令行入口 |
| 缓存层 | `src/mini_infer/cache/` | `BlockManager`（空闲块池 + block table 分配器）、`KVCachePool`（预分配分页 KV 张量） |
| 模型层 | `src/mini_infer/model/` | `dense_attention` / `paged_attention`、`ModelRunner`（加载 GPT-2 权重并按 block table 读写 KV） |
| 引擎层 | `src/mini_infer/engine/` | `Sequence` 状态、`Scheduler`（准入、连续批处理、抢占）、`LLMEngine`（迭代循环与采样） |
| 基线与实验 | `baselines/`、`bench/` | HF 基线 B0/B1、负载生成、benchmark runner、汇总绘图 |

## 6. 接口契约

签名与 docstring 以代码 stub 为准，本节说明语义与不变量。

### 6.1 `EngineConfig`（`src/mini_infer/config.py`）

| 字段 | 默认 | 含义 |
|---|---|---|
| `model_name` | `"gpt2"` | HF 模型 id（权重 + tokenizer） |
| `device` | `"cpu"` | `"cpu"` / `"mps"` / `"cuda"` |
| `dtype` | `"float32"` | `"float32"` / `"float16"` / `"bfloat16"` |
| `block_size` | `16` | 每个物理 KV block 的 token 槽位数 |
| `num_blocks` | `256` | 物理块总数（等价于"显存预算"） |
| `max_num_seqs` | `8` | 单次 decode batch 的最大序列数 |
| `max_model_len` | `1024` | 单请求 prompt + output 上限（GPT-2 位置编码上限） |
| `continuous_batching` | `True` | `False` 时调度器退化为静态批处理（E1 消融） |
| `seed` | `0` | 基准与采样的随机种子 |

约束：`ceil(max_model_len / block_size) <= num_blocks`，否则 `LLMEngine.add_request` 抛 `ValueError`（保证任意单个序列一定放得下）。

### 6.2 `Sequence` 状态机（`src/mini_infer/engine/sequence.py`）

```text
WAITING --(schedule 准入, 分配 prompt 块)--> RUNNING --(停止条件)--> FINISHED
RUNNING --(调度器抢占)--> WAITING（清空 block_table / output / num_computed_tokens / first_token_time）
FINISHED --(下一次 schedule 回收块)--> 移出 running
```

KV 记账（关键，别搞错）：

- `num_computed_tokens`：**KV 已经写入池中**的 token 个数，位置为 `0 .. num_computed_tokens - 1`。
- prefill：输入 `prompt_token_ids`（位置 `0 .. prompt_len-1`），写 KV 后引擎把它置为 `prompt_len`，并采样第 1 个输出 token 追加到 `output_token_ids`。
- decode：输入 `last_token_id`，位置为当前 `num_computed_tokens`；`ModelRunner` 写入该位置的 KV；引擎在 decode 返回后执行 `num_computed_tokens += 1`，再追加新采样 token。
- 解码第 k 步前需要的槽位数是 `num_computed_tokens + 1`（调度器按此 `ensure_capacity`）。
- 停止条件：`len(output_token_ids) >= max_tokens` → `finish_reason="length"`；采样到 `eos_token_id` 且 `ignore_eos=False` → `finish_reason="stop"`（EOS 本身保留在输出里，与 HF `generate` 一致）。满足时置 `status=FINISHED`、`finish_time=time.perf_counter()`。

### 6.3 `BlockManager`（`src/mini_infer/cache/block_manager.py`）

```python
blocks_needed(num_tokens: int) -> int                 # ceil(num_tokens / block_size)
can_allocate(num_tokens: int) -> bool                 # 空闲块能否放下一个全新序列的 num_tokens 个 token
num_new_blocks_needed(seq, num_tokens) -> int         # 已提供（骨架实现）
ensure_capacity(seq, num_tokens: int) -> None         # 只增不减；只分配缺的块
free(seq) -> None                                     # 归还 seq 全部块并清空 seq.block_table；空表安全
stats() -> BlockStats                                 # 已提供
```

- 失败原子性：块不足时抛 `OutOfBlocksError`，`seq.block_table` 与空闲池必须保持调用前状态（先检查后分配）。
- 不变量：物理块 id 不会同时出现在两个存活 block_table 中；`len(seq.block_table) == ceil(需容纳过的最大 token 数 / block_size)`。

### 6.4 `KVCachePool`（`src/mini_infer/cache/kv_pool.py`）

张量布局：`k_cache[layer, block_id * block_size + slot, kv_head, head_dim]`，`v_cache` 同形；初始化时一次性分配。

```python
write(layer_idx, block_ids: Tensor[int64], slot_offsets: Tensor[int64], k, v) -> None
read(layer_idx, block_table: list[int], num_tokens: int) -> tuple[Tensor, Tensor]
```

- `write`：token `i` 写入 `flat_idx = block_ids[i] * block_size + slot_offsets[i]`；`k/v` 形状 `[num_tokens, num_kv_heads, head_dim]`。
- `read`：按 `block_table` 的逻辑顺序 gather 前 `num_tokens` 个条目（`num_tokens` 不必是 `block_size` 的整数倍），返回 `[num_tokens, num_kv_heads, head_dim]`。
- 支持不同 `dtype` / `device`；不同 layer 互不干扰。

### 6.5 注意力（`src/mini_infer/model/attention.py`）

```python
dense_attention(query, key, value, *, causal=True) -> Tensor
    # query [num_q, num_heads, head_dim]; key/value [num_kv, num_kv_heads, head_dim]
    # GQA: num_heads 是 num_kv_heads 的整数倍时按 repeat_interleave 方式重复 K/V
    # causal: 右下对齐，query 行 i (共 num_q 行) 可看 key j 当且仅当 j <= (num_kv - num_q) + i
    #   覆盖 prefill (num_q == num_kv) 与 decode (num_q == 1) 两种情况
    # 内部用 float32 计算，返回 query.dtype

paged_attention(query, kv_pool, layer_idx, block_table, *, total_tokens, causal=True) -> Tensor
    # 从池中读取 total_tokens 个 K/V 后做注意力；v0 参考实现 = kv_pool.read + dense_attention
```

### 6.6 `ModelRunner`（`src/mini_infer/model/runner.py`）

```python
ModelRunner(config: EngineConfig)
    .encode(text) -> list[int]                 # 与 HF tokenizer(prompt).input_ids 完全一致（GPT-2 默认不加特殊 token）
    .decode_tokens(token_ids) -> str
    .eos_token_id -> int                       # GPT-2: 50256
    .vocab_size -> int                         # model.config.vocab_size (50257)
    .kv_pool: KVCachePool                      # num_layers/kv_heads/head_dim 由 HF config 推出，num_blocks/block_size 来自 config
    .prefill(seqs) -> Tensor                   # [len(seqs), vocab] 每个序列最后一个 prompt 位置的 logits
    .decode(seqs) -> Tensor                    # [len(seqs), vocab] 每个序列下一个 token 的 logits；必须支持批处理
```

- 模型：GPT-2 124M，`eval()` + `torch.no_grad()`；加载后权重冻结；dtype/device 按 `EngineConfig`。
- 几何参数：`num_layers = hf_config.n_layer`、`num_kv_heads = hf_config.n_head`、`head_dim = hf_config.n_embd // hf_config.n_head`（GPT-2 是 12 / 12 / 64；接口按 GQA 兼容写法，为 P1 支持 Qwen 留余地）。
- `prefill(seqs)`：对每个序列运行 prompt，把第 `layer` 层的 K/V 按 `seq.block_table` 写入池（位置 `0..prompt_len-1`）；可以逐序列执行。返回 logits 的行顺序**必须与 `seqs` 一致**。
- `decode(seqs)`：输入 token 为 `seq.last_token_id`、位置为 `seq.num_computed_tokens`（引擎在调用后才 +1）；写入该位置的 KV；必须把 `len(seqs) > 1` 的批处理跑通（一次 forward 处理整个 batch 的 1 个 token）。返回行顺序与 `seqs` 一致。
- 推荐实现路径：先用 `dense_attention` 写一个参考 `forward_token(seq, token_ids, positions)` 验证 logits 与 HF 对齐，再把每层 attention 替换成读取 `kv_pool` 的版本。任何内部组织方式都可以，外部接口不变。
- 约束：`position < 1024`（GPT-2 位置编码上限）。

### 6.7 `Scheduler`（`src/mini_infer/engine/scheduler.py`）

```python
Scheduler(config: EngineConfig, block_manager: BlockManager)
    .waiting: deque[Sequence]
    .running: list[Sequence]                   # 按准入顺序排列
    .add(seq) -> None                          # 追加到 waiting 队尾
    .has_unfinished() -> bool                  # waiting 非空，或 running 中存在非 FINISHED 的序列
    .schedule() -> SchedulerOutput             # prefill_seqs / decode_seqs，同一序列不会同时出现在两边
```

`schedule()` 每次调用 = 一个引擎迭代，按顺序执行：

1. **回收**：把 `status == FINISHED` 的序列从 `running` 移除并 `block_manager.free(seq)`。
2. **准入**：
   - 连续批处理模式：循环检查 `waiting[0]`，当 `len(running) < max_num_seqs` 且 `block_manager.can_allocate(seq.prompt_len)` 时：`ensure_capacity(seq, seq.prompt_len)`、`status = RUNNING`、出队、加入 `running` 与 `prefill_seqs`。队首放不下就停止（FCFS，不允许插队）。
   - 静态批处理模式（`continuous_batching=False`）：仅当回收后 `running` 为空时才准入，且同样受 `max_num_seqs` 限制；有任何 running 序列时不准入新请求。
3. **Decode**：对每个"非本步刚准入"的 running 序列，需要容量 `seq.num_computed_tokens + 1`：
   - 够 → 加入 `decode_seqs`。
   - 缺块 → **抢占** `running` 中最后面的序列（LIFO，可能是别人也可能就是当前序列）：`free` 其块、`status=WAITING`、`num_computed_tokens=0`、清空 `output_token_ids` 与 `block_table`、`first_token_time=None`、`finish_time=None`、`finish_reason=None`，从 `running` 移除并 `waiting.appendleft(victim)`，从本步候选里去掉，然后重试。
   - 若抢占到只剩当前序列仍无法分配（理论上被 `ceil(max_model_len/block_size) <= num_blocks` 排除），抛 `OutOfBlocksError`。
4. 返回 `SchedulerOutput(prefill_seqs, decode_seqs)`。

注意：抢占后序列重新 prefill，贪心解码输出不变（丢的是计算时间，不是正确性）。

### 6.8 `LLMEngine`（`src/mini_infer/engine/engine.py`）与采样

- `add_request(prompt: str | list[int], max_tokens, *, request_id=None, ignore_eos=False) -> str`：文本走 `model_runner.encode`；`list[int]` 直接作为 `prompt_token_ids`（benchmark 用，保证精确长度）。校验：prompt 非空、`max_tokens >= 1`、`prompt_len + max_tokens <= max_model_len`、`ceil(max_model_len/block_size) <= num_blocks`（不满足抛 `ValueError`）；默认 id 为 `req-0`、`req-1`…；构造 `Sequence`（`arrival_time` 在入队时取 `time.perf_counter()`）并 `scheduler.add`。引擎内部保存所有请求（`request_id -> Sequence`）供 `run()` 与 `request_metrics()` 使用。
- `sample_next_token(logits: Tensor) -> list[int]`：按行 `argmax`，返回 Python `list[int]`。
- `step() -> list[Sequence]`（返回本步变为 FINISHED 的序列）：
  1. `out = scheduler.schedule()`
  2. 若 `out.prefill_seqs`：`logits = model_runner.prefill(out.prefill_seqs)`；对每个 seq：`num_computed_tokens = seq.prompt_len`，采样 token 并追加，若 `first_token_time is None` 则记录 `time.perf_counter()`，检查停止条件。
  3. 若 `out.decode_seqs`：`logits = model_runner.decode(out.decode_seqs)`；对每个 seq：`num_computed_tokens += 1`，采样并追加（`first_token_time` 兜底记录），检查停止条件。
  4. 停止的序列：`status=FINISHED`、`finish_reason`、`finish_time=time.perf_counter()`。
- `has_unfinished_requests()`：存在未完成请求时为 True（与 `scheduler.has_unfinished()` 语义一致；全部 FINISHED 但尚未被回收的序列不算未完成）。
- `run() -> dict[str, Sequence]`：`while self.has_unfinished_requests(): self.step()`，返回所有请求（含已完成）的 dict，顺序按创建顺序。
- `request_metrics() -> list[RequestMetrics]`：对所有请求调用 `RequestMetrics.from_sequence`。
- 停止条件细节见 §6.2；`ignore_eos=True` 时即使采到 EOS 也不停止（benchmark 靠它固定输出长度）。

### 6.9 基线与 benchmark 接口

- `baselines/hf_baseline.py`：`run_serial(prompts, max_tokens, *, model_name, ignore_eos, device) -> (outputs, wall_time_s)`；`run_static_batch(..., batch_size) -> (outputs, wall_time_s)`。`prompts` 元素可为 `str` 或 token id 列表。
- `bench/workload.py`：`make_workload(pattern, num_requests, seed) -> list[RequestSpec]`（四种长度分布，见 §8.2）；`make_prompt_token_ids(spec, vocab_size, seed) -> list[int]`。
- `bench/run_bench.py`：见文件内 `run_config` docstring 的结果 JSON schema；B0/B1 的 `ttft_s` / `tpot_s` 允许为 `null`（用每请求总延迟 `latency_s`）。
- `bench/report.py`：读取多个结果 JSON，输出汇总表 + 4 张图。

## 7. 团队分工与协作约定

### 7.1 角色与任务

| 代号 | 负责模块 | 代码目录 | 主要任务 |
|---|---|---|---|
| A | 块管理器与 KV 池 | `src/mini_infer/cache/` | T1-01 BlockManager、T1-02 KVCachePool、T1-03 缓存压力测试与内存口径 |
| B | 模型适配与分页注意力 | `src/mini_infer/model/` | T2-01 dense_attention、T2-02 paged_attention、T2-03 ModelRunner 基础、T2-04 分页注意力接入与 prefill/decode |
| C | 调度器与引擎主循环 | `src/mini_infer/engine/`、`sampling.py`、`metrics.py` | T3-01 采样与 Sequence、T3-02 Scheduler、T3-03 LLMEngine、T3-04 边界用例与抢占端到端 |
| D | 基线、benchmark 与文档 | `baselines/`、`bench/`、`README.md`、`docs/` | T4-01 HF 基线、T4-02 负载生成、T4-03 benchmark runner、T4-04 汇总绘图与 README |

### 7.2 协作约定

- **模块 ownership**：每个模块有明确 owner，其他成员不直接改别人负责的目录（发现 bug 提 issue / 在群说明，由 owner 修）。
- **代码评审**：PR 需至少 1 名其他成员 approve；A 作为接口问题的默认裁决人，接口变更需全员同步。
- **提交身份**：每人用**自己的 GitHub 账号**提交自己负责的目录，commit 历史能体现分工。
- **分支与 PR**：`main` 受保护，所有改动走 PR，Squash merge；任务分支从最新 `main` 切出：`feature/t<组号>-<任务号>-<slug>`，例如 `feature/t1-01-block-manager`；PR 标题 `[T1-01] 实现 BlockManager`；描述用 `.github/pull_request_template.md` 模板。
- **提交信息**：`<type>(<scope>): <summary>`，如 `feat(cache): implement lazy block allocation`、`test(engine): add eos edge cases`、`docs: update README results`。
- **不提交**：`outputs/`、`data/`、`checkpoints/`、模型权重；`results/` 只放小的 JSON / PNG。
- **接口冻结时间**：2026-12-28。之后变更必须走接口变更流程。

### 7.3 质量门（每个 PR 合入前必须在本地通过）

```bash
uv lock --check                          # 首次提交 uv.lock 之后启用
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not model"             # 单元测试，不下载模型
```

- 涉及引擎端到端路径的 PR 额外在本地跑 `uv run pytest -m model`（会下载 GPT-2 124M，首次约 500 MB）。
- 测试驱动：骨架里的 `tests/` 是验收测试，**初始为红**；实现任务的最低验收就是让对应测试转绿。认为测试本身写错了，先按 §7.4 走接口变更，不要直接改断言凑绿。
- 新逻辑要配新测试；bug 修复要配回归测试。

### 7.4 接口变更流程

1. 在群里说明：改哪个签名、为什么、影响谁。
2. 同步修改本文档 §6 与对应任务、代码 stub、测试。
3. 至少 B/C 双方确认后在 PR 中标注 `interface-change`。

### 7.5 站会

每日站会（5 分钟，群里文字即可）：昨天做了什么 / 今天做什么 / 有无阻塞。

## 8. 具体任务清单

> 约定：每个任务都对应一个 PR；"验收"里的测试在骨架里已写好（初始红），实现后必须转绿。实施顺序建议：写/读测试 → 实现 → 跑验收 → 请求 review → 合并。

### T0-01 仓库骨架（已完成，2026-12-22）

- 已交付：目录结构、`pyproject.toml`、`.gitignore`、CI、PR 模板、接口 stub、验收测试、任务书与实验计划。
- 待全员做：填 README 分工表；本地 `uv sync --dev` 成功；在群内确认角色。

### 成员 A：缓存层

#### T1-01 BlockManager（无依赖）

- **文件**：`src/mini_infer/cache/block_manager.py`
- **测试**：`tests/test_block_manager.py`
- **步骤**：
  1. 实现 `blocks_needed`：向上取整，`0` 个 token 需要 `0` 块。
  2. 实现 `can_allocate`：`num_free_blocks >= blocks_needed(num_tokens)`。
  3. 实现 `ensure_capacity`：先算 `missing = num_new_blocks_needed(seq, num_tokens)`，若 `missing > num_free_blocks` 直接抛 `OutOfBlocksError`（此时不修改任何状态）；否则从空闲池弹出 `missing` 个块追加到 `seq.block_table`。
  4. 实现 `free`：把 `seq.block_table` 中每个块归还空闲池，清空列表；空表时直接返回。
  5. 跑 `uv run pytest tests/test_block_manager.py -v`。
- **验收**：`tests/test_block_manager.py` 全绿；ruff 通过；PR 描述附 pytest 输出。

#### T1-02 KVCachePool（无依赖）

- **文件**：`src/mini_infer/cache/kv_pool.py`
- **测试**：`tests/test_kv_pool.py`
- **步骤**：
  1. 实现 `write`：`flat = block_ids * block_size + slot_offsets`；把 `k/v` 写入 `k_cache[layer_idx]` / `v_cache[layer_idx]` 的 `flat` 行（可用 `index_copy_` 或展平后的索引赋值；注意 int64 dtype 与 device）。
  2. 实现 `read`：`num_blocks_used = ceil(num_tokens / block_size)`；取 `block_table[:num_blocks_used]` 对应的块（`k_cache[layer_idx][ids]` → `reshape(-1, kv_heads, head_dim)[:num_tokens]`）。
  3. 跑 `uv run pytest tests/test_kv_pool.py -v`。
- **验收**：`tests/test_kv_pool.py` 全绿；ruff 通过。

#### T1-03 缓存层压力/性质测试与内存口径（依赖 T1-01、T1-02）

- **文件**：新增 `tests/test_cache_stress.py`；更新本文档 §5.3 若发现数值错误
- **内容**：
  1. 随机化操作序列（固定 seed）：多序列交替 `ensure_capacity` / `free`，断言：任何时刻存活 block_table 内无重复块 id；`used_blocks + free_blocks == num_blocks`；释放后全部归还。
  2. `dtype=float16`、`torch.bfloat16` 下 `KVCachePool` 写入读出形状与数值（注意 bf16 容差）。
  3. 多序列交错读写同一 `KVCachePool` 的各层，确认互不覆盖。
  4. 复核 §5.3 的 `bytes_per_token` 公式与 GPT-2 默认配置下的池内存（可用 `k_cache.numel() * k_cache.element_size()` 实测并断言与公式一致）。
- **验收**：`uv run pytest -m "not model"` 全绿；PR 附实测内存字节数与 §5.3 对照。

### 成员 B：模型与分页注意力

#### T2-01 dense_attention（无依赖）

- **文件**：`src/mini_infer/model/attention.py`
- **测试**：`tests/test_attention.py::test_dense_attention_matches_naive_mha_and_gqa`、`::test_dense_attention_decode_case`
- **步骤**：
  1. GQA：`num_kv_heads != num_heads` 时把 K/V 沿 head 维 `repeat_interleave(num_heads // num_kv_heads, dim=1)`。
  2. scores：`einsum("qhd,khd->hqk", q, k) / sqrt(d)`，内部转 float32。
  3. causal 掩码按右下对齐：`j <= (num_kv - num_q) + i`，用 `tril(diagonal=num_kv - num_q)`；被屏蔽位置填 `-inf`。
  4. softmax（dim=-1）后与 V 相乘，返回 `query.dtype`。
- **验收**：上述两个测试转绿（注意 `test_attention.py` 中依赖 `KVCachePool` 的用例需要等 T1-02）。

#### T2-02 paged_attention（依赖 T1-02、T2-01）

- **文件**：`src/mini_infer/model/attention.py`
- **测试**：`tests/test_attention.py::test_paged_attention_prefill_equals_dense`、`::test_paged_attention_decode_equals_dense`
- **步骤**：v0 直接 `k, v = kv_pool.read(layer_idx, block_table, total_tokens)` 再 `return dense_attention(query, k, v, causal=causal)`；在实现里写清为什么 `total_tokens` 包含本步新写入的 token。
- **验收**：两个 paged 测试转绿；`tests/test_attention.py` 全绿。

#### T2-03 ModelRunner 基础：加载、tokenizer 与 KV 池（无依赖）

- **文件**：`src/mini_infer/model/runner.py`
- **内容**：
  1. `_load_tokenizer`：`GPT2TokenizerFast.from_pretrained(config.model_name)`。
  2. `_load_model`：`GPT2LMHeadModel.from_pretrained(config.model_name)`，`eval()`，`requires_grad_(False)`，按 `config.dtype` / `config.device` 转换。
  3. `_build_kv_pool`：从 `model.config` 推出 `num_layers`、`num_kv_heads`、`head_dim`，建 `KVCachePool(num_blocks=config.num_blocks, block_size=config.block_size, dtype=..., device=...)`。
  4. `encode` / `decode_tokens` / `eos_token_id` / `vocab_size`；`encode` 结果必须等于 `tokenizer(prompt).input_ids`（GPT-2 无特殊 token；`add_special_tokens=False` 与默认一致，写测试确认）。
  5. `_install_paged_attention` 暂可留空（T2-04 填），`prefill` / `decode` 暂 NotImplementedError。
- **自测**：新增 `tests/test_model_runner.py`（加 `pytestmark = pytest.mark.model`）：encode/decode 往返、eos=50256、vocab、kv_pool 形状与元素字节数。
- **验收**：`uv run pytest -m model tests/test_model_runner.py` 全绿；ruff 通过。

#### T2-04 分页注意力接入 GPT-2 + prefill/decode（依赖 T2-02、T2-03）

- **文件**：`src/mini_infer/model/runner.py`（必要时新增 `runner` 内部辅助模块）
- **内容**：
  1. 参考路径：先不替换任何模块，手工逐层跑 GPT-2 的 embedding → block（attention 用 `dense_attention` 对完整序列算，位置从 0 开始）→ ln_f → lm_head，验证 logits 与 `GPT2LMHeadModel` 前向结果 `max abs diff < 1e-4`（fp32）。把这步写成测试 `tests/test_runner_logits.py`（marker `model`）。
  2. 替换 attention：每层的 q/k/v 由 HF 的 `c_attn` 产出；把 K/V（按 head 拆开）用 `kv_pool.write` 写到 `seq.block_table` 对应槽位（位置 `p` → block `block_table[p // bs]`，槽 `p % bs`），再调 `paged_attention`；输出经 `c_proj` 回到隐状态。GPT-2 的 causal mask 已由 `paged_attention(causal=True)` 统一处理。
  3. `prefill(seqs)`：逐序列执行（prompt 位置 `0..prompt_len-1`），返回 `[len(seqs), vocab]` 最后位置 logits；`decode(seqs)`：一次 forward 处理整个 batch（每序列 1 个 token，位置 `seq.num_computed_tokens`），返回 `[len(seqs), vocab]`。
  4. 测试：`tests/test_runner_paged.py`（marker `model`）——对同一 prompt 的前向结果在分页与 HF 之间 logits 对齐；连续两步 decode 与 HF 参考对齐；`len(seqs)=2` 的 decode 行顺序正确。
- **验收**：`uv run pytest -m model tests/test_runner_logits.py tests/test_runner_paged.py` 全绿；ruff 通过。
- **风险提示**：不同 transformers 版本的 GPT-2 模块命名可能不同，以 `uv.lock` 固定的版本为准；如果 patch 过于脆弱，可以在 `ModelRunner` 内直接实现 GPT-2 block 的前向并加载 HF 权重（接口不变）。

### 成员 C：调度器与引擎

#### T3-01 Sequence 工具与贪心采样（无依赖）

- **文件**：`src/mini_infer/sampling.py`、`src/mini_infer/engine/sequence.py`（只补测试，不改语义）
- **内容**：
  1. 实现 `sample_next_token(logits)`：`logits.argmax(dim=-1).tolist()`（先 detach/cpu）。
  2. 新增 `tests/test_sampling.py`：argmax 正确、batch 多行；`Sequence.last_token_id` 在有/无输出 token 时的行为。
- **验收**：`uv run pytest tests/test_sampling.py -v` 全绿；ruff 通过。

#### T3-02 Scheduler（依赖 T1-01）

- **文件**：`src/mini_infer/engine/scheduler.py`
- **测试**：`tests/test_scheduler.py`（5 个用例）
- **步骤**：按 §6.7 的四步策略实现 `add`、`has_unfinished`、`schedule`；抢占时用 `waiting.appendleft(victim)` 保证被抢占序列重新准入的优先级（注意它被放回队首后，本步不会再被准入，因为准入阶段已结束）。
- **验收**：`uv run pytest tests/test_scheduler.py -v` 全绿；ruff 通过。

#### T3-03 LLMEngine（依赖 T2-04、T3-01、T3-02）

- **文件**：`src/mini_infer/engine/engine.py`、`src/mini_infer/metrics.py`（可补辅助函数）、`tests/test_engine_equivalence.py`
- **内容**：按 §6.8 实现 `add_request`（含参数校验）、`has_unfinished_requests`、`step`、`run`、`request_metrics`；正确记录 `first_token_time` / `finish_time`；处理 `ignore_eos`。
- **验收**：
  - `uv run pytest -m model tests/test_engine_equivalence.py -v` 全绿（含 block_size=4 / 16 与连续批处理一致性）。
  - `uv run python -m mini_infer.cli --prompt "Once upon a time" --max-tokens 16` 输出可读文本。
  - `uv run pytest -m "not model"` 全绿。

#### T3-04 引擎边界用例与抢占端到端（依赖 T3-03）

- **文件**：新增 `tests/test_engine_edge_cases.py`（`pytestmark = pytest.mark.model`，用短 prompt / 小 `max_tokens` 控制耗时）
- **内容**：
  1. `add_request` 校验：空 prompt、`max_tokens<1`、超 `max_model_len`、超块池容量 → `ValueError`。
  2. `ignore_eos=True` 时输出长度严格等于 `max_tokens`（可用 prompt 诱导 EOS 或直接构造含 EOS 的 logits 单测 `step` 逻辑）。
  3. 多个不同长度请求并发时，每个请求输出 = 单独串行运行的输出（贪心）。
  4. 小 `num_blocks` 强制触发抢占的端到端用例：所有请求都能正常完成，输出与不抢占时一致。
  5. `request_metrics()` 的 TTFT/TPOT 非负、字段完整。
- **验收**：`uv run pytest -m model tests/test_engine_edge_cases.py -v` 全绿。

### 成员 D：基线、benchmark 与文档

#### T4-01 HuggingFace 基线（无依赖）

- **文件**：`baselines/hf_baseline.py`
- **内容**：
  1. 实现 `run_serial`（B0，batch=1 逐条 `generate`，贪心）与 `run_static_batch`（B1，按 `batch_size` 静态分批，一批全部结束才下一批；左侧 padding + attention mask + `max_new_tokens`，切掉 padding）。两者都返回 `(outputs, wall_time_s)`。
  2. `ignore_eos=True`：临时把 `eos_token_id` 置空（`generate(..., eos_token_id=None)`），EOS 仍可作为普通 token 被贪心选中但不触发停止，与引擎语义一致；配合 `max_new_tokens=max_tokens` 保证输出长度恰为 `max_tokens`。在代码注释与报告里写明采用的技巧。
  3. `prompts` 支持 `str` 与 token id 列表（后者用 `torch.tensor` 直接输入，不经过 tokenizer）。
  4. 新增 `tests/test_baselines.py`（marker `model`）：短 prompt 下 B0 输出与 `hf_greedy` 一致；`ignore_eos=True` 长度精确；B1 输出与 B0 一致。
- **验收**：`uv run pytest -m model tests/test_baselines.py -v` 全绿。

#### T4-02 负载生成（无依赖）

- **文件**：`bench/workload.py`
- **内容**：按 §9.2 的四类长度分布实现 `make_workload` 与 `make_prompt_token_ids`（用独立 `random.Random(seed)` 或 `numpy.random.default_rng(seed)`，同一 seed 结果确定）；保证 `prompt_len + output_len <= 1024`。
- **测试**：新增 `tests/test_workload.py`：同 seed 结果相同、不同 seed 不同、范围与上界约束、四种 pattern 都能生成且 `num_requests` 数量正确。
- **验收**：`uv run pytest tests/test_workload.py -v` 全绿。

#### T4-03 benchmark runner（依赖 T2-04、T3-03、T4-01、T4-02）

- **文件**：`bench/run_bench.py`
- **内容**：实现 `run_config` 支持 B0 / B1 / E1 / E2 四种配置（E1：`continuous_batching=False`；E2：`continuous_batching=True`，`max_num_seqs` 取参数）；进度与统计：`wall_time_s`、`total_output_tokens`、`throughput_tok_s`、分位数、`peak_used_blocks`、`avg_block_utilization`、`fragmentation_rate`（定义见 §9.1）、`per_request` 列表；按 docstring 的 schema 输出 JSON。
- **关键一致性检查**：同一 workload、`ignore_eos=True` 下，E1 与 E2 全部请求的 `output_token_ids` 必须与 B0 逐请求一致（可在 `tests/test_bench_consistency.py`（marker `model`）里用极小 workload 断言）。
- **验收**：
  - `uv run python -m bench.run_bench --config E2 --pattern uniform --num-requests 8 --max-num-seqs 4 --num-blocks 128 --out results/bench/smoke_E2.json` 产出合法 JSON（字段齐全、无 NaN）。
  - 四种配置在 smoke workload 上都能跑完，输出一致。
  - `tests/test_bench_consistency.py` 全绿。

#### T4-04 汇总绘图与 README 实验章节（依赖 T4-03）

- **文件**：`bench/report.py`、`README.md`、本文档 §9（记录最终实验配置与硬件）
- **内容**：
  1. `report.py`：读入多个结果 JSON，按配置×并发输出汇总表（Markdown / CSV），画实验计划要求的 4 张图到 `--out` 目录。
  2. 按 §9 跑完整实验矩阵（Exp1–Exp5），结果放 `results/bench/*.json`，图放 `results/figures/`。
  3. 更新 README「实验结果」：填表、贴图、写明设备/模型/block_size/num_blocks/命令。
  4. 最终仓库清理：无大文件、无 outputs/data/checkpoint；README 分工表填好；参考资料与许可证完整。
- **验收**：`uv run python -m bench.report results/bench/*.json --out results/figures` 生成 4 张图；README 按验收表（§12.3）逐项打勾；在干净 clone 中按 README 命令复跑成功（由另一位成员复核并签名）。

## 9. 实验设计

### 9.1 指标定义

所有时间戳使用 `time.perf_counter()`，在引擎内部记录（`Sequence.arrival_time / first_token_time / finish_time`）。

| 指标 | 定义 |
|---|---|
| 吞吐 `throughput_tok_s` | 全部请求输出 token 总数 ÷ 整个 benchmark 的墙钟时间（从第一个请求提交到最后一个请求完成） |
| TTFT `ttft_s` | 请求到达（`add_request` / `arrival_time`）到第一个输出 token 产生的时间 |
| TPOT `tpot_s` | `(finish_time - first_token_time) / (output_len - 1)`；`output_len <= 1` 记 0 |
| 延迟 `latency_s` | `finish_time - arrival_time`（基线与引擎都报） |
| 汇总方式 | 报告 mean、p50、p95；每个配置重复 3 次取均值，必要时报标准差 |
| 块利用率 `avg_block_utilization` | 每个解码步的 `used_blocks / num_blocks` 在整个运行期间的平均；以及 `peak_used_blocks` |
| 碎片率 `fragmentation_rate` | 按请求计算 `(len(block_table) * block_size - num_computed_tokens) / (len(block_table) * block_size)`，在请求完成时采样，再对请求取平均（表示已分配块中未用槽位的比例） |
| 准入/抢占统计 | 因块不足未被准入的调度次数、发生抢占的次数（可在 E1/E2 的 per_request 或全局字段附加，加分项） |

B0 / B1（HF `generate`）无法直接给出每请求 TTFT/TPOT，`ttft_s` / `tpot_s` 填 `null`，用 `latency_s` 与吞吐对比；在报告中说明。

### 9.2 负载（`bench/workload.py`）

离线负载：所有请求在开始时一次性 `add_request`。`ignore_eos=True`，输出长度严格等于 `output_len`。prompt 用固定 seed 的随机 token id（`make_prompt_token_ids`）构造，避免 tokenizer 长度抖动。

| pattern | prompt_len | output_len | 用途 |
|---|---|---|---|
| `uniform` | U[64, 256] | U[64, 256] | 默认混合负载 |
| `short_in_long_out` | U[16, 64] | U[256, 512] | decode 占主导，最能体现连续批处理 |
| `long_in_short_out` | U[512, 768] | U[16, 64] | prefill 占主导，短输出很快腾出位置 |
| `mixed` | 以上三者随机混合 | — | 综合负载 |

所有模式满足 `prompt_len + output_len <= 1024`。`num_requests` 默认 64（CPU 上太慢可降到 32，但所有配置必须用同一负载并在报告中写明）。

### 9.3 对照配置

| 代号 | 实现 | 调度 | KV 缓存 |
|---|---|---|---|
| B0 | HF `generate`（`baselines.run_serial`） | 逐条串行（batch=1） | HF 默认（每请求动态增长连续张量） |
| B1 | HF `generate`（`baselines.run_static_batch`） | 静态批处理，批大小 = max_num_seqs | 同上 |
| E1 | mini-infer，`continuous_batching=False` | 静态批处理（整批结束后才换下一批） | 分页 KV Cache |
| E2 | mini-infer，`continuous_batching=True` | 连续批处理（每步重组 batch） | 分页 KV Cache |

解读要点：

- E1 vs E2：只差调度策略 → 连续批处理收益。
- B1 vs E1：都静态批处理，差异来自 KV 管理与实现方式（分页池 vs HF 连续缓存）→ 分页收益与碎片对比。
- B0 vs 其余：批处理本身的收益。

注意：本实现用 PyTorch gather 读 KV，绝对性能无法与 vLLM 的定制 kernel 相比；报告重点放在**相对提升趋势与机制差异**，并分析 gather 拷贝开销。

### 9.4 实验矩阵与产出

结果文件放 `results/bench/`，图表放 `results/figures/`；每个结果 JSON 内嵌配置、设备、seed，**不要**提交 `outputs/` 里的原始日志。

#### Exp1 正确性（自动测试，不是跑分）

- `uv run pytest -m model`：`test_engine_equivalence.py`（与 HF 逐 token 一致，block_size=4 / 16）、`test_bench_consistency.py`（E1/E2 与 B0 输出一致）。
- 产出：测试通过的终端截图或日志摘录写进 README。

#### Exp2 并发扫描（核心图）

- `pattern=mixed`，`num_requests=64`，`num_blocks=512`，`block_size=16`。
- `max_num_seqs` ∈ {1, 2, 4, 8, 16}，B1/E1/E2 都扫；B0 只跑 batch=1 一点。
- 产出：`throughput_vs_concurrency.png`、`ttft_vs_concurrency.png`；README 主表取 `max_num_seqs=8` 一行。
- 预期趋势：E2 吞吐随并发上升并在中等并发超过 E1；E1 在长输出请求处出现"长尾等待"。

#### Exp3 长度分布

- 三种 pattern（`uniform` / `short_in_long_out` / `long_in_short_out`），`max_num_seqs=8`，`num_requests=32`，B0/B1/E1/E2 全跑。
- 产出：`length_patterns.png`（每组 pattern 下四配置吞吐对比）；报告里解释为什么 `short_in_long_out` 连续批处理收益最大、`long_in_short_out` 收益最小。

#### Exp4 block_size 消融

- E2，`pattern=mixed`，`max_num_seqs=8`，`block_size` ∈ {4, 8, 16, 32}（`num_blocks` 固定 512，注意此时总槽位数随 block_size 变化，报告里注明）。
- 指标：吞吐、碎片率、`per_request` 正确性（输出必须与 block_size=16 一致）。
- 产出：`fragmentation_and_blocks.png` 中 fragments 子图；结论：block 越小碎片越少但块表更大、gather 次数更多。

#### Exp5 受限块池与抢占

- E2，`pattern=mixed`，`max_num_seqs=8`，`num_blocks` ∈ {64, 128, 256, 512}；同时记录是否触发抢占、未准入次数（若在 T4-03 实现统计）。
- 重点：全部请求最终完成且输出与 `num_blocks=512` 时一致；报告里描述低预算下的现象（准入阻塞、抢占重算）。

#### 图表清单（文件名固定，`bench/report.py` 输出）

| 文件 | 内容 |
|---|---|
| `throughput_vs_concurrency.png` | x=并发，y=吞吐；E2/E1/B1 三条线，B0 参考点 |
| `ttft_vs_concurrency.png` | x=并发，y=TTFT（mean 与 p95） |
| `fragmentation_and_blocks.png` | 左：各 block_size 的碎片率；右：各配置块利用率 / 峰值块数 |
| `length_patterns.png` | 三种长度分布下四配置吞吐对比（分组柱状图） |

每张图必须有标题、坐标轴标签与单位、图例；颜色在深浅色背景下都可读。

### 9.5 实验记录规范

- 每个结果 JSON 或同目录 `results/README.md` 记录：日期、git commit、模型、设备（如 Apple M1 16GB / CPU）、`num_requests`、`num_blocks`、`block_size`、`max_num_seqs`、重复次数。
- 每个配置重复 3 次（不同 seed 或相同 seed 重复均可，写明），README 报均值；波动 > 10% 时在报告里讨论。
- 跑正式实验前先跑一次 `--num-requests 8` 的 smoke test，确认输出正确、JSON schema 完整。
- 实验周期固定为 W1（12-30 ~ 1-01），实验代码（bench、report）冻结后不再改指标口径。

## 10. 交付物清单

| 类别 | 交付物 | 位置 | 负责人 |
|---|---|---|---|
| 源码 | 缓存层、模型层、引擎层、基线、benchmark 与绘图代码 | `src/`、`baselines/`、`bench/` | A / B / C / D |
| 测试 | 单元测试与端到端等价性、一致性、边界用例测试 | `tests/` | 各模块 owner |
| 实验数据 | 实验矩阵结果 JSON（小文件） | `results/bench/` | D（必要时全员） |
| 图表 | 吞吐-并发、TTFT-并发、碎片与块、长度分布 4 张图 | `results/figures/` | D |
| 文档 | README（分工、背景、设计、命令、结果、参考、许可证） | `README.md` | D |
| 文档 | 任务书（本文档，含原项目计划、任务清单、实验设计） | `docs/03-project-task-book.md` | 全员 / D |
| 发布 | 公开 GitHub 仓库、全部 PR 合并至 `main`、tag `v0.1` | 远程仓库 | 全员 |
| 提交 | Moodle 提交仓库链接（截止 1-06 23:59） | Moodle | 全员 |

## 11. 进度计划与里程碑

| 日期 | 里程碑 / 检查点 | 检查方式 |
|---|---|---|
| 12-22 | 骨架与任务书评审通过；角色认领；各成员本地 `uv sync --dev` 成功 | 群内确认，任务书填写姓名 |
| 12-24 | A: T1-01/02；B: T2-01/02；C: T3-01；D: T4-01/02 完成 | 对应测试各自转绿 |
| 12-26 | `pytest -m "not model"` 全绿；B: T2-03；C: T3-02 完成 | 在 `main` 上执行 |
| 12-28 | 端到端对齐通过 `pytest -m model`；C: T3-03 完成；**接口冻结** | `main` 上全量测试 |
| 12-31 | E1/E2 跑通、CLI 可演示；D: T4-03；A/B: T1-03、T2-04 完成 | smoke benchmark JSON |
| 1-01 | 实验矩阵 Exp1–Exp5 跑完 | `results/bench/` 文件齐全 |
| 1-03 | 全部任务完成，README 与文档收尾，仓库清理 | 验收表逐项自查 |
| 1-04 | 干净 clone 复跑验证；全部 PR 合并；打 tag `v0.1` | 另一成员复核 |
| 1-05 ~ 1-06 | 缓冲与最终检查；Moodle 提交（截止 1-06 23:59） | 链接可公开访问 |

## 12. 质量保证与验收标准

### 12.1 测试策略

- **单元测试**（`-m "not model"`，秒级）：`BlockManager`、`KVCachePool`、`dense_attention`、`paged_attention`、`Scheduler`、采样、负载生成、缓存压力性质测试。
- **模型测试**（`-m model`，首次下载 GPT-2 约 500 MB）：tokenizer/模型加载、logits 对齐、分页前向与 decode、HF 基线、引擎与 HF 逐 token 等价（`block_size=4/16`）、E1/E2 与 B0 输出一致、抢占与边界用例。
- **端到端验收**：CLI demo、benchmark smoke test、完整实验矩阵、报告绘图、干净 clone 复跑。

### 12.2 质量门

见 §7.3。每个 PR 合入前必须通过 ruff check、ruff format check、`pytest -m "not model"`；端到端相关 PR 额外跑 `pytest -m model`。

### 12.3 最终验收（Definition of Done）

在**新目录**按顺序执行并全部通过：

```bash
git clone <仓库链接> mini-infer && cd mini-infer
uv sync --locked --dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run python -m mini_infer.cli --prompt "Once upon a time" --max-tokens 32
uv run python -m bench.run_bench --config E2 --pattern mixed \
    --num-requests 64 --max-num-seqs 8 --num-blocks 512 \
    --out results/bench/E2_mixed_c8.json
uv run python -m bench.report results/bench/*.json --out results/figures
```

- [ ] 测试与 ruff 全绿，CI 绿色。
- [ ] 与 HF 贪心对齐测试通过（block_size=4 与 16 输出一致）。
- [ ] 连续批处理一致性测试通过（E2 与 B0 逐请求输出一致）。
- [ ] 四组对照实验完成：吞吐、TTFT、TPOT、碎片率、峰值块数有表有图。
- [ ] README 包含：组员姓名/学号/分工、选题背景、系统设计、环境与命令、实验结果（图/表）、参考资料、许可证与来源。
- [ ] 仓库清理：无数据集、权重、`outputs/`；`results/` 只有小 JSON/PNG。
- [ ] 仓库 public，主分支可运行，Moodle 已提交链接。

## 13. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| 替换 HF GPT-2 attention 时遇到版本 / hook 问题 | 阻塞模型层与端到端对齐 | 锁定 `uv.lock`；若 patch 不稳，B 可直接复刻 GPT-2 block 的 forward 并复用 HF 权重加载（接口不变） |
| MPS 个别算子不支持 | 设备相关失败 | 默认 `cpu`；提交前所有实验在同一设备上跑并在 README 注明 |
| gather 实现慢，benchmark 耗时 | 实验跑不完 | 调小 `num_requests` / 序列长度；报告只比较相对提升并分析开销来源 |
| 期末冲突导致进度延迟 | 里程碑顺延 | 12-26 单测全绿、12-28 接口冻结；提前把未完成项降级为 P1 |
| 成员临时掉队 | 任务缺口 | 接口与验收标准已文档化，可补位；每人对自己模块做 5 分钟 walkthrough |
| 模型权重与缓存噪声 | 首次运行失败 | 提前配置 HF 镜像或离线缓存；不把权重、缓存提交进仓库 |

### 13.1 常见坑与提示

- **`num_computed_tokens` 差一**：prefill 后是 `prompt_len`；decode 调用 `ModelRunner` 时位置用当前值，返回后引擎才 `+1`。调度器为 decode 预留容量用 `num_computed_tokens + 1`。
- **HF 对齐细节**：tokenizer 不要加特殊 token；贪心用 `do_sample=False`；EOS 是否留在输出里两边要一致（本项目保留 EOS 在输出中）。
- **`ignore_eos`**：GPT-2 随机 token id 也可能抽到 EOS（50256），benchmark 必须用 `ignore_eos=True` 才能得到精确长度。
- **MPS**：部分 gather / 索引写入在 MPS 上可能有兼容问题；默认 `cpu`，不要因为设备问题卡住接口实现。
- **测试初始为红**：先跑一遍看失败原因，确认失败是 `NotImplementedError` 而不是测试本身写错。
- **超时**：`pytest -m model` 会下载 GPT-2（首次约 500 MB），教室 / 宿舍网络差时先挂好 Hugging Face 镜像或离线缓存。

## 14. 考核与评分参考

| 维度 | 主要考察点 | 建议权重 |
|---|---|---|
| 正确性 | 与 HF 贪心输出逐 token 一致；不同 `block_size` 输出不变；E1/E2 与 B0 一致 | 30% |
| 机制实现 | 分页 KV Cache 与连续批处理的完整性：准入、回收、抢占、块表不变量、静态批处理消融开关 | 30% |
| 实验与分析 | 四配置对照完整；指标口径清晰；图表规范；对连续批处理收益、长度分布差异、碎片与 gather 开销的解释合理 | 25% |
| 工程与协作 | 测试覆盖与 CI；PR / 评审记录体现分工；README 与文档质量；干净 clone 可复跑 | 15% |

> 以上权重为团队内部自查参考；最终成绩以课程评分标准为准。

## 15. 参考与合规

### 15.1 参考资料

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023. <https://arxiv.org/abs/2309.06180>
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022. <https://www.usenix.org/conference/osdi22/presentation/yu>
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019；模型与 tokenizer 来自 Hugging Face `openai-community/gpt2`。
- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022. <https://arxiv.org/abs/2205.14135>

### 15.2 许可证与合规

- PyTorch：BSD-3-Clause；HuggingFace Transformers：Apache-2.0；NumPy：BSD-3-Clause；Matplotlib：Matplotlib License。
- GPT-2 权重与 tokenizer：来源为 Hugging Face 模型页 `openai-community/gpt2`，许可证以模型页标注为准（提交前核对并更新 README）。
- vLLM：仅参考其论文与公开设计，不复制其代码（仓库许可 Apache-2.0）。
- 仓库中不提交模型权重、数据集与原始运行日志；遵守课程学术诚信要求，引用外部代码与资料需注明来源。
