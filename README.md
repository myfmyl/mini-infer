# mini-infer

用纯 PyTorch 从零实现的迷你 LLM 推理引擎：**分页 KV Cache（PagedAttention）+ 连续批处理（continuous batching）**。  
2026 年《大模型技术基础》课程大作业。

> 当前状态：缓存层、模型基础、调度器、基线/benchmark 工具链已合并；待完成 T2-04 分页注意力接入、T3-03 引擎主循环、T3-04 边界用例，以及 Exp1–Exp5 实验数据与 README 结果章节。项目目标、任务分工与接口见 [`docs/03-project-task-book.md`](docs/03-project-task-book.md)。

## 组员与分工

| 姓名 | 学号 | GitHub | 负责模块 | 代码目录 |
|---|---|---|---|---|
| 慕杨帆 | 241250072 | @myfmyl | 块管理器与 KV 池 | `src/mini_infer/cache/`、`tests/test_block_manager.py`、`tests/test_kv_pool.py` |
| 刘子桁 | 241250092 | @Klay-Heng | 模型适配与分页注意力 | `src/mini_infer/model/`、`tests/test_attention.py` |
| 周立涛 | 241250098 | @ill-cypress | 调度器与引擎主循环 | `src/mini_infer/engine/`、`src/mini_infer/sampling.py`、`tests/test_scheduler.py` |
| 郭启涵 | 241250041 | @QIHAN-se | 基线、benchmark 与文档 | `baselines/`、`bench/`、`README.md`、`docs/` |

## 选题背景

大模型自回归解码（decode）是显存带宽受限的，而工程上最浪费的资源是 KV Cache 显存：朴素实现为每个请求按最大长度预分配一整块连续缓存，实际输出长度不可预测，造成大量内部/外部碎片；传统批处理又要等整批请求全部结束才能换下一批，短请求被长请求拖住。

本项目复现 vLLM（arXiv:2309.06180）的两项核心机制：

1. **分页 KV Cache**：把每个请求的 KV Cache 切成固定大小的 block（默认 16 token），用 block table 当"页表"，从空闲块池按需分配、用完回收。
2. **连续批处理**：调度器每生成 1 个 token 就重新组 batch，完成的请求立刻退出、排队的新请求立刻进入。

模型使用 GPT-2 124M，普通笔记本或 CPU 即可运行，不依赖 GPU。

## 系统设计

详见 [`docs/03-project-task-book.md`](docs/03-project-task-book.md)（背景、架构、设计决策、内存估算、接口契约、任务清单与实验设计）。

- `src/mini_infer/cache/`：`BlockManager`（空闲块池 + block table 分配器）与 `KVCachePool`（预分配的分页 KV 张量）。
- `src/mini_infer/model/`：`dense_attention` / `paged_attention` 与 `ModelRunner`（加载 GPT-2 权重，按 block table 读写 KV）。
- `src/mini_infer/engine/`：`Sequence` 状态、`Scheduler`（准入、连续批处理、抢占）、`LLMEngine`（迭代循环与采样）。
- `baselines/` 与 `bench/`：HuggingFace 基线、负载生成、benchmark 与绘图。

## 环境依赖与运行命令

需要 [uv](https://docs.astral.sh/uv/)；Python 3.12，依赖见 `pyproject.toml`（PyTorch、transformers、numpy、matplotlib；开发依赖 pytest、ruff）。

```bash
# 安装依赖
uv sync --dev

# 单元测试（不加载 GPT-2，秒级）
uv run pytest -m "not model"

# 端到端对齐测试（会下载 GPT-2 124M）
uv run pytest -m model

# 代码检查
uv run ruff check .
uv run ruff format --check .

# 命令行 demo
uv run python -m mini_infer.cli --prompt "Once upon a time" --max-tokens 32

# benchmark（B0/B1 可直接运行；E1/E2 需模型层与引擎合入后端到端可用）
uv run python -m bench.run_bench --config E2 --pattern mixed \
    --num-requests 64 --max-num-seqs 8 --num-blocks 512 \
    --out results/bench/E2_mixed_c8.json

# 聚合并画图：写出 summary.md / summary.csv 与 4 张图
uv run python -m bench.report results/bench/*.json --out results/figures
```

Apple Silicon 上可尝试 `--device mps`，若个别算子不支持请用默认的 `cpu`（提交前的实验统一在 README 写明的设备上跑）。

无法直连 HuggingFace 时，在运行前设置镜像（模型权重与 tokenizer 均从镜像下载到本地缓存）：

```bash
export HF_ENDPOINT=https://hf-mirror.com      # PowerShell: $env:HF_ENDPOINT = "https://hf-mirror.com"
```

## 实验口径说明

- **四种配置**：B0 = HF `generate` 逐条串行；B1 = HF `generate` 按 `max_num_seqs` 静态分批（左侧 padding + attention mask，整批结束才换下一批）；E1 = mini-infer `continuous_batching=False`（静态批处理消融）；E2 = mini-infer `continuous_batching=True`。四者都是贪心解码，同一负载下输出必须逐 token 一致（`tests/test_bench_consistency.py`）。
- **精确输出长度**：benchmark 用 `ignore_eos=True`。引擎侧采到 EOS 也不停止；HF 基线在 `generate` 时把 `eos_token_id` 置空并配合 `max_new_tokens=max_tokens`，EOS 仍可作为普通 token 被贪心选中但不会触发停止，因此输出长度恰为 `max_tokens`，且与引擎的贪心输出逐 token 一致。
- **B1 的批内长度差**：静态批处理要等批内最长的请求结束，所以每批按 `max(output_len)` 生成，再按各请求的 `output_len` 截断（贪心输出前缀稳定，截断结果与逐条生成一致）；padding 与长尾等待本身就是 B1 的成本。
- **B0 的每请求耗时**：按 `output_len` 分组逐条 `generate`，每条请求只生成自己的长度，`latency_s` 为该请求自身耗时；B1 的 `latency_s` 记为其所在批的耗时。B0/B1 不经过引擎，`ttft_s` / `tpot_s` / 块统计为 `null`。
- **块统计**：`avg_block_utilization` 为每个引擎迭代后 `used_blocks / num_blocks` 的平均；`peak_used_blocks` 为峰值；`fragmentation_rate` 在每个请求完成、块尚未回收时采样 `(已分配槽位 - num_computed_tokens) / 已分配槽位`，再对请求取平均。E1/E2 额外记录 `num_preemptions`（抢占次数）与 `num_admission_blocked_steps`（因块不足未能准入的迭代数）。
- **重复与汇总**：同一配置多次运行（不同 seed）的结果由 `bench.report` 自动按均值合并，`repeats` 列给出次数。

## 实验结果

> 待实现并跑完实验后填写；实验矩阵与指标定义见 [`docs/03-project-task-book.md`](docs/03-project-task-book.md) 第 9 节。

| 配置 | 并发 | 吞吐 (tok/s) | TTFT (s) | TPOT (s) | 碎片率 | 峰值块数 |
|---|---|---|---|---|---|---|
| B0 串行 HF generate | 1 | 待填 | — | — | — | — |
| B1 静态批处理 HF generate | 8 | 待填 | — | — | — | — |
| E1 mini-infer（分页 + 静态批处理） | 8 | 待填 | 待填 | 待填 | 待填 | 待填 |
| E2 mini-infer（分页 + 连续批处理） | 8 | 待填 | 待填 | 待填 | 待填 | 待填 |

图表（`results/figures/`）：

- `throughput_vs_concurrency.png`
- `ttft_vs_concurrency.png`
- `fragmentation_and_blocks.png`
- `length_patterns.png`

原始结果 JSON 在 `results/bench/`，复现命令与硬件信息随结果一起记录。

## 目录结构

```text
mini-infer/
├── README.md
├── pyproject.toml / uv.lock
├── docs/
│   └── 03-project-task-book.md # 项目任务书：计划、分工、接口、任务、实验与验收
├── src/mini_infer/
│   ├── config.py               # EngineConfig
│   ├── cache/                  # block_manager.py, kv_pool.py
│   ├── model/                  # attention.py, runner.py
│   ├── engine/                 # sequence.py, scheduler.py, engine.py
│   ├── sampling.py / metrics.py / cli.py
├── baselines/hf_baseline.py    # B0 / B1 基线
├── bench/                      # workload.py, run_bench.py, report.py
├── tests/                      # 单元测试 + 端到端对齐测试
└── results/                    # 实验 JSON 与图表（提交时保留小文件）
```

## 参考资料

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023. <https://arxiv.org/abs/2309.06180>
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022. <https://www.usenix.org/conference/osdi22/presentation/yu>
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019. 模型与 tokenizer 来自 Hugging Face `openai-community/gpt2`。
- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022（背景参考）。<https://arxiv.org/abs/2205.14135>

## 引用与许可证

- [PyTorch](https://github.com/pytorch/pytorch)：BSD-3-Clause
- [HuggingFace Transformers](https://github.com/huggingface/transformers)：Apache-2.0
- [NumPy](https://github.com/numpy/numpy)：BSD-3-Clause；[Matplotlib](https://github.com/matplotlib/matplotlib)：Matplotlib License
- GPT-2 权重与 tokenizer：来源为 Hugging Face 模型页 `openai-community/gpt2`，许可证以模型页标注为准（提交前核对并更新本节）。
- vLLM：仅参考其论文与公开设计，未复制其代码（仓库许可 Apache-2.0）。

## 开发约定

分支、PR、测试与质量门见 [`docs/03-project-task-book.md`](docs/03-project-task-book.md) 第 7 节。每人使用自己的 GitHub 账号提交各自负责的目录。
