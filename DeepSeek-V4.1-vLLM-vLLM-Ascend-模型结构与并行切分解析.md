# DeepSeek V4.1 在 vLLM / vLLM-Ascend 中的模型结构、并行切分与 Engram Offload

> 整理日期：2026-10-14  
> 分析范围：本地 `vllm` 与 `vllm-ascend` 当前工作树  
> vLLM 基线：`bb1438a93f8873c30176d93267d0647f8e4c7b83`  
> vLLM-Ascend 基线：`21da649d2ad31780d108c5e459367fae78f7c8ce`

## 1. 结论摘要

DeepSeek V4.1 的核心并不是传统的“标准 MLA + MoE”，而是以下几部分的组合：

1. **mHC 多流残差结构**：hidden state 同时保留多条 residual stream，由动态门控决定每个子层如何读取和写回。
2. **SWA + 分层压缩长 KV**：最近 token 走滑动窗口注意力，历史 token 被压缩，并由多个层共享。
3. **DSA 稀疏检索**：Indexer 从压缩历史中选出 Top-k token，Sparse MLA 只访问选中的长上下文位置。
4. **Shared Expert + Routed MoE**：共享专家始终参与，路由专家只激活 Top-k。
5. **Engram 静态 n-gram 记忆**：通过哈希查表获得外部静态记忆，在指定层注入 mHC residual stream。

当前代码中需要特别注意：

- TP 已用于 Attention 投影、词表、Engram 和 MoE 等模块，但不是所有权重都进行 TP 切分。
- DeepSeek V4.1 自定义 cache backend 当前明确声明 **不支持 vLLM 原生 PCP 和 DCP**。
- Ascend 当前可用的 `enable_dsa_cp` 属于旧式 DSA-CP：它切分 TP 组内的 prefill query token，但复制 KV/cache，不能等同于 DCP。
- Engram 的 Ascend offload 主要依赖 CPU pinned memory/UVA，不是 NVMe 或 SSD 按请求换入。

## 2. 模型总体结构

模型配置由 checkpoint 的 `config.json` 驱动。按仓库测试对应的 DeepSeek V4.1 Flash 配置，主要参数如下：

| 组件 | 典型配置 |
|---|---:|
| Decoder 层数 | 40 |
| Hidden size | 5120 |
| Q heads | 64 |
| KV latent 维度 | 512 |
| Q LoRA rank | 1280 |
| O LoRA rank | 1024 |
| O groups | 8 |
| SWA window | 128 |
| Index heads | 32 × 128 |
| Index Top-k | 512 |
| Routed experts | 384，激活 Top-6 |
| Shared experts | 1 |
| mHC streams | 4 |
| Engram 注入层 | 1、14 |

这些数字属于具体 checkpoint 配置，而不是全部硬编码在模型实现中。仓库内的对应测试配置位于：

- [`vllm-ascend/tests/deepseek_v41_utils.py`](../vllm-ascend-new/vllm-ascend/tests/deepseek_v41_utils.py)
- [`vllm/vllm/transformers_utils/configs/deepseek_v41.py`](../vllm-ascend-new/vllm/vllm/transformers_utils/configs/deepseek_v41.py)

### 2.1 顶层执行流程

```text
token / image embedding
        │
        ├── Engram hash lookup（仅在配置的层注入）
        │
        ▼
复制成 hc_mult 条 mHC residual streams
        │
        ▼
┌──────────────── 每个 Decoder Layer ────────────────┐
│ mHC-pre → Sparse Attention → mHC-post              │
│ mHC-pre → Router + Shared/Routed MoE → mHC-post    │
└────────────────────────────────────────────────────┘
        │
        ▼
合并 mHC streams → RMSNorm → Parallel LM Head
```

Ascend 主干 forward 位于：

- [`vllm_ascend/models/deepseek_v41/model.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py)

### 2.2 mHC 多流残差

传统 Transformer 通常只有一条 residual stream：

```text
x → Attention → residual add
x → FFN/MoE   → residual add
```

DeepSeek V4.1 的 mHC 会保留 `hc_mult` 条 hidden stream。每个子层前由 `hc_pre` 计算：

- 子层实际接收的混合输入；
- 不同 residual stream 的混合系数；
- 每条 stream 的 residual 保留比例。

子层完成后，`hc_post` 再把输出动态写回多条 stream。这样 Attention、MoE 和 Engram 不必共享单一 residual 通道。

Ascend 实现将这部分下沉为 `npu_hc_pre_v3` 和 `npu_hc_post` 融合算子，以减少中间张量和 kernel launch。

## 3. Attention、压缩 KV 与 DSA Indexer

### 3.1 Attention 数据流

```text
                     ┌── 最近 128 token：SWA KV ───────┐
hidden → Q projection                                  │
                     └── Indexer → Top-k 历史位置 ─────┤
                                                       ▼
                                           sparse MLA attention
                                                       │
                                                       ▼
                                             grouped O projection
```

其计算可简化为：

```text
q_latent  = RMSNorm(Wq_a · hidden)
Q         = Wq_b · q_latent

kv_latent = RMSNorm(Wkv · hidden)

attn_out  = SparseMLA(
    Q,
    recent_SWA_KV,
    Gather(compressed_long_KV, topk_indices)
)

output = Wo_b(Wo_a(attn_out))
```

上游 vLLM 将 `wq_a` 和 `wkv` 融合成一个 replicated projection；Ascend 为适配 NPU kernel 和多流执行，将它们显式拆开。

主要实现：

- 上游 Attention：[`vllm/models/deepseek_v41/attention.py`](../vllm-ascend-new/vllm/vllm/models/deepseek_v41/attention.py)
- Ascend Attention 投影：[`vllm_ascend/models/deepseek_v41/model.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py)
- Ascend Sparse Attention backend：[`vllm_ascend/attention/dsa_v41.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/attention/dsa_v41.py)

Ascend 会尝试将 Q/KV 投影、量化、Cube GEMM 和 Vector 运算放到不同 stream 上重叠，最终调用 `npu_sparse_flash_mla`。

### 3.2 分层压缩 KV

V4.1 不会给每一层独立保存完整长上下文 KV。除了最近 token 的 SWA cache 外，还存在两种长历史压缩方式：

- **C2**：相邻两个 token 压缩为一个历史 token，长 KV 序列长度约减半。
- **C1**：不缩短 token 数，但将历史表示投影为压缩 latent。

当前配置的 source/cache 拓扑如下：

| Decoder 层 | 长 KV source | Index source | 压缩方式 |
|---|---:|---:|---|
| 0–1 | 无，仅 SWA | 无 | — |
| 2–7 | 2 | 2 | C2 |
| 8–13 | 8 | 8 | C2 |
| 14–19 | 14 | 14 | C2 |
| 20–23 | 20 | 20 | C1 |
| 24–27 | 20 | 24 | C1 |
| 28–31 | 20 | 28 | C1 |
| 32–35 | 20 | 32 | C1 |
| 36–39 | 20 | 36 | C1 |

这意味着 layer 20 之后的多个层共享 layer 20 产生的长 KV latent，但可以在 layer 24、28、32、36 重建各自的 Index key。

### 3.3 Indexer 与两级候选筛选

Indexer 使用低维 Q/K 对历史压缩 token 打分，可简化为：

```text
Q_index = Wq_index(hidden)
K_index = Wk_index(compressed_latent)

score(position)
  = Σ_head weight_head × ReLU(Q_head · K_head)

indices = TopK(score, k=512)
```

layer 20 还承担 coarse candidate source：

1. 先按 block 选择约 2048 个候选 token；
2. 后续 Index layer 只在候选集合中重新打分；
3. 最终精筛到约 512 个位置供 Sparse MLA 使用。

这样可以避免每层对全部历史 token 做完整 Index 计算。

Ascend Indexer 位于：

- [`vllm_ascend/models/deepseek_v41/indexer.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py)

Indexer 的所有 heads 会复制到每个 TP rank，使各 rank 得到相同的 Top-k indices，从而避免为 indices 增加额外 TP all-reduce。

## 4. MoE 实现与专家切分

MoE 层包括：

- 一个 replicated Router；
- 一个始终参与计算的 Shared Expert；
- 多个 Routed Experts；
- Top-k 路由、归一化和可选路由修正逻辑。

概念流程如下：

```text
hidden
  ├── Shared Expert ───────────────────────────┐
  │                                            ├── merge
  └── Router → Top-k experts → Routed Experts ┘
```

启用 Expert Parallel 时，physical experts 会按 EP rank 分配。vLLM 的 EP group 可以覆盖同一 PP stage 内的 `DP × PCP × TP` ranks。Router 保持复制，以确保各 rank 对 token 的路由判断一致。

在 Sequence Parallel 模式下：

- MoE 输入 token 沿 sequence 轴分片；
- 每个 rank 处理自己的 token shard；
- 层输出再进行 gather 或 reduce-scatter；
- Shared Expert 的权重布局会针对 SP 路径做相应调整。

## 5. TP、PCP、DCP 与 DSA-CP 的区别

### 5.1 总体对照

| 并行方式 | 主要切分对象 | 是否增加 world size | KV cache | 当前 V4.1 状态 |
|---|---|---:|---|---|
| TP | 权重、Q heads、O groups、词表 | 是 | 依 Attention backend 布局 | 支持 |
| PCP | Prefill sequence/token | 是 | PCP ranks 共同处理上下文 | 原生路径不支持 |
| DCP | KV cache sequence 轴 | 否，复用 TP/PCP ranks | 真正分片 | 原生路径不支持 |
| DSA-CP | TP 组内 Prefill Q token | 否，复用 TP ranks | 完整复制 | 支持旧式开关 |

### 5.2 TP 在 V4.1 中如何切分

以 `TP=8`、64 个 Q heads、8 个 O groups 为例：

| 模块 | TP 布局 |
|---|---|
| `wq_a` | 复制，每卡完整保存 5120→1280 投影 |
| `wq_b` | Column Parallel，每卡 8 个 Q heads |
| `wkv` | 复制，每个 rank 都获得压缩 KV latent |
| `wo_a` | Column Parallel，每卡 1 个 O group |
| `wo_b` | Row Parallel，每卡产生 partial output，之后 reduce |
| Indexer | 32 个 heads 全部复制 |
| Router | 复制，保证路由一致 |
| Token embedding | 按 vocabulary 轴切成 8 份 |
| LM head | 按 vocabulary 轴切成 8 份 |
| Engram | 默认按 hash-head/bucket 轴切成 8 份 |
| Routed experts | 启用 EP 后按 EP rank 分配 physical experts |

TP 附属的 Sequence Parallel 会在 Attention 前 all-gather token、Attention 后 reduce-scatter，并让 MoE 处理 sequence shard。它仍然不是 PCP 或 DCP。

### 5.3 原生 PCP

通用 PCP 使用 MRV2/DualChunkSwap 思路：

- 一条长 prefill sequence 沿 token 轴分给多个 PCP rank；
- 每个 rank 通常处理两个 chunk，以平衡 causal attention 计算量；
- PCP 会增加实际设备数和 world size；
- 大部分模型权重在 PCP ranks 间复制；
- embedding、LM head 或部分 O projection 可以进一步与 TP×PCP 组合切分。

但是，当前 DeepSeek V4.1 的自定义 cache backend 在：

- [`vllm_ascend/attention/dsa_v41.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/attention/dsa_v41.py)

中明确让 `supports_pcp()` 返回 `False`。因此，通用 Context Parallel 文档中所说的 DSA/PCP 能力，不能直接视为当前 V4.1 backend 已经支持。

### 5.4 原生 DCP

DCP 的目标是将 KV cache 沿 sequence 轴分片到已有 TP/PCP ranks：

```text
完整 KV sequence
  rank 0: token 0, D,   2D,   ...
  rank 1: token 1, D+1, 2D+1, ...
  ...
```

它不会增加 world size，但需要：

- 对 Query 和 cache ownership 做重新组织；
- 每个 rank 只对本地 KV shard 做 Attention；
- 跨 rank 合并局部 Attention output 和 LSE；
- 正确处理 paged cache、decode 与 prefix cache。

当前 V4.1 cache layer 显式设置了 `supports_dcp = False`，因此不能通过配置直接获得 DCP 的 KV 显存节省。

### 5.5 当前可用的 DSA-CP

Ascend 的 `enable_dsa_cp` 是另一种路径：

1. 在 TP group 内切分 prefill query token；
2. 每个 rank 使用完整 Q heads 处理自己的 token shard；
3. KV 和压缩 cache 在每个 rank 上完整复制；
4. Sparse Attention 完成后执行 token-to-head 的 All-to-All 类转换；
5. 恢复为常规 TP head shard，再进入 `wo_a/wo_b`。

其实现位于：

- [`vllm_ascend/attention/context_parallel/dsa_v41_cp.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/attention/context_parallel/dsa_v41_cp.py)

因此 DSA-CP 的主要收益是降低长 prefill 的单卡计算压力；由于 KV/cache 复制，它不能提供 DCP 那样的 KV cache 容量收益。

## 6. Engram 原理

Engram 是一张超大的静态 n-gram memory table。它绕过自回归 Attention，通过 token n-gram hash 直接查找静态记忆。

```text
token ids
  → tokenizer normalization/compression
  → rolling 2/3/4-gram hash
  → 多 hash-head bucket lookup
  → 拼接查表 embedding
  → Wkv projection
  → hc_mult 个 key + 1 个共享 value
  → gate
  → 注入各条 mHC stream
```

其注入过程可以近似表示为：

```text
gate_i = sigmoid(
    signed_sqrt(
        RMSNorm(hidden_i) · key_i
    ) × channel_weight
)

hidden_i = hidden_i + gate_i × value
```

图片 token 会被 mask，避免视觉 token 被当作普通文本 n-gram 参与 hash。

主要代码：

- 通用配置：[`vllm/config/engram.py`](../vllm-ascend-new/vllm/vllm/config/engram.py)
- Ascend Engram layer：[`vllm_ascend/models/deepseek_v41/engram/layer.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/models/deepseek_v41/engram/layer.py)
- Ascend embedding table：[`vllm_ascend/models/deepseek_v41/engram/embedding.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/models/deepseek_v41/engram/embedding.py)
- Ascend host/UVA buffer：[`vllm_ascend/models/deepseek_v41/engram/npu.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/models/deepseek_v41/engram/npu.py)

## 7. Engram Offload 方案

### 7.1 方案对照

| 方案 | 表存储位置 | 优点 | 主要代价 |
|---|---|---|---|
| NPU resident | HBM | 延迟最低 | HBM 占用巨大 |
| 私有 CPU UVA | 每个 DP replica 的 pinned host RAM | 不需要逐次显式 H2D copy | host memory 随 DP 数复制 |
| DP shared-memory UVA | 同节点 DP replicas 共享一份 host backing | 节省主存，运行时无需 DP lookup 通信 | 依赖同节点、`/dev/shm` 和 UVA 注册 |
| TP×DP 分片 | 每个 TP/DP rank 保存一部分表 | 单 rank 主存最低 | 每次 lookup 引入跨 DP 数据交换 |

### 7.2 NPU resident

设置 `cpu_offload=False` 后，Engram table 直接保存在 HBM 中。每个 TP rank 只保存归属于自己的 hash-head/bucket shard，lookup 和反量化都在 NPU 上执行。

这种方式延迟最低，但 V4.1 的 Engram table 是约 200 GB 量级，通常无法全部放入 HBM。

### 7.3 私有 CPU UVA offload

Ascend CPU offload 的核心流程是：

1. 使用 `aclrtMallocHost` 分配 pinned host memory；
2. 使用 `aclrtHostRegisterV2` 注册 host memory；
3. 使用 `aclrtHostGetDevicePointer` 获取 NPU 可访问地址；
4. lookup kernel 通过 UVA 直接读取映射后的主存。

这不是“CPU 查完再 memcpy 到 NPU”，也不是从 SSD/NVMe 按请求换入。服务运行期间的 Engram 数据仍需完整驻留在主机内存。

优点：

- 实现相对直接；
- 不需要每个请求显式 H2D 搬运整个表；
- 每个 rank 只保存自己的 TP shard。

代价：

- UVA 访问延迟和带宽弱于 HBM；
- 每个 DP replica 默认保存一套相同 TP shard，DP 数越大主存复制越严重。

### 7.4 DP shared-memory UVA

同一节点内，可以让相同 TP rank、不同 DP replica 共享一份 host table：

```text
TP rank 0 / DP 0 ─┐
TP rank 0 / DP 1 ─┼── 同一份 host shard
TP rank 0 / DP 2 ─┘
```

这类方案的优势是：

- 避免每个 DP replica 都复制整份 TP shard；
- 运行时不需要像 TP×DP 分片那样进行跨 DP lookup 通信；
- 对单机多 DP replica 通常是较好的内存/通信折中。

限制包括：

- 仅适合能够共享同一 host memory backing 的进程；
- `/dev/shm` 必须有足够容量；
- 所有使用者必须正确完成 UVA 注册和地址映射；
- 跨节点 DP 无法共享同一份 backing。

### 7.5 `embedding_across_dp`：TP×DP 分片

此模式把 Engram table 从仅 TP 分片扩展为 TP×DP 分片：

1. 汇总各 DP rank 的 hash 请求；
2. 每个 table owner 查找自己拥有的 buckets；
3. 将 embedding 交换回请求 rank；
4. 再完成 TP 方向的结果拼接。

它能够把单 rank 的主存进一步除以 DP size，但每次 Engram lookup 都会引入跨 DP 通信。

适用场景：

- 单节点主存无法容纳 DP 复制后的 Engram；
- DP ranks 之间有较高带宽、较低延迟的通信链路；
- 能够接受 lookup collective 对 token latency 的影响。

### 7.6 Ascend 与 CUDA 实现差异

| 项目 | CUDA/vLLM | Ascend/vLLM-Ascend |
|---|---|---|
| 非量化表 | 依实现配置 | BF16 |
| 量化格式 | 主要为 FP8/UE8M0 路径 | INT8，group size 32，FP32 scale |
| CPU offload | UVA，并可用 CUDA stream 预取 | Host pinned/UVA 直接访问 |
| THP | 支持 `use_thp` 的私有 CPU offload 路径 | 当前 NPU 实现未接入同等 THP 路径 |
| NVMe/SSD paging | 未实现 | 未实现 |

## 8. 部署建议

以当前代码能力看，较现实的组合是：

```text
TP：切 Attention、词表以及部分 MoE 权重
EP：切 routed experts
SP：配合 TP 对 MoE token 做 sequence shard
DSA-CP：长 prefill 计算成为瓶颈时评估开启
Engram：优先考虑 CPU UVA + 同节点 DP shared memory
```

需要避免以下配置误判：

1. 开启 `enable_dsa_cp` 不会让 KV cache 按序列分片，不能获得 DCP 式 KV 显存收益。
2. `embedding_across_dp` 与 DP shared memory 是不同策略：
   - 前者节省单 rank 内存，但增加运行时通信；
   - 后者依赖同节点共享内存，通常减少通信，但无法跨节点共享。
3. 通用 vLLM/vLLM-Ascend 文档中写明某类 DSA backend 支持 PCP/DCP，不代表 V4.1 自定义 cache backend 已经支持；应以 backend 的 `supports_pcp`、`supports_dcp` 和实际 cache layer 实现为准。
4. Engram CPU offload 仍然需要大容量主机内存，不应按照磁盘 offload 估算容量或延迟。

## 9. 关键源码索引

### vLLM

- V4.1 配置：[`vllm/transformers_utils/configs/deepseek_v41.py`](../vllm-ascend-new/vllm/vllm/transformers_utils/configs/deepseek_v41.py)
- V4.1 模型：[`vllm/models/deepseek_v41/nvidia/model.py`](../vllm-ascend-new/vllm/vllm/models/deepseek_v41/nvidia/model.py)
- Attention/Indexer：[`vllm/models/deepseek_v41/attention.py`](../vllm-ascend-new/vllm/vllm/models/deepseek_v41/attention.py)
- Compressor：[`vllm/models/deepseek_v41/compressor.py`](../vllm-ascend-new/vllm/vllm/models/deepseek_v41/compressor.py)
- Engram：[`vllm/models/deepseek_v41/common/engram.py`](../vllm-ascend-new/vllm/vllm/models/deepseek_v41/common/engram.py)
- Parallel 配置：[`vllm/config/parallel.py`](../vllm-ascend-new/vllm/vllm/config/parallel.py)
- Parallel group：[`vllm/distributed/parallel_state.py`](../vllm-ascend-new/vllm/vllm/distributed/parallel_state.py)

### vLLM-Ascend

- V4.1 主模型：[`vllm_ascend/models/deepseek_v41/model.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py)
- DSA backend：[`vllm_ascend/attention/dsa_v41.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/attention/dsa_v41.py)
- DSA-CP：[`vllm_ascend/attention/context_parallel/dsa_v41_cp.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/attention/context_parallel/dsa_v41_cp.py)
- Indexer：[`vllm_ascend/models/deepseek_v41/indexer.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/models/deepseek_v41/indexer.py)
- Compressor：[`vllm_ascend/models/deepseek_v41/compressor.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/models/deepseek_v41/compressor.py)
- Cache 配置：[`vllm_ascend/models/deepseek_v41/cache_config.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/models/deepseek_v41/cache_config.py)
- Engram 目录：[`vllm_ascend/models/deepseek_v41/engram`](../vllm-ascend-new/vllm-ascend/vllm_ascend/models/deepseek_v41/engram)
- PCP Manager：[`vllm_ascend/worker/v2/pcp_manager.py`](../vllm-ascend-new/vllm-ascend/vllm_ascend/worker/v2/pcp_manager.py)

## 10. 分析边界

本文基于上述两个本地 commit 的源码静态分析，未启动模型，也未进行 NPU profiling。模型参数规模、Engram 表大小和具体层拓扑以相应 checkpoint 的 `config.json` 为最终依据；PCP/DCP 支持状态以当前 backend capability 和实际 cache 实现为准。
