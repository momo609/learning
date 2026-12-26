# Ascend 硬件感知动态投机解码方案

建议将这个功能统一命名为 **基于硬件执行成本与接受率反馈的自适应投机解码（Hardware-Aware Adaptive Speculative Decoding）**。

目前整个方案已经包含了动态草稿长度选择、自适应验证、硬件性能建模、动态计算图执行、调度资源优化，以及融合 PR #21937 的验证预算优化。

下面以本地 `spec1` 分支 `4ad09f755` 为主体，同时包含最近修改的两条检视意见。当前工作区额外存在的 Anchor Replay 功能放在最后单独介绍。

---

# 一、功能介绍

## 1.1 功能背景

投机解码通过一个计算量较小的草稿模型，一次预测多个未来 token，再由目标模型并行验证这些 token，从而减少目标模型的串行推理次数。

以 DSpark 为例，假设每轮预测 7 个 token，即 K=7。

```text
草稿模型预测

  T1    T2    T3    T4    T5    T6    T7
   ↓     ↓     ↓     ↓     ↓     ↓     ↓
  接受  接受  接受  拒绝   ×     ×     ×

目标模型最终输出

  T1    T2    T3    T4'
```

虽然草稿模型计算了 7 个 token，但最终只接受了 3 个草稿 token，再加上目标模型生成的一个纠正 token。

剩余草稿计算没有产生有效输出。

实际推理过程中，合适的 K 会受到多个因素影响。

| 影响因素 | 对投机解码的影响 |
| --- | --- |
| Batch Size | 不同并发下，计算资源利用率和算子耗时不同 |
| 草稿接受率 | 接受率越高，较长草稿通常越有价值 |
| 目标模型结构 | Dense、MoE、DSA 等模型的验证成本不同 |
| 硬件型号 | 不同 NPU 上的最优计算规模不同 |
| TP 并行度 | 多卡通信开销影响草稿和验证成本 |
| 请求内容 | 代码、数学、自然语言的预测难度不同 |
| 图执行模式 | 不同计算图的执行效率和 Padding 开销不同 |

因此，固定使用一个 K，很难在所有模型和负载下都获得最佳性能。

## 1.2 整体优化目标

当前方案通过启动阶段的硬件性能测量和运行阶段的请求反馈，动态决定三个问题。

| 决策 | 解决的问题 |
| --- | --- |
| 下一轮生成多少个草稿 token | 减少草稿模型无效计算 |
| 当前轮验证多少个草稿 token | 减少目标模型无效计算 |
| 调度和计算图如何适配变化后的 K | 将理论计算量下降转化为真实硬件收益 |

最终优化目标是：

**在单位时间内，尽可能生成更多有效输出 token。**

---

# 二、现有技术存在的问题

## 2.1 固定 K 无法适应动态负载

传统投机解码一般通过以下配置固定草稿长度。

```json
{
    "method": "dspark",
    "num_speculative_tokens": 7
}
```

整个推理过程中持续使用 K=7。

但是在不同负载下，最佳 K 可能不同。

以下为原理示例。

| 负载场景 | 固定 K | 可能更合适的 K | 原因 |
| --- | ---: | ---: | --- |
| 小并发、高接受率 | 7 | 7 | 草稿计算成本较低，长草稿能够提高单轮输出 |
| 中并发、中等接受率 | 7 | 5 | 减少部分无效预测 |
| 大并发、低接受率 | 7 | 3 | 草稿计算占用过多资源 |
| 请求逐渐结束 | 7 | 3→5→7 | Batch Size 缩小后计算成本发生变化 |

固定 K 无法根据上述变化自动调整。

## 2.2 原生 Adaptive Verification 仍存在草稿计算浪费

原生 Adaptive Verification，简称 AV，已经能够根据草稿置信度和硬件成本选择需要验证的 token 数量。

但是草稿模型仍可能按照最大 K 进行计算。

```text
原生 Adaptive Verification

草稿模型执行 K=7
┌────┬────┬────┬────┬────┬────┬────┐
│ T1 │ T2 │ T3 │ T4 │ T5 │ T6 │ T7 │
└────┴────┴────┴────┴────┴────┴────┘
  └─────────┬─────────┘  └────┬─────┘
          送入验证          丢弃
             ↓
       目标模型验证 K=4
```

虽然目标模型减少了验证计算，但草稿模型仍然计算了 7 个位置。

如果能够提前判断下一轮只需要生成 4 个草稿 token，就可以进一步减少草稿模型的计算量。

这也是当前 Physical K 功能最主要的优化来源。

## 2.3 仅根据接受率调整 K，可能导致性能下降

假设存在以下两种执行方案。

| 指标 | K=5 | K=3 |
| --- | ---: | ---: |
| 草稿耗时 | 2.0 ms | 1.9 ms |
| 目标验证耗时 | 8.0 ms | 7.8 ms |
| 单轮有效输出 | 4.5 token | 3.6 token |
| 理论吞吐 | 450 tok/s | 371 tok/s |

*以上为计算示例。*

虽然 K 从 5 降到了 3，但实际执行时间只减少了 0.3 ms，单轮输出却减少了 0.9 token，最终吞吐下降约 17.5%。

在 Ascend 平台上，由于算子切分、计算图 Padding、通信以及硬件利用率的影响，计算量减少和执行时间减少并不一定成正比。

因此，需要将实际硬件执行成本纳入 K 的选择过程。

## 2.4 动态 K 容易引入额外开销

动态调整 K 还需要解决以下工程问题。

- K 改变后，原有计算图可能无法复用。
- 不同 K 对应的输入形状、采样索引和缓冲区布局不同。
- 调度器可能仍然按照最大 K 预留资源。
- K 频繁切换会增加调度和图执行开销。
- 草稿缩短后，无法直接获得后续位置的真实接受情况。
- CPU 与 NPU 之间的同步可能抵消计算收益。

目前 `spec1` 中的相关实现，主要就是围绕这些问题展开。

---

# 三、整体技术方案

## 3.1 总体架构

```mermaid
flowchart TB
    A[用户配置最大K、最小K及自动调优] --> B[启动阶段硬件性能测量]

    B --> C[不同K的草稿执行成本表]
    B --> D[目标模型验证成本表]

    E[当前请求批次] --> F[获取草稿置信度]
    F --> G[估计各位置的接受概率]

    C --> H[候选K收益评估]
    D --> H
    G --> H

    H --> I[生成物理K推荐值]
    I --> J[Scheduler动态K控制器]

    J --> K[选择下一轮实际草稿长度]
    K --> L[匹配对应宽度的ACL Graph]
    L --> M[草稿模型实际执行]

    M --> N[Adaptive Verification]
    D --> N
    N --> O[验证预算容差优化]
    O --> P[目标模型验证]
    P --> Q[最终输出Token]

    P --> R[实际接受长度反馈]
    R --> J
    M --> F

    style H fill:#dbeafe,stroke:#2563eb
    style J fill:#dbeafe,stroke:#2563eb
    style O fill:#dcfce7,stroke:#16a34a
    style L fill:#fef3c7,stroke:#d97706
```

整个方案可以拆分为七个核心模块。

| 模块 | 主要功能 |
| --- | --- |
| 硬件性能建模 | 测量不同 K、不同 Batch Size 下的实际 NPU 执行耗时 |
| Physical K 决策 | 预测不同 K 的单位时间有效输出 |
| 在线反馈控制 | 根据接受情况和负载变化调整 K |
| 动态计算图 | 让草稿模型真正按照选择的 K 执行 |
| Adaptive Verification | 动态分配目标模型验证预算 |
| AV 预算容差 | 在预测吞吐接近时，优先保留更多有价值的草稿 |
| 调度与同步优化 | 减少资源预留浪费、CPU 等待和无效数据搬运 |

---

# 四、核心方案一：硬件感知的 Physical K 动态选择

这是整个功能的核心。

## 4.1 启动阶段建立硬件成本模型

服务启动时，利用原生 AV 已有的 Profiling 流程，额外测量不同草稿长度的执行成本。

假设配置如下。

```json
{
    "num_speculative_tokens": 7,
    "physical_k": {
        "min_k": 3,
        "auto_tune": true
    }
}
```

候选 K 包括 3、4、5、6、7。

系统针对不同 Batch Size 和候选 K 进行测量，建立二维成本表。

以下为示意数据，单位为毫秒。

| Batch Size | K3 | K4 | K5 | K6 | K7 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.80 | 0.82 | 0.84 | 0.86 | 0.90 |
| 8 | 1.10 | 1.15 | 1.20 | 1.35 | 1.50 |
| 16 | 1.30 | 1.45 | 1.60 | 1.90 | 2.20 |
| 32 | 1.80 | 2.10 | 2.50 | 3.10 | 3.80 |
| 64 | 2.80 | 3.30 | 4.20 | 5.50 | 6.70 |

实际成本表由当前硬件运行结果生成。

当前实现采用以下处理方式。

- 保留原生 AV 最大 K 的 Profiling 流程。
- 对较小 K 的补充测量，每种形状采样 3 次并取中位数。
- 使用多个 Batch Size 档位补充测量覆盖范围。
- 多卡场景对各 TP Rank 的成本取最大值。
- 排除不适合用于草稿定价的非 FULL 图样本。
- 在已测量范围内进行插值，避免对超出范围的负载进行成本外推。

这样，同一套策略可以根据当前部署的硬件、模型和并行配置重新建立成本表。

代码位置：[physical_k_profile.py](<E:/ascendproject/canndev4/vllm-ascend-new/vllm-ascend/vllm_ascend/worker/v2/spec_decode/physical_k_profile.py:124>)

## 4.2 根据草稿置信度估计有效输出

DSpark 可以通过置信度预测头，给出每个草稿位置的置信度。

假设某个请求生成了 5 个草稿 token。

| 草稿位置 | 单位置置信度 | 连续接受概率 |
| --- | ---: | ---: |
| T1 | 95% | 95.00% |
| T2 | 90% | 85.50% |
| T3 | 85% | 72.68% |
| T4 | 60% | 43.61% |
| T5 | 30% | 13.08% |

投机解码存在连续前缀约束。前面的 token 被拒绝后，后面的草稿就无法继续作为该轮有效输出。

因此，第 \(i\) 个位置能够被连续接受的预测概率为：

\[
S_i=\prod_{j=1}^{i}p_j
\]

其中：

- \(p_j\) 为第 j 个草稿位置的预测置信度。
- \(S_i\) 为连续接受前 i 个草稿 token 的预测概率。

对于单个请求，如果验证全部 K 个草稿，预期有效输出长度可以近似表示为：

\[
E(K)=1+\sum_{i=1}^{K}S_i
\]

其中的 1 代表目标模型产生的额外输出 token。

根据上面的例子：

| 草稿长度 | 预期有效输出 |
| --- | ---: |
| K3 | 3.532 |
| K4 | 3.968 |
| K5 | 4.099 |

从 K4 增加到 K5，虽然增加了一个草稿位置，但预期有效输出只增加了约 0.13 个 token。

这时就需要判断，增加的计算时间是否值得。

## 4.3 根据单位时间有效输出选择最佳 K

对每个候选 K，系统综合考虑三个指标。

- 草稿模型实际执行成本。
- AV 预计选择的目标验证预算及其成本。
- 该验证预算下的预期有效输出数量。

核心评分公式为：

\[
Score(K)=
\frac{E(K,B_K)}
{T_{\text{draft}}(K,BS)+T_{\text{verify}}(B_K)}
\]

其中：

| 参数 | 含义 |
| --- | --- |
| \(K\) | 候选物理草稿长度 |
| \(BS\) | 当前参与投机解码的请求规模 |
| \(B_K\) | 该候选 K 下预计由 AV 选择的验证预算 |
| \(E(K,B_K)\) | 预计能够产生的有效输出 token |
| \(T_{\text{draft}}\) | 实测草稿计算成本 |
| \(T_{\text{verify}}\) | 目标模型验证成本 |

选择评分最高的候选 K。

以下为 BS32 的原理示例。

| 候选 K | 草稿耗时 | 验证耗时 | 预期有效输出 | 预测吞吐 |
| --- | ---: | ---: | ---: | ---: |
| K3 | 1.8 ms | 7.2 ms | 105 | 11,667 tok/s |
| K4 | 2.1 ms | 7.6 ms | 119 | **12,268 tok/s** |
| K5 | 2.5 ms | 8.0 ms | 125 | 11,905 tok/s |
| K6 | 3.1 ms | 8.4 ms | 128 | 11,130 tok/s |
| K7 | 3.8 ms | 8.8 ms | 130 | 10,317 tok/s |

在这个示例中，K4 的预测吞吐最高，因此推荐下一轮使用 K4。

当前代码还设置了 **3% 的预测收益门槛**。常规评分路径中，缩短 K 的预测收益不足 3% 时，优先保留最大 K，减少微小预测误差带来的性能损失。

代码位置：[候选 K 评分与推荐](<E:/ascendproject/canndev4/vllm-ascend-new/vllm-ascend/vllm_ascend/worker/v2/spec_decode/physical_k_profile.py:328>)

---

# 五、核心方案二：基于实际接受情况的动态反馈控制

硬件测量能够告诉系统每种 K 的运行成本，但请求内容和并发规模会持续变化，因此还需要在线反馈。

## 5.1 按照 Batch Size 分组管理

当前实现按照 2 的幂次向上分桶。

| 实际活跃请求数 | 所属 Batch Bucket |
| --- | ---: |
| 1 | 1 |
| 2 | 2 |
| 3～4 | 4 |
| 5～8 | 8 |
| 9～16 | 16 |
| 17～32 | 32 |
| 33～64 | 64 |
| 65～128 | 128 |
| 129～256 | 256 |

每个 Bucket 独立维护以下信息。

- 当前稳定 K。
- 硬件模型推荐 K。
- 实际接受情况推荐 K。
- 各位置的历史连续接受概率。
- 连续升降 K 的次数。
- 上一次切换后的保持时间。
- 全宽探测状态。

这样可以减少不同并发规模之间的历史数据相互干扰。

例如，在 RL Rollout 场景中，多个请求同时开始，随后逐渐结束。

```text
推理阶段       起始       中间       后期       尾部

活跃请求数      128  ──→   64  ──→   32  ──→    8

可能选择的K      3   ──→    4  ──→    5  ──→    7
```

每个阶段可以使用匹配当前负载的历史信息。

## 5.2 统计实际接受情况

系统复用目标模型已经生成的输出结果，计算实际接受的草稿数量。

\[
A=\min(K,\max(L_{\text{output}}-1,0))
\]

然后统计不同位置被连续接受的比例，并通过指数移动平均进行平滑。

\[
S_i^{new}=0.8S_i^{old}+0.2S_i^{observed}
\]

其中平滑系数为 0.2。

例如：

| 位置 | 历史连续接受率 |
| --- | ---: |
| T1 | 97% |
| T2 | 91% |
| T3 | 83% |
| T4 | 58% |
| T5 | 22% |
| T6 | 8% |
| T7 | 3% |

如果后几个位置长期无法产生有效输出，并且硬件测量表明短 K 能显著减少计算成本，就可以进一步缩短草稿。

当前代码还提供了一条额外的降 K 判断路径：

- 较短 K 能节省至少 25% 的草稿执行成本。
- 已经积累至少 6 次有效观测。
- 被裁剪位置均有历史观测数据。
- 被裁剪位置的连续接受概率之和不超过 0.25。

满足这些条件时，即使常规硬件评分偏向较大的 K，也允许结合实际接受情况选择更短的 K。

## 5.3 防止 K 频繁切换

当前代码内置了以下控制参数。

| 控制项 | 当前值 | 作用 |
| --- | ---: | --- |
| 接受率 EMA 系数 | 0.2 | 平滑短期波动 |
| 经验接受率阈值 | 60% | 估计有价值的草稿位置 |
| 连续降 K 次数 | 3 | 避免偶然低接受导致降 K |
| 连续升 K 次数 | 2 | 在负载恢复后及时增加 K |
| 最小保持时间 | 8 步 | 避免反复切换 |
| Batch Bucket 切换确认 | 2 步 | 减少并发变化带来的抖动 |
| 硬件评分更新周期 | 16 步 | 降低 CPU 决策开销 |
| 常规最大 K 探测周期 | 32 次观测 | 重新评估长草稿价值 |
| 存在高成本节省候选时的探测周期 | 16 次观测 | 更及时地检查被裁剪位置 |

### 为什么需要周期性恢复最大 K？

假设系统已经从 K7 降到了 K3。

此后草稿模型只预测 3 个位置，系统无法继续观察第 4～7 个位置的接受情况。

即使请求内容发生变化，后续位置已经变得容易预测，系统也可能一直停留在 K3。

因此需要周期性恢复较宽的草稿，重新采集置信度和接受情况。

```text
K7 → K5 → K3 → K3 → K3 → K3 → K7 → K5
                               ↑
                         周期性全宽探测
```

代码位置：[dynamic_spec.py](<E:/ascendproject/canndev4/vllm-ascend-new/vllm-ascend/vllm_ascend/dynamic_spec.py:100>)

---

# 六、核心方案三：真正减少草稿模型的物理计算量

动态选择 K 后，还需要让实际 NPU 执行宽度随之变化。

这是整个方案中非常重要的工程实现。

## 6.1 逻辑 K 和物理 K 的区别

假设最大 K 为 7，当前只需要 4 个草稿 token。

```text
原始固定K
草稿计算   [1][2][3][4][5][6][7]
目标验证   [1][2][3][4][5][6][7]

原生AV
草稿计算   [1][2][3][4][5][6][7]
目标验证   [1][2][3][4]

Physical K + AV
草稿计算   [1][2][3][4]
目标验证   [1][2][3]
```

在最后一种情况下：

- 草稿模型实际只生成 4 个位置。
- 目标模型可以进一步选择其中 3 个位置验证。
- 草稿侧和目标侧能够分别减少计算。

## 6.2 多 K 计算图

传统计算图通常按照固定输入规模进行捕获。

当前方案为不同 K 创建对应的图描述和执行布局。

```mermaid
flowchart LR
    A[Scheduler选择K] --> B{运行时K}

    B -->|K3| C[宽度3对应的草稿图]
    B -->|K4| D[宽度4对应的草稿图]
    B -->|K5| E[宽度5对应的草稿图]
    B -->|K6| F[宽度6对应的草稿图]
    B -->|K7| G[宽度7对应的草稿图]

    C --> H[最大容量共享缓冲区]
    D --> H
    E --> H
    F --> H
    G --> H

    H --> I[输出有效草稿Token及置信度]

    style B fill:#dbeafe,stroke:#2563eb
    style H fill:#dcfce7,stroke:#16a34a
```

运行时根据当前物理 K 选择匹配的计算图。

同时调整以下信息：

- `num_speculative_steps`
- `num_query_per_req`
- `sample_col`
- `anchor_idx`
- 草稿 token 写入范围
- 草稿置信度有效范围
- Attention Metadata
- 图捕获及回放描述

部分草稿模型需要额外的 Anchor，因此实际 Query Width 根据模型实现选择 K 或 K+1。

## 6.3 固定容量缓冲区与动态有效长度

为避免每次 K 变化都重新分配内存，底层缓冲区始终按照最大 K 分配。

例如最大 K=7，实际 K=4。

```text
固定分配的缓冲区

请求1   [T1][T2][T3][T4][  ][  ][  ]
请求2   [T1][T2][T3][T4][  ][  ][  ]
请求3   [T1][T2][T3][T4][  ][  ][  ]
请求4   [T1][T2][T3][T4][  ][  ][  ]
         └────有效区域────┘
```

每次执行只使用当前 K 对应的有效区域。

这样既能维持计算图所需要的稳定内存地址，又能够减少实际计算宽度。

同时，置信度缓冲区会记录产生这批数据时的物理 K，避免将历史遗留的无效位置用于下一次评分。

代码位置：

- [hardware_aware.py](<E:/ascendproject/canndev4/vllm-ascend-new/vllm-ascend/vllm_ascend/worker/v2/spec_decode/hardware_aware.py:110>)
- [dflash/aclgraph.py](<E:/ascendproject/canndev4/vllm-ascend-new/vllm-ascend/vllm_ascend/worker/v2/spec_decode/dflash/aclgraph.py:57>)

---

# 七、核心方案四：融合 PR #21937 的 AV 验证预算优化

这一部分解决的是目标模型应该验证多少个 token 的问题。

## 7.1 原生 AV 的预算选择

原生 AV 根据预期有效输出和预测执行成本，计算不同验证预算对应的吞吐。

例如：

| 验证预算 | 预期输出 | 预测吞吐 |
| ---: | ---: | ---: |
| 96 | 100 | 980 tok/s |
| 112 | 112 | **1,000 tok/s** |
| 128 | 120 | 995 tok/s |
| 144 | 124 | 970 tok/s |

原生 AV 会选择预测吞吐最高的 112。

但硬件性能测量本身存在波动，1,000 tok/s 和 995 tok/s 之间只有 0.5% 的差距，而后者能够保留更多草稿位置。

## 7.2 引入验证预算容差

融合 PR #21937 后增加了一个可配置的容差。

```bash
export VLLM_ASCEND_AV_SCORE_TOLERANCE=0.01
```

设置为 0.01，表示允许候选预算的预测吞吐比最优预测值低 1%。

以上面的数据为例，允许范围为：

\[
1000\times(1-0.01)=990
\]

| 验证预算 | 预测吞吐 | 是否满足条件 |
| ---: | ---: | --- |
| 96 | 980 | 否 |
| 112 | 1,000 | 是 |
| 128 | 995 | 是 |
| 144 | 970 | 否 |

此时系统会选择 128，因为它满足吞吐容差要求，同时能够产生更多预期有效输出。

**简单理解，当两个方案预计运行效率差不多时，优先选择有机会多输出几个 token 的方案。**

这里调整的是验证预算选择方式，目标模型原有的 token 接受和拒绝规则仍然由原生流程负责。

## 7.3 为什么可以和 Physical K 融合

两个功能分别控制推理流程中的不同环节。

| 功能 | 控制对象 | 优化目标 |
| --- | --- | --- |
| Physical K | 草稿模型生成数量 | 减少无效草稿计算 |
| Adaptive Verification | 目标模型验证数量 | 减少无效目标验证 |
| AV Score Tolerance | 验证预算选择 | 避免过于保守地减少验证数量 |

当前实现让 Physical K 评分和实际 AV 验证使用相同的预算选择规则。

这样，在预测 K3、K4、K5 的收益时，会同步考虑容差对实际验证预算的影响，使草稿长度决策与后续执行方式保持一致。

代码位置：[av_budget.py](<E:/ascendproject/canndev4/vllm-ascend-new/vllm-ascend/vllm_ascend/worker/v2/spec_decode/av_budget.py:10>)

---

# 八、核心方案五：调度资源与 CPU 同步优化

## 8.1 Dynamic Draft Slots

在部分 vLLM 版本中，Scheduler 会根据启动时配置的最大 K，预留额外的草稿计算资源。

即使动态策略已经降低了 K，调度器仍可能按照最大 K 预留资源。

当前方案根据原生动态调度计划中的 K，重新计算需要预留的 Slots。

```python
planned_batch = len(running) + len(waiting)
planned_k = dynamic_sd_lookup[planned_batch]

if dflash:
    draft_slots = planned_k
else:
    draft_slots = max(0, planned_k - 1)

draft_slots = min(original_slots, draft_slots)
```

例如，在确实存在额外预留的版本中，最大 K=7，计划 K=4，Token Budget=2048。

| 指标 | 优化前 | 优化后 |
| --- | ---: | ---: |
| 实际输入 token | 5 | 5 |
| 额外预留 Slots | 6 | 3 |
| 单请求占用 Budget | 11 | 8 |
| 理论调度请求上限 | 186 | 256 |

该优化依赖原生调度器确实存在额外 Slots 预留。

此前验证的 `24420b7a` 版本中，DSpark/DFlash 的额外预留已经为 0，代码会直接跳过该优化。因此，186→256 是特定调度实现下的理论示例。

代码位置：[patch_dynamic_draft_slots.py](<E:/ascendproject/canndev4/vllm-ascend-new/vllm-ascend/vllm_ascend/patch/platform/patch_dynamic_draft_slots.py>)

## 8.2 DeepSeek-V4 DSA 序列长度同步优化

原有 AV 执行过程中，目标模型完成序列长度计算后，可能需要将 NPU 上的准确长度复制回 CPU。

```text
优化前

CPU提交任务
    ↓
NPU计算准确序列长度
    ↓
CPU等待NPU完成
    ↓
NPU → CPU 数据回拷
    ↓
CPU构建Attention Metadata
    ↓
继续执行
```

对于已经验证支持的 DeepSeek-V4 DSA FULL Decode 路径，NPU 可以直接读取准确的序列长度，CPU 只需要序列长度上界。

因此可以省掉这次回拷。

```text
优化后

CPU使用已有序列长度上界 ──→ 构建Metadata
                                  ↓
NPU计算准确序列长度 ─────→ 执行Attention
```

最近根据 PR 检视意见，又进一步将这项能力声明放到了 Attention Metadata Builder 中。

只有所有目标模型 Builder 均明确支持，并且满足相应条件时才启用。

主要条件包括：

- DSpark 与 Adaptive Verification 已启用。
- FULL 纯 Decode 执行。
- 当前批次不包含 Prefill。
- PP、PCP、DCP 均为 1。
- 满足 KV Transfer、稀疏卸载等兼容性要求。

代码位置：

- [dsa_v1.py](<E:/ascendproject/canndev4/vllm-ascend-new/vllm-ascend/vllm_ascend/attention/dsa_v1.py:789>)
- [model_runner.py](<E:/ascendproject/canndev4/vllm-ascend-new/vllm-ascend/vllm_ascend/worker/v2/model_runner.py:723>)

---

# 九、完整推理执行流程

下面以 DeepSeek-V4、BS32、最大 K5、最小 K3 为例。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant C as 动态K控制器
    participant W as Model Runner
    participant D as DSpark草稿模型
    participant A as AV预算管理器
    participant T as 目标模型

    Note over S,T: 启动阶段
    W->>D: 测量K3、K4、K5的草稿成本
    W->>T: 测量不同验证规模的执行成本
    W->>A: 建立硬件成本表

    Note over S,T: 在线推理阶段
    S->>W: 下发请求和当前物理K
    W->>A: 根据已有草稿置信度选择验证预算
    A->>T: 提交筛选后的草稿前缀
    T-->>W: 返回目标模型验证结果
    W->>D: 按调度指定的K执行下一批草稿
    D-->>W: 返回草稿Token及置信度
    W->>W: 定期评估不同K的预测收益
    W-->>C: 返回推荐K和实际采样结果
    C->>C: 更新接受统计及防抖状态
    C-->>S: 更新后续草稿长度上限

    Note over S,T: 根据负载和接受情况持续调整
```

其中需要特别注意，当前轮验证使用的草稿和下一轮即将生成的草稿可以具有不同的 K。

例如：

| 轮次 | 当前待验证草稿长度 | 本轮 AV 实际验证长度示例 | 下一轮生成草稿长度 |
| --- | ---: | ---: | ---: |
| 第 1 轮 | 5 | 4 | 5 |
| 第 2 轮 | 5 | 3 | 5 |
| 第 3 轮 | 5 | 3 | 4 |
| 第 4 轮 | 4 | 3 | 4 |
| 第 5 轮 | 4 | 2 | 4 |

这种设计能够兼容异步调度，并允许草稿生成和目标验证分别进行优化。

---

# 十、功能配置方式

## 10.1 开启完整硬件感知动态 K

以目前测试过的 DeepSeek-V4-Flash-DSpark 为例。

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ASCEND_AV_SCORE_TOLERANCE=0.01

vllm serve /model \
    --tensor-parallel-size 4 \
    --data-parallel-size 1 \
    --enable-expert-parallel \
    --tokenizer-mode deepseek_v4 \
    --quantization ascend \
    --dtype bfloat16 \
    --max-model-len 2048 \
    --max-num-seqs 32 \
    --max-num-batched-tokens 4096 \
    --block-size 32 \
    --attention-config.indexer_kv_dtype int8 \
    --gpu-memory-utilization 0.92 \
    --no-enable-prefix-caching \
    --no-disable-hybrid-kv-cache-manager \
    --async-scheduling \
    --compilation-config '{
        "cudagraph_mode": "FULL_DECODE_ONLY"
    }' \
    --speculative-config '{
        "method": "dspark",
        "num_speculative_tokens": 5,
        "enable_adaptive_verification": true
    }' \
    --additional-config '{
        "ascend_compilation_config": {
            "enable_npugraph_ex": true,
            "enable_static_kernel": false
        },
        "dynamic_spec_config": {
            "method": "dspark",
            "physical_k": {
                "min_k": 3,
                "auto_tune": true
            }
        }
    }'
```

## 10.2 核心配置参数

| 配置项 | 默认值 | 功能 |
| --- | --- | --- |
| `num_speculative_tokens` | 用户指定 | 最大草稿长度 |
| `enable_adaptive_verification` | 需要显式开启 | 启用动态验证预算 |
| `dynamic_spec_config.method` | `None` | 配置动态投机方法 |
| `physical_k` | `None` | 开启物理 K 调整 |
| `physical_k.min_k` | 3 | 最小草稿长度 |
| `physical_k.auto_tune` | `true` | 启用硬件成本驱动的自动选择 |
| `VLLM_ASCEND_AV_SCORE_TOLERANCE` | 0 | AV 验证预算容差 |
| `VLLM_ASCEND_PHYSICAL_K_TRACE` | 0 | 输出动态 K 调度诊断日志 |

## 10.3 不同配置对应的功能

| 实验模式 | AV | Physical K | Auto Tune | 容差 |
| --- | --- | --- | --- | --- |
| 原始 DSpark | 关闭 | 关闭 | — | 0 |
| 原生 AV | 开启 | 关闭 | — | 0 |
| AV + 接受率动态 K | 开启 | 开启 | false | 0 |
| AV + 硬件感知动态 K | 开启 | 开启 | true | 0 |
| AV + #21937 | 开启 | 关闭 | — | 0.01 |
| 完整融合方案 | 开启 | 开启 | true | 0.01 |

当前实现支持配置 `dspark` 和 `dflash`。Physical K 的运行时判断限制为 TP≤8，并且最小 K 必须小于最大 K。

当 `min_k` 等于最大 K 时，会跳过动态物理宽度控制逻辑。

---

# 十一、目前实测的性能收益

## 11.1 最近一次 DeepSeek-V4 复测

测试配置：

- DeepSeek-V4-Flash-DSpark-w4a8-test。
- Ascend 910，4 卡 TP，开启 EP。
- MRV2、FULL_DECODE_ONLY、异步调度。
- 输入 128，输出 1024。
- 随机数据集，温度 0。
- 最大 K5，自动 K 最小值为 3。
- AV 容差为 1%。

| 并发 | 固定 K5 + AV | 自动 K + AV | 吞吐变化 |
| --- | ---: | ---: | ---: |
| BS16 | 782.03 tok/s | 821.70 tok/s | **+5.07%** |
| BS32 | 1,233.30 tok/s | 1,348.54 tok/s | **+9.34%** |

需要注意，这组测试中自动 K 实际平均草稿长度仍然是 5，接受长度和不同轮次的吞吐均存在波动。因此这里反映的是两组配置的实测差异，尚不能证明缩短物理 K 带来了上述全部收益。

[查看完整复测报告](<E:/ascendproject/canndev4/vllm-ascend-new/.workspace-local/benchmark/2026-12-08_review_perf_Q3iRjvmk/report.md>)

## 11.2 融合 #21937 的独立收益

此前固定其他参数，仅调整 AV 预算容差进行对照。

| 模型 | 并发 | 容差 0 | 容差 1% | 吞吐变化 |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek-V4，自动 K | BS16 | 700.86 | 729.81 | **+4.13%** |
| DeepSeek-V4，自动 K | BS32 | 1,162.52 | 1,235.17 | **+6.25%** |

其中 BS32 两次正式对照分别提升 6.21% 和 6.29%。

[查看 AV 容差实验报告](<E:/ascendproject/canndev4/vllm-ascend-new/.workspace-local/benchmark/2026-11-16_deepseek_v4_dspark_bs16_bs32/av-tolerance/report.md>)

## 11.3 Qwen3-30B 长序列场景

| 模型 | 输入 | 输出 | 并发 | 原始对照 | Physical K | 吞吐变化 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B | 128 | 8192 | 64 | 306.15 | 339.29 | **+10.83%** |

这组测试使用最大 K7、计划逻辑 K4，运行日志记录了 Physical K 推荐 K4。每种配置只有一轮正式测量，属于初步性能结果。

[查看 Qwen3-30B 长序列报告](<E:/ascendproject/canndev4/vllm-ascend-new/.workspace-local/benchmark/2026-11-06_physical_k_remote/report.md>)

以上实验来自不同历史版本和对照条件，收益不能直接相加。最近一次 rebase 到 `new` 后已经通过 22 项定向单测，尚未重新进行 NPU 性能复测。

---

# 十二、当前代码结构

整个 `spec1` 功能目前整合为 4 个主要提交。

| Commit | 功能 |
| --- | --- |
| `09b6fe8a0` | 硬件感知 Physical K、在线策略、变宽计算图及草稿执行 |
| `67e588892` | 动态 Draft Slots 调度资源优化 |
| `78dfe3f6a` | DeepSeek-V4 DSA 序列长度回拷优化 |
| `4ad09f755` | 融合 #21937 的验证预算容差优化 |

主要代码分布如下。

```text
vllm_ascend/
├── ascend_config.py
│   └── 动态投机解码配置及校验
│
├── dynamic_spec.py
│   └── Scheduler动态K控制器
│
├── attention/
│   └── dsa_v1.py
│       └── CPU长度上界能力声明
│
├── patch/
│   ├── platform/
│   │   └── patch_dynamic_draft_slots.py
│   │       └── 动态资源预留
│   └── worker/
│       └── patch_adaptive_verification.py
│           └── AV的Ascend平台适配
│
└── worker/v2/
    ├── model_runner.py
    │   └── AV执行、K传递、CPU同步优化
    │
    └── spec_decode/
        ├── __init__.py
        │   └── 动态草稿执行器选择
        ├── physical_k_profile.py
        │   └── 硬件成本测量及K评分
        ├── hardware_aware.py
        │   └── 动态物理宽度及计算图管理
        ├── adaptive_verification.py
        │   └── AV管理器集成
        ├── av_budget.py
        │   └── 验证预算容差选择
        ├── dspark/
        │   └── DSpark执行适配
        └── dflash/
            └── DFlash执行及图适配
```

此外，当前工作区检出的 `codex/anchor-replay` 分支比 `spec1` 多一个独立提交 `8bcab1ea8`，用于从原生投机解码指标重建每轮草稿分支，记录 Anchor、候选 token、实际验证数量和接受数量，可用于 RL 训练数据分析及拒绝位置复盘。它属于观测和回放能力。

---

# 十三、整个方案的核心技术价值

如果用于技术汇报、专利交底或者 PR 介绍，可以将整个方案归纳为以下五点。

| 核心技术点 | 具体内容 | 技术价值 |
| --- | --- | --- |
| 多维硬件成本建模 | 测量不同 K 和不同批量下的实际执行成本 | 适应不同模型、硬件及并行配置 |
| 草稿长度与验证预算联合决策 | 综合草稿成本、验证成本和连续接受概率进行评分 | 同时减少草稿侧和目标侧的无效计算 |
| 在线反馈控制 | 基于接受情况、负载分桶、周期性探测调整 K | 适应请求内容和并发的动态变化 |
| 动态物理计算图 | 按选择的 K 调整执行宽度，共享固定容量缓冲区 | 将草稿长度减少落实到真实 NPU 计算 |
| 调度及执行协同优化 | 动态 Slots、CPU 同步消除及 AV 预算容差 | 降低调度开销，提高端到端推理效率 |

**整个功能的核心在于，将草稿模型实际生成多少 token、目标模型验证多少 token，以及硬件执行这些计算所需要的时间放在一起考虑，并根据运行过程中实际产生的有效输出持续调整执行策略。**

这使得投机解码能够根据不同模型、不同硬件、不同并发规模和不同请求内容，自适应地选择更合适的执行方式。
