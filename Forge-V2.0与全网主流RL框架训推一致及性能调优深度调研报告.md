# 万卡 Agent RL 训推一致与性能调优深度调研报告：MiniMax Forge V2.0 全栈拆解与全网主流框架横向洞察

> **调研基准时间**：2026 年 12 月  
> **核心标杆**：MiniMax [Forge V2.0](https://www.minimax.cn/blog/forge-v2)（支撑 2.74T 总参数 / 66B 激活 / 1M 上下文原生多模态 MoE 模型 **MiniMax M4** 的万卡级原生 Agent RL 系统与算法框架）  
> **全网横向对标范围（12 大代表体系）**：MiniMax Forge V2.0、Thinking Machines Lab、SGLang + slime / Miles (RadixArk / THUDM)、ByteDance Seed (verl + VeXact)、vLLM + Inferact `zero-mismatch-rl` + FlashRL、华为昇腾 (`MindSpeed-RL` + `vllm-ascend`)、Xiaomi MiMo & 北大 (R3)、DeepSeek-V3.2、Ant Group (Ring-1T / IcePop + AReaL)、Alibaba (Qwen GSPO + ROLL / ROLL Flash)、OpenRLHF、Moonshot Kimi (`checkpoint-engine`)

---

## 执行摘要（Executive Summary）

当大模型强化学习（RL）从短链条数学推理迈向**万亿参数稀疏 MoE + 1M 百万上下文 + 数百轮工具调用的长程 Agent RL**，**训推不一致（Training–Inference Mismatch, TIM）**已从“可容忍的数值噪声”演变为决定万卡集群能否收敛的一阶系统性风险。

过去两年，工程界在治理 TIM 时长期陷入两难：
- **走严格比特对齐（Bitwise Exact）路线**：早期通用方案（如 Thinking Machines Lab 原型及早期确定性推理）为消除浮点归约差异被迫禁用大量动态优化，推理吞吐暴跌 **34%–61%**，在 Rollout 占总墙钟时间 70%–85% 的 Agent RL 中算力代价极高；
- **走放任异构推理 + 纯算法修补路线**：推理引擎（vLLM / SGLang + FP8/FP4）虽然跑满峰值，但一旦叠加 MoE 路由分歧（~10% 跨栈专家错选）、Top-p/k 截断空间失配、百轮上下文误差累积与异步策略滞后，纯算法裁剪（如单侧 TIS）极易出现有效样本量（ESS）塌缩与训练崩溃。

> [!IMPORTANT]
> **本次深度调研的核心发现**
> 1. **MiniMax Forge V2.0 提出了颠覆性的“保 Rollout、让 Training”不对称对齐范式**：以高速低比特推理布局与核函数为锚点，强制训练前向共享同一套量化器、字节布局与 Router/Indexer Top-K 核函数，并施加 `split-k=1` GEMM 与固定 TP 规约树，使对齐开销主要落在耗时占比更小的 Training 侧（效率保留 **87.50%**），而将 Rollout 效率稳守在 **97.25%**，最终实现日常生产级比特对齐且**端到端综合效率高达 95.64%**（综合损耗仅 **4.36%**）。
> 2. **精度闭环成为低比特 RL 的胜负手**：Forge V2.0 从 1M 中训即导入 **FP4/FP8 混合精度 QAT**，打通 Mid-training → SFT → Agent RL → 线上 Serving 同一套低比特分布（路由专家/Indexer 用块缩放 FP4，主干/共享专家用 FP8，反向传播反量化回 BF16），在 HBM 容量与带宽受限的国产异构集群（华为昇腾 950DT、阿里平头哥真武 M890）上跑通了 2.74T 模型万卡 RL。
> 3. **全网性能调优已形成“五大战场”工程闭环**：① 算子级开销压缩（训练直调推理核+自定义 VJP、CUDA Graphs、持久化巨核）；② 显存墙突破（QAT 统一 FP4/FP8、MFlashKV SSD 异步预取、vLLM Level-2 Sleep / Integrated Worker 共卡）；③ 权重同步加速（3D-HybridEngine、Mooncake 单边 P2P RDMA 将 1T 模型同步压缩至 **1.2–1.3 秒**）；④ 长尾与相位失衡治理（EPD **5–10 秒**原位热切 +50%+ 吞吐、Fast MegaEngine 长尾路由、AReaL 全异步解耦 **2.77×** 提速）；⑤ 长上下文与多轮复用（Tree-MSA 重路径优先 **1.77×**、多模态 ViT 解耦 **+5%–10%**、DSpark 投机采样 + RAR 锚点重放）。

---

## 一、训推不一致（TIM）的六大底层物理根源与放大链路

在典型 RLHF / RLVR / Agent RL 架构中，**Rollout 阶段（推理采样）**多采用高吞吐推理引擎（vLLM、SGLang、自研 MegaEngine），本质是**小 Batch、逐 Token Decode、访存密集、低精度、动态合批**；而**Training 阶段（策略更新）**多采用分布式训练框架（Megatron-Core、FSDP、VeOmni、MindSpeed），本质是**大 Batch、完整序列 Prefill + Backward、计算密集**。

即使两侧加载了完全一致的逻辑权重 $\theta$ 并评估同一条 Token 轨迹，以下**六大底层物理根源**仍会导致 $\log \pi_{\text{train}}(y_t \mid x, y_{<t}) \neq \log \pi_{\text{rollout}}(y_t \mid x, y_{<t})$（即 `logpdiff ≠ 0`）：

```mermaid
flowchart TD
    R1["1. 浮点非结合律与 BI 失效：动态 Batch 改变 Split-K / Split-KV / TP 规约顺序"] --> E1["单层 Logits 微小数值漂移 (1e-4 ~ 1e-2)"]
    R2["2. 阶段不一致 (PD 漂移)：Full Prefill vs Chunked Prefill vs Decode / RadixCache"] --> E1
    R3["3. 跨引擎算子与图分叉：vLLM/SGLang 核 vs Megatron/FSDP 核 / 旧 logp 重算 vs 带梯度前向"] --> E1
    R5["5. 低比特量化与字节布局断层：BF16 训练 vs FP8/FP4 推理 / 缩放因子与反量化时点不同"] --> E1

    E1 --> AMP["4. 离散阶跃放大器 (非线性突变)：MoE Top-K 路由翻转 (~10%) · 稀疏注意力 Top-K 块错选 · Top-p/k 截断空间失配"]
    R6["6. 系统级状态错位：在线 Refit 同步残留 · 多轮 Re-tokenization · 异步 Policy Lag · 投机锚点偏移"] --> AMP

    AMP --> OUT1["logpdiff != 0 且跨百轮 Agent 交互链式累积"]
    OUT1 --> OUT2["重要性比率 r_t = pi_train / pi_rollout 剧烈震荡 / 离群爆炸"]
    OUT2 --> OUT3["隐式 Off-Policy 失控 · 梯度范数爆表 · KL 尖峰与策略崩塌"]
```

### 六大物理根源拆解表

| 根源类别 | 核心物理机理 | 典型触发场景 | 危害特征 |
| :--- | :--- | :--- | :--- |
| **① 批次不变性失效（BI）** | 浮点加法不满足结合律 $(a+b)+c \neq a+(b+c)$。动态 Batch 大小（GEMM 的 $M$ 维）变化会触发 cuBLAS/Triton/AscendC 切换不同的 Tile 尺寸、Split-K/Stream-K 切分与 Attention Split-KV 策略，导致线程块规约顺序漂移 | 高并发 Continuous Batching、混批请求长度差异大 | 即使 `temperature=0` 且同侧同引擎，改变邻居请求或并发数即出现 `logpdiff ≠ 0` |
| **② 阶段一致性失效（PD）** | 同一段 Token 历史在完整 Prefill、Chunked Prefill、命中 Radix/KV Cache 与逐步 Decode 四条路径下，KV 写入/读取精度、Attention 掩码边界与递推态（如线性注意力/KDA/短卷积）存在微小差异 | 多轮 Agent 交互、前缀缓存命中与抢占、长序列分块预填充 | 推理侧自身前缀与生成段存在“自不一致”，训练侧单次 Prefill 永远无法同时匹配 |
| **③ 跨引擎实现与双路径分叉** | 推理引擎（FA3/FlashInfer/PagedAttention）与训练引擎（Megatron TE/FSDP SDPA）底层算子、激活重算、Cast 时点完全不同；训练侧自身还存在「无梯度旧 logprob 重算」与「带梯度 Actor 前向」两条路径分叉 | 标准解耦架构（vLLM/SGLang + FSDP/Megatron） | 属于结构性常驻误差；VeXact 论文证明该误差单独即可引发 MoE RL 崩塌 |
| **④ 离散阶跃放大器** | **MoE Router Top-K**（~10% 跨栈路由分歧，跨越数十层后绝大多数 Token 路径错位）、**稀疏注意力 Indexer Top-K 块选择**、以及 **Top-p / Top-k 采样截断**（推理在截断子词表采样，训练在全词表做 Softmax，破坏重要性采样支撑集假设） | 万亿稀疏 MoE（M4 / DeepSeek / Qwen3 / Ring-1T）、稀疏注意力、高温度/截断采样 | **最具破坏性的放大器**：微小浮点误差跨过阈值即导致梯度流向完全错误的专家参数子空间 |
| **⑤ 低比特量化断层** | 训练主干用 BF16 而 Rollout 用 FP8/INT8/FP4；或两端量化块粒度（Per-tensor vs Block-wise）、Scale 计算/打包格式、字节布局与反量化回 BF16 的时点不一致 | FP8 / NVFP4 高吞吐 Rollout、国产低带宽算力部署 | 直接引入系统性分布偏移，且低比特噪声显著提高 MoE 路由翻转概率 |
| **⑥ 同步、分词与异步滞后** | 在线权重同步（Refit）遗漏缓冲或未失效旧图/缓存；多轮工具调用把文本转回字符串再 Re-tokenize 导致 Token ID 错位；异步流水线产生 Policy Lag；投机采样拒绝点造成锚点分布偏移 | 多轮 Agent 沙盒交互、半异步/全异步 RL、DSpark/MTP 投机加速 | 隐蔽性极强，常在训练中后期（如 50–200 步后）或超长轨迹下突然爆发 |

---

## 二、核心标杆深拆：MiniMax Forge V2.0（MiniMax M4）全栈路线解析

**Forge V2.0** 是 MiniMax 面向万卡集群打造的原生 Agent RL 基础设施与算法体系，核心任务是在 **10,000 张异构加速卡**（深度适配华为昇腾 950DT、阿里平头哥真武 M890 及 NVIDIA 集群）上，支撑 **2.74T 总参数 / 66B 激活参数 / 1M 上下文**的原生多模态稀疏 MoE 模型 **MiniMax M4**，同时并行运行 **28 个领域专家 RL 轨道**与 **40+ 冻结教师的多教师在线策略蒸馏（MOPD）**。

### 2.1 三层解耦架构：破解 Agent RL“不可能三角”

针对 Agent RL 中“**系统吞吐 × 训练稳定 × Agent 灵活性**”的固有冲突，Forge V2.0 采用严格的三层架构：
1. **任务表示层（Task Representation Layer）**：将任务、评测脚手架（Harness Recipes）、沙箱镜像、奖励打分逻辑与预算完全抽象为**声明式配置**，原生兼容 Harbor、Uni-Agent、AFlow Schema，实现海量真实环境近零迁移成本接入。
2. **通用抽象层（Middleware Abstraction Layer）**：沿用并升级 Forge V1.0 的标准化中间件，作为 Agent 逻辑与底层训推引擎之间的隔离代理，原生支持任意黑盒/白盒 Agent 脚手架，并在中间件层强制维护 Token 级上下文状态一致性，根除多轮工具调用中的截断与重分词错位。
3. **万卡执行与调度层（Cluster Execution & Scheduling Layer）**：采用 **Colocated 混布 + Partial Rollout + 半异步循环** 底座，叠加 Predictive Scheduler、EPD 原位热切、Fast MegaEngine、Tree-MSA 与 Unified Checkpoint Service，负责榨干万卡硬件利用率。

---

### 2.2 Forge V2.0 训推一致达成路线：四层纵深防御体系

Forge V2.0 没有迷信单一层面的“银弹”，而是构建了从**硬件内核 → 量化闭环 → 投机加速 → 策略算法**的四层纵深一致性防线：

```mermaid
flowchart LR
    subgraph L1["L1 · 逐模块比特级对齐 (保 Rollout、让 Training)"]
        A1["共享 Quantizer 与量化字节布局"]
        A2["Router / MSA2 Indexer Top-K 比特等价内核"]
        A3["Batch Invariance: split-k=1 GEMM + 固定 TP 规约树"]
        A4["实测效率: Rollout 97.25% | Train 87.50% | E2E 95.64%"]
    end

    subgraph L2["L2 · 全栈 FP4/FP8 QAT-RL-Serving 闭环"]
        B1["1M 中训期即导入 QAT"]
        B2["路由 MoE 专家 & Indexer Q/K: 块缩放 FP4"]
        B3["Attention 投影 / 共享专家 / MSA2 主干: FP8"]
        B4["反向传播反量化回 BF16 保真梯度"]
    end

    subgraph L3["L3 · 投机采样分布一致 (RAR)"]
        C1["DSpark / MTP 高熵拒绝点成为下轮草稿锚点"]
        C2["Rollout Anchor Replay 记录真实锚点槽位"]
        C3["训练严格从记录槽位采样，稳住 EAL"]
    end

    subgraph L4["L4 · 算法与低滞后护栏"]
        D1["CISPO: sg(clip(r_t)) * log pi_theta * A"]
        D2["Group 总 Token 归一化消除长度偏置"]
        D3["半异步预测调度: P90/P99 Policy Lag -37%/-68%"]
    end

    L1 --> L2 --> L3 --> L4
```

#### 第一层：逐模块比特级对齐（Bitwise Rollout–Training Alignment）
Forge V2.0 最具启发性的系统决策是**“优先保护 Rollout 性能”（Protect Rollout Throughput First）**：
- **核心逻辑**：在万卡长程 Agent RL 中，Rollout 阶段通常吃掉 70%–85% 以上的端到端时间。如果像传统确定性方案那样让推理引擎禁用优化、牺牲 35%–60% 速度去迎合训练引擎，整个集群吞吐会崩盘。Forge V2.0 反其道而行之——**以高性能低比特推理内核与数据布局为基准，逐模块对齐训练前向**：
  1. **共享量化器与量化字节布局（Identical Quantizers & Quantized Byte Layouts）**：两端使用完全相同的量化缩放算子与二进制打包排布，确保每一个权重与激活在低比特下的二进制解释 100% 相同。
  2. **离散选择核函数比特等价（Bit-Equivalent Router & Indexer Kernels）**：针对 MoE 的 **Router 打分/Top-K 专家选择**以及稀疏注意力 MSA2 的 **Indexer 打分/Top-K 块选择**，在训练栈与推理栈执行数学与位级完全等价的内核，直接消灭约 10% 的跨栈路由分歧与稀疏块错选。
  3. **强制批次不变性（Batch Invariance）**：在 GEMM 中强制 **`split-k = 1`**（杜绝动态 K 维切分引起的规约顺序漂移），并在张量并行（TP）通信中强制使用**固定规约树（Fixed Reduction Trees）**进行 All-Reduce，保证同一 Token 在不同 Batch Size、Chunk 切分与并行几何下的输出位级恒定。
- **不对称代价收益**：与未对齐基线相比，**Training 侧承担 12.50% 代价（效率 87.50%）**，换取 **Inference/Rollout 侧高达 97.25% 的效率保留（仅损 2.75%）**，最终**端到端效率高达 95.64%**，把比特级一致性的综合税率压到 5% 以内。

#### 第二层：FP4 / FP8 混合精度 QAT 与 RL 全栈统一配方
在 2.74T 参数与国产算力 HBM 带宽受限条件下，BF16 Rollout 根本跑不动。Forge V2.0 通过**“精度统一”取代“训高推低”**：
- **全生命周期 QAT 闭环**：在 1M 上下文 Mid-training 阶段便导入 QAT，确保后续 SFT、Agent RL（Rollout 与 Forward）及最终线上 Serving 运行在同一套低精度数值分布上。
- **精细分层混合精度**：
  - **块缩放 FP4（Block-scaled FP4 / NVFP4）**：分配给参数量最庞大、访存压力最高的**路由 MoE 专家权重**与 **MSA2 Indexer 的 Q/K**；
  - **FP8**：分配给对数值扰动敏感的**注意力投影层、共享专家（Shared Experts）与 MSA2 主分支**；
  - **BF16 反向传播**：在 Backward Pass 中解量化回 BF16 计算梯度，配合高精度主权重维护优化器更新保真度。

#### 第三层：投机采样分布一致——Rollout Anchor Replay（RAR）
当 Rollout 启用 **DSpark / MTP 投机解码**提速时，高熵位置更容易发生草稿拒绝，每次拒绝都会成为下一个草稿块的起始**锚点（Anchor）**。若训练端按均匀分布随机采样锚点训练草稿头，大量算力会浪费在低熵简单位置，导致实际 Rollout 中高熵锚点预测变差、预期接受长度（EAL）持续下滑。
- **RAR 机制**：Rollout 阶段实时记录投机草稿实际触发的锚点槽位，训练阶段强制仅从这些记录槽位重放采样，使投机解码模块的训练分布与真实推理拒绝分布严格对齐，确保长跑期间 EAL 持续高位稳定。

#### 第四层：算法兜底与低滞后调度——CISPO + 半异步滞后抑制
在逐模块比特对齐清除“同权重引擎差”后，半异步流水线与多教师蒸馏（MOPD）中残余的跨步 Off-Policy 漂移由 **CISPO** 算法吸收：

$$\mathcal{L}_{\text{CISPO}}(\theta) = -\mathbb{E}_{(q, \{o_i\}_{i=1}^G) \sim \pi_{\text{roll}}} \left[ \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \operatorname{sg}\!\left( \operatorname{clip}\!\left( r_{i,t}(\theta),\ 1 - \epsilon_{\text{low}},\ 1 + \epsilon_{\text{high}} \right) \right) \cdot \log \pi_\theta(o_{i,t} \mid q, o_{i,<t}) \cdot \hat{A}_{i,t} \right]$$

其中 $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\text{roll}}(o_{i,t} \mid q, o_{i,<t})}$。
- **关键机制解析**：标准 PPO/GRPO 直接裁剪目标函数，一旦 $r_{i,t}$ 越界就会将梯度直接清零（导致反思类稀缺关键 Token 如 “Wait / Aha” 梯度丢失）；**CISPO 改为对裁剪后的重要性比率施加 Stop-gradient（$\operatorname{sg}[\cdot]$）**，使其纯粹作为标量重标定权重，既锁死了离群梯度的幅值上限，又保证所有有效 Token 的 $\log \pi_\theta$ 梯度通道不断裂。
- **MOPD 复用**：在 40+ 领域专家教师的 MOPD 蒸馏阶段，学生策略 On-Policy 采样，冻结教师只需单次 Batched Prefill 打分，并直接复用同一套 CISPO 目标体系完成统一收敛。

---

### 2.3 Forge V2.0 六大性能调优工程机制深拆

仅靠“保 Rollout”降低了对齐损耗还不够，Forge V2.0 通过以下六大系统工程彻底榨干万卡与国产异构集群的有效算力：

1. **Predictive Scheduler + EPD（Encode–Prefill–Decode）分离与原位热切**：
   - *痛点*：每次权重更新都会使存量 KV Cache 失效，迭代初期爆发巨量全上下文重预填充（Reprefill）洪峰，随后又迅速转为 Decode 主导；静态 P/D 比例必然在两个相位各浪费一半算力。
   - *调优实现*：基于持续更新的 Profiling 表运行全局成本模型，提前预测负载相位切换；将推理实例拆分为 Encode / Prefill / Decode 三类角色，并支持**不重启进程、不重载权重的原位热切换（In-place Hot-Switching）**，单次角色切换仅需 **5–10 秒**。
   - *量化收益*：相比静态分配，有效 Rollout 吞吐提升 **>50%**；结合半异步调度，**P90 与 P99 策略滞后（Policy Lag）分别压降 37% 和 68%**。
2. **Fast MegaEngine（长尾轨迹专用加速引擎）**：
   - *痛点*：长程 Agent 任务的交互轮次与生成长度呈重尾分布，少数超长轨迹会导致批同步点严重“队头阻塞”（Straggler Effect）。
   - *调优实现*：构建基于**生产级多 Batch 持久化巨核（Multi-batch Persistent Megakernels）+ 静态执行图**的极低延迟引擎，将 MSA2 稀疏注意力、MoE 计算与 DSpark 投机解码融为一体，剥离跨进程调度与内核启动开销；调度器一旦预测到潜在长尾轨迹，实时将其路由至 Fast MegaEngine 加速清尾。
   - *量化收益*：在 DSpark 接受长度为 5 时，单请求生成速度突破 **>835 tok/s**，32 并发聚合吞吐高达 **4,550 tok/s**。
3. **Tree-MSA 与重路径优先（Heavy-Path-First）展平**：
   - *痛点*：多轮多分支 Agent 轨迹存在大量公共前缀，朴素树状合并在 1M 稀疏注意力下会造成严重的 Tree-Mask 碎片化；当超大树超过单行打包上限需要切分时，公共主干被迫多次冗余复制。
   - *调优实现*：将轨迹全部分支合并为单前缀树，并按**重路径优先（优先遍历最大子树）**展平为一维序列，将每个分支可见的祖先前缀聚合成最少数量的连续跨度（Contiguous Spans），在跨行切分时保住主干完整性，并与 Context Parallelism（CP）深度协同。
   - *量化收益*：在多轮工具调用基准（AutomationBench）上，随训练推进回复变长、分支变密，后期单步训练加速达 **1.77×**。
4. **多模态解耦（Multimodal Decoupling）**：
   - *痛点*：原生多模态模型在多轮 RL 中，ViT 视觉编码器既挤占主 Trainer HBM，又在多轮上下文中被重复前向计算，且仅存在于流水线并行（PP）首段造成严重 PP 负载不均。
   - *调优实现*：将视觉特征提取（ViT Activations）从主 Trainer 显存与计算图中解耦剥离。
   - *量化收益*：端到端训练吞吐额外提升 **5%–10%**。
5. **Unified Checkpoint Service 与按需专家热切**：
   - *痛点*：万卡 3T 参数同步带宽压力极大；MOPD 需要 40+ 冻结领域专家并行打分，若常驻 HBM 显存根本放不下。
   - *调优实现*：统一多级高速存储平面（共享文件系统 + Host DRAM + 加速器 HBM）与通用权重重排引擎，以内存级速率在万卡间流转权重，并支持按需动态热切换专家教师权重。
6. **国产受限算力软硬协同（昇腾 950DT / 阿里真武 M890）**：
   - *痛点*：国产异构超节点的 HBM 容量与带宽约为海外顶级芯片的一半，难以承载 2.74T + 1M 上下文 KV Cache。
   - *调优实现*：
     - **MFlashKV 异步存储卸载**：仅在 HBM 保留活跃索引与 Sink 块，其余冷 KV 卸载至本地/远程 SSD，通过 **4KiB 页对齐的 GPU/加速器驱动异步预取**使 IO 与前向/反向计算完全重叠；
     - **超节点算子融合**：将 QK/O GEMM 与 RMSNorm、RoPE、FP8 量化及 KV 写入深度融合，端到端开销直降 **~8%**；
     - **Indexer 独立剥离并发 + MSA2 投机 Online Softmax**：将稀疏注意力 Indexer 剥离至独立设备组与主模型前向并行，再获 **~10%** 端到端提速。

---

## 三、流派一深拆：系统级比特对齐派（Bitwise Exact / Zero-Mismatch）

这一流派追求在系统底层实现 $\log \pi_{\text{train}} \equiv \log \pi_{\text{rollout}}$（`logpdiff = 0`，KL = 0），从物理根源彻底消除引擎数值差。其核心博弈在于：**如何用最小的吞吐代价换取绝对确定性**。

### 3.1 Thinking Machines Lab：批次不变性算子（Batch-Invariant Ops）奠基

- **代表工作**：Horace He 等，《*Defeating Nondeterminism in LLM Inference*》（2025 年末）。
- **如何达成训推一致**：
  - 推翻了传统的“GPU 并发竞态假说”，实证单个 GPU 核在固定输入下是确定性的，真正导致 `temp=0` 不确定的元凶是**服务端动态 Batch Size 改变了内核内部的规约策略（Batch Invariance 失效）**。
  - 逐一改造 Transformer 中三大规约密集算子：
    1. **RMSNorm**：改为严格 Data-Parallel 核内固定规约树，使单条序列的归约路径完全不受同批其他序列数量影响；
    2. **MatMul（GEMM）**：禁用随 $M$ 维动态触发的 **Split-K / Stream-K** 优化，强制采用单一静态 Tile 配置，固定累加树结构；
    3. **Attention（Split-KV / FlashDecode）**：Decode 阶段为压榨并行度通常沿 KV 维切分（Split-KV），标准内核会根据序列长度和 Batch 动态调整切分块数；TML 改为**固定切分大小（Fixed Split-Size）策略**并统一 KV Cache 内存布局，消除边界归约漂移。
- **性能损耗与调优演进**：
  - 初版原型（集成于 vLLM `FlexAttention` 实验分支）因禁用动态 Split-K/Split-KV 且未深度融合图优化，推理性能损耗高达 **~61.5%**（仅保留约 38.5% 吞吐）。但它为整个行业指明了方向：后续 SGLang、vLLM、VeXact 与 Forge V2.0 的确定性算子均直接建立在“消除动态规约切分”这一第一性原理之上。

---

### 3.2 SGLang + slime / Miles（THUDM / RadixArk / LMSYS）

- **代表模型生态**：GLM-5 / GLM-5.2、Kimi-K2/K3 社区复现栈、Qwen 系列。
- **如何达成训推一致（双模式并行架构）**：
  1. **模式 A：Truly On-Policy (TOP) 比特级完全复现模式**
     - **推理侧（SGLang）**：开启 `--enable-deterministic-inference`，在 **FlashAttention 3（FA3）、FlashInfer、Triton** 三大 Attention 后端均落地批次不变内核，且攻克了与 **Chunked Prefill、Radix Cache（前缀树缓存）以及非贪婪采样（`temp > 0`）** 的兼容性难题。
     - **训练侧（Megatron-LM）**：同步开启确定性训练开关、配置 `CUBLAS_WORKSPACE_CONFIG` 固定 cuBLAS 工作空间、强制 **`NCCL_ALGO=Ring`** 锁定集合通信归约次序，实现两次独立 RL 训练曲线比特级 100% 重合。
  2. **模式 B：极速低精度 + 算法修正模式（FP8 + TIS/MIS + R3）**
     - 在万亿参数或追求极致吞吐时，放开推理引擎使用 FP8 W8A8 线性层与 FP8 KV Cache，通过 **Packed-scale 权重同步**紧耦合量化状态，并在训练端引入 **TIS / MIS** 与 **Rollout Routing Replay (R3)** 吸收残余漂移。
- **性能是怎么调优上去的**：
  1. **CUDA Graphs 压降确定性开销（61.5% → 34.35%）**：批次不变内核因为取消了部分动态合并，CPU 侧内核发射与小算子碎片开销显著放大。SGLang 通过深度适配 **CUDA Graphs** 捕获确定性执行路径，将确定性推理相对普通模式的开销从 TML 原型的 **61.5%** 腰斩至 **34.35%**（相对未优化确定性基线实现 **2.8× 加速**），同时完整保留 Radix Cache 前缀命中收益。
  2. **Miles P2P RDMA / Mooncake 极速权重同步**：在 1T 参数级模型（如 Kimi-K2）训推分离架构中，传统集合通信同步权重高达 >50 秒。Miles 集成 **Mooncake TransferEngine 单边 RDMA WRITE** 与流水线重叠，将万亿级权重同步时间直接压至**个位数秒（极端优化可达 1.2–1.3 秒）**。

---

### 3.3 ByteDance Seed：verl + VeXact（零误差基线与生产级混合引擎）

- **代表工作**：*verl*（HybridFlow 工业版）与 *VeXact*（arXiv:2605.14220，《*Diagnosing Training-Inference Mismatch in LLM Reinforcement Learning via a Zero-Mismatch Reference*》）。
- **如何达成训推一致**：
  1. **VeXact（严格零误差 Rollout 引擎，$\Delta t = 0, \text{KL} = 0$）**：
     - **消灭跨引擎代码分叉**：直接复用 **VeOmni FSDP** 的自包含 HuggingFace 模型代码定义来构建 Rollout 引擎，从架构上根除“vLLM 一套代码、FSDP 另一套代码”的基因差异。
     - **算子级强制对齐**：全链路启用批次不变内核（固定 Tile 与规约顺序），并在 Attention 模块中**显式关闭 KV-splitting**，确保 Dense 与 MoE 模型在 Rollout 与 FSDP 训练前向的 `logprob` 严格位级相等。
  2. **verl 生产级双轨防线**：
     - **系统侧**：支持 `batch_invariant=true` 开关与填充公式对齐，探索 0-diff 对齐；
     - **算法侧（Rollout Correction 完整工具箱）**：内置 **Token-TIS**（最稳健默认项）、**Seq-MIS**（序列级混合重要性采样，注意在 $T \times \text{KL} \ge \text{CLAMP}$ 时易发生 ESS 崩塌）以及 **Geo-RS（Geometric Rejection Sampling，如 `decoupled_geo_rs_token_tis`）**，用几何均值安全剪除有毒长尾轨迹而不引发方差剧震。
- **性能是怎么调优上去的**：
  1. **VeXact 的确定性吞吐挽回**：单纯关闭 KV-split 与固定 Tile 会导致严重降速，VeXact 通过集成**融合 MoE 内核（Fused MoE）、融合线性交叉熵（Fused Linear Cross-Entropy）、Paged KV Cache + 乐观 KV 分配（Optimistic KV Allocation）、Chunked Prefill、Pipeline Parallelism 与 CUDA Graphs**，在 H100/B200 集群上把零误差基线做到了可供大规模 MoE 实际跑训的可用吞吐。
  2. **verl 的 3D-HybridEngine 零冗余 Resharding**：在同卡混布架构中，训练态为 FSDP / Megatron 3D 并行（TP+PP+DP），推理态为 vLLM/SGLang 推理拓扑。3D-HybridEngine 绕过传统序列化与冗余显存拷贝，直接在显存内执行跨并行拓扑的张量重映射，大幅削减相位切换时的通信与显存峰值。
  3. **FP8 Block-wise Scaling 加速**：在 Hopper/Blackwell 上结合 Transformer Engine 的块级 FP8 缩放与 vLLM FP8 线性/MoE 内核及 `kv_cache_dtype=fp8_e4m3` 加速 Rollout，再由 Rollout Correction 闭环吸收精度差。

---

### 3.4 vLLM（`VLLM_BATCH_INVARIANT=1`）+ Inferact `zero-mismatch-rl` + FlashRL

这三个紧密围绕 vLLM 生态的项目代表了开源社区在**“内核复用 + 低比特提速”**方向上的三条互补路径：

1. **vLLM 原生批次不变模式（`VLLM_BATCH_INVARIANT=1`）**：
   - *一致机制*：在 Compute Capability $\ge 8.0$（A100/H100/H200）上强制 RMSNorm、MatMul 与 FlashAttention（限制 Split-KV 并回退至确定性累加路径）使用批次不变内核；配合 TorchTitan 实现 BF16 GRPO 零崩溃。
   - *性能代价与限制*：吞吐损耗通常在 **~30%+** 量级；与部分激进的 CUDA Graph 动态形状优化及前沿混合线性注意力（如 Mamba/GDN）存在兼容性限制。
2. **Inferact `zero-mismatch-rl`（与 Forge V2.0 殊途同归的开源范式）**：
   - *一致机制*：直击“双引擎分叉”痛点——**让训练前向直接调用 vLLM 的推理优化内核**，并为这些推理原语挂载梯度追踪/自定义反向传播（VJP / Autograd），从根源上做到“前向同一套核，反向照常求导”，配合 C0–C10 分层验证阶梯，将 Dense、MoE、Mamba 混合架构及 MTP 模块全面拉齐至 `diff = 0`。
   - *性能优势*：由于不再强迫推理引擎降级去迁就慢速训练算子，Rollout 几乎完整保留了生产推理引擎的吞吐红利。
3. **FlashRL（Liyuan Liu 等，低比特 Rollout 提速标杆）**：
   - *一致机制*：面向 **W8A8 INT8 / FP8 线性层 + FP8 KV Cache** 推理与 BF16 训练的混合栈，核心使用 **Truncated Importance Sampling（TIS，典型裁剪阈值 $C=2$）** 在数学上桥接低比特分布偏移，并配合每步权重更新时的**动态量化缩放因子重校准**；其后续社区延伸路线同时探索定制对齐内核，力争在零 `logpdiff` 下保留 **~90%+** 峰值 Rollout 速度。
   - *性能收益*：通过 W8A8/FP8 + FP8 KV Cache 突破显存带宽墙，大幅压缩单步 RL 生成墙钟时间。

---

### 3.5 华为昇腾生态：`MindSpeed-RL` + `vllm-ascend`（对标 Forge V2.0 国产算力实践）

昇腾 NPU（Atlas 900 A3 / 800T A3 / 950DT）在训推一致与性能优化上形成了独具特色的软硬协同闭环，与 MiniMax Forge V2.0 适配昇腾 950DT 的路线形成极佳互参：

- **如何达成训推一致**：
  1. **底层确定性算子栈**：在 `vllm-ascend` 编译期构建基于 **AscendC 的定制 `batch_invariant_ops`**，配置 `rl_config.enable_batch_invariant: true`（或 `VLLM_BATCH_INVARIANT=1`）与 `enable_training_consistency: true`（对齐训推双侧 Attention 后端如 FA3 优化），并在诊断 BI 时于昇腾侧启用 `torch_npu.npu.set_deterministic_level(3)`。
  2. **MoE 路由重放（Router Replay / R3）**：针对 DeepSeek-R1/V4、Qwen3.5 MoE 等模型，支持将 `vllm-ascend` Rollout 期的路由/索引状态重放至 MindSpeed 训练侧；同时遵循严格验收纪律——定位期借用 `routing replay` 隔离下游，最终全量 L3 验收关闭 `routing replay` 验证自然路由 `logpdiff = 0`。
  3. **五维正交定位与三层递进门禁**：通过 **A/A 重复性 → BI 批次不变 → PD 阶段一致 → 训推双前向（旧 logp 重算 + 带梯度 Actor 前向）→ Refit 策略同步**五维正交隔离，逐算子单轴二分与真实重放锁定首差异，再经 L1 减层 → L2 机时受限全量并行 → L3 原始拓扑全量闭环验收（配合 `Qwen3.5-35B-A3B`、`DeepSeek`、`GLM` 实战沉淀）。
- **性能是怎么调优上去的**：
  1. **Integrated Worker 训推共卡架构（`use_integrated_worker: true`）**：Actor 训练态与推理态分时复用同一批 NPU，利用 Host 内存与 NPU HBM 高效卸载（Offload）与重载，消除跨池大权重同步通信墙。
  2. **六方面性能归因与 CANN 热点算子优化**：在通过 `logpdiff = 0` 后，通过**模块级/开关级消融 + Attention P/D 单算子建模 + 固定长度（如 8192/1024）与真实长尾双负载配对基准**，结合 CANN 算子知识库重构热点算子，在 64k 长序列 RL 中跑出 **120+ TPS/卡** 高吞吐。
  3. **与 Forge V2.0 昇腾方案的对比启示**：开源昇腾栈目前仍以 **BF16 确定性算子 + 共卡卸载**为主流；而 Forge V2.0 在昇腾 950DT 上进一步向前推进了两步——**FP4/FP8 全栈 QAT 统一布局**（直接把显存与带宽压力压到 1/4–1/2）与 **MFlashKV SSD 异步预取 + Indexer 剥离并发**，为国产算力迈向 3T/1M 级 RL 提供了极具参考价值的演进方向。

---

## 四、流派二深拆：结构化状态重放派（Structural Replay）

这一流派的哲学极为务实：**既然 90% 的 MoE RL 崩塌源自“离散决策突变”而非微小的线性层舍入误差，那么无需重写昂贵的确定性 GEMM 内核，只需以极小带宽代价记录并重放离散状态即可！**

### 4.1 Xiaomi MiMo & 北京大学：Rollout Routing Replay（R3）

- **代表论文**：《*Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers*》（已被 Megatron-Core、NVIDIA NeMo-RL、Miles、verl 广泛原生集成）。
- **如何达成训推一致**：
  - **定量诊断发现**：在 MoE 模型（如 Qwen3-30B-A3B）的跨引擎 RL（vLLM/SGLang + Megatron-Core）中，单次前向平均存在 **~10% 的 Token-Layer 级路由分歧**；叠加多层串联后，绝大多数 Token 在训练与推理时激活的专家组合都已偏离。
  - **R3 核心机制**：
    1. **Rollout 记录**：推理引擎生成每个 Token 时，记录每层 MoE Router 最终选中的 Top-$K$ 离散专家索引集合 $\mathcal{E}_{l,t}^{\text{roll}}$；
    2. **Training 重放（且不断梯度）**：训练前向跳过离散 Top-$K$ 重新选举，**强制将 Token 分发给 $\mathcal{E}_{l,t}^{\text{roll}}$ 中的专家**；但关键在于——**Router 门控网络依然用当前训练权重 $\theta$ 动态计算这 $K$ 个专家的连续组合权重（Softmax/Sigmoid Gating Weights）**，从而完好保留了流向 Router 参数的反向传播梯度！
- **性能代价与优势分析**：
  - **极低开销**：推理侧**零算子降速**；额外开销仅为每 Token 存储/传输 $L \times K$ 个 `uint8`/`int16` 专家编号（例如 64 层、Top-8 仅需 512 字节/Token，相比 KV Cache 与激活几乎可忽略）。
  - **显著收益**：直接将 MoE 的训推策略 KL 散度**砍半至接近 Dense 模型水平**，彻底消除 Qwen3-30B-A3B 等 MoE 模型的突发性训练崩溃。
  - **局限性**：不消除 Attention/MLP 层的浮点与量化误差，通常需与 TIS 或其他算法护栏配合；且对于追求自然路由零差异（如部分严苛验收）的场景，仍需底层算子对齐。

---

### 4.2 DeepSeek-V3.2：四大稳定支柱（Keep Routing + Keep Sampling Mask）

DeepSeek-V3.2 在 Section 3.1（*Scaling GRPO*）中将后训练 RL 算力规模推升至**超过预训练算力的 10%+**，其给出的是一套数学极为严密、工程开销极低的**四位一体稳定性配方**：

1. **Keep Routing（保持路由路径）**：与 R3 同源，Rollout 记录每 Token 激活的 MoE 专家路径，训练前向严格强制沿同一专家子空间执行，杜绝跨步/跨引擎引发的参数子空间跳变。
2. **Keep Sampling Mask（保持采样截断掩码 — 独创核心突破）**：
   - *根因*：生产推理几乎必然启用 **Top-p / Top-k 截断采样**以保生成质量。截断后的行为策略 $\pi_{\text{old}}$ 仅在存活子词表 $\mathcal{V}_t^{\text{mask}}$ 上有非零概率，其余词表概率为 0；如果训练端仍在全词表上做 Softmax 计算 $\pi_\theta$，则违背了重要性采样“新旧策略共享同一动作支撑集”的基本假设，导致低概率尾部截断处的梯度与 KL 严重失真。
   - *实现*：Rollout 时记录每步采样存活的离散词表掩码 $M_t^{\text{sample}}$ 并随轨迹回传，训练端在计算 $\pi_\theta$ 的策略损失与 KL 散度前**重新施加同一截断掩码并重新归一化**，保证新旧策略在完全一致的截断动作空间内博弈。
3. **Unbiased KL Estimate（修正 Schulman $K_3$ 估计器偏置）**：
   - 标准 $K_3$ 估计器在 $\pi_\theta \ll \pi_{\text{ref}}$ 时会产生无界放大的噪声梯度。DeepSeek-V3.2 引入当前策略与采样策略的重要性比率做重加权，得到无偏 KL 估计：
   $$\mathbb{D}_{\text{KL}}^{\text{unbiased}}(o_{i,t}) = \frac{\pi_{\theta}(o_{i,t} \mid q, o_{i,<t})}{\pi_{\text{old}}(o_{i,t} \mid q, o_{i,<t})} \left( \frac{\pi_{\text{ref}}(o_{i,t})}{\pi_{\theta}(o_{i,t})} - \log \frac{\pi_{\text{ref}}(o_{i,t})}{\pi_{\theta}(o_{i,t})} - 1 \right)$$
4. **Off-Policy Sequence Masking（离策略序列二值掩码）**：
   - 对单条轨迹 $o_i$ 引入二值掩码 $M_i \in \{0, 1\}$，当轨迹因多轮 mini-batch 复用或跨引擎差异导致策略散度超限时直接屏蔽该负样本轨迹梯度，防止离群负样本毒化更新：
   $$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q, \{o_i\}_{i=1}^G \sim \pi_{\text{old}}} \left[ \frac{1}{G} \sum_{i=1}^G M_i \cdot \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min \!\left( \rho_{i,t} \hat{A}_i,\ \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) \hat{A}_i \right) - \beta \mathbb{D}_{\text{KL}}^{\text{unbiased}} \right]$$

- **性能调优评估**：这套方案对推理引擎几乎**零算子侵入（~0% 推理吞吐惩罚）**，完整释放了 DeepSeek 自研 FP8 细粒度量化 GEMM、MLA 与 DualPipe 的极致吞吐，是“极高性价比稳定大规模 MoE RL”的典范。

---

## 五、流派三深拆：算法侧分布修正与极致异步流派（Algorithmic Mitigation & Async Systems）

这一流派的核心理念是：**彻底解绑推理引擎与训练引擎的底层算子约束，让推理端以 100% 满血优化（FP8/动态合批/完全异步）狂飙吞吐，而把由此引入的引擎数值差与策略滞后交给精细化的统计修正算法与异步调度器化解。**

### 5.1 Feng Yao 等：TIS / MIS 与 DLC（误差拆解）

- **代表论文**：《*Your Efficient RL Framework Secretly Brings You Off-Policy RL Training*》与 NeurIPS《*On the Rollout-Training Mismatch in Modern RL Systems*》。
- **训推一致机制**：
  - 显式将推理引擎分布记为 $\mu$、训练引擎分布记为 $\pi_\theta$，计算比率 $\rho_t = \pi_\theta(a_t \mid s_t) / \mu(a_t \mid s_t)$：
    - **TIS（Truncated Importance Sampling）**：设置上界常数 $C$（常见 $C=2$），以 $\min(\rho_t, C)$ 压制离群正爆炸比率；
    - **MIS（Masked Importance Sampling）**：直接将超出阈值的异常 Token 权重置 0 丢弃；
    - **DLC（Discrepancy-Lag Correction）**：进一步将采样误差拆解为“近似恒定的引擎数值差（Numerical Engine Discrepancy）”与“随步数累积的异步策略滞后（Policy Lag）”，分别施加中心化校准、比率裁剪与周期性采样器重同步。
- **性能与边界**：**推理端 0% 算子侵入**，已成 verl/slime/ROLL 标配安全带；但纯单侧 TIS 无法修正路由翻转，且当长程轨迹中 $\pi_{\text{train}} \ll \pi_{\text{roll}}$ 出现极端下偏离群值时，单侧裁剪无能为力——这直接催生了蚂蚁的 **IcePop**。

---

### 5.2 Ant Group（InclusionAI）：Ring-1T / IcePop + AReaL

蚂蚁百灵团队在万亿参数思考模型 **Ring-1T**（总参 1T / 激活 50B MoE）与全异步 RL 系统 **AReaL** 上，把“算法双侧掩码 + 全异步解耦吞吐”推向了极致：

1. **IcePop（双侧区间掩码与裁剪 — 解决万亿 MoE 崩塌）**：
   - 定义训推概率比 $r_k = \frac{\pi_{\text{train}}(y_k)}{\pi_{\text{rollout}}(y_k)}$，引入**双侧硬掩码**与裁剪：
   $$M(k) = \begin{cases} 1, & \text{if } \alpha \le r_k \le \beta \\ 0, & \text{otherwise} \end{cases}$$
   - **关键超参消融结论（Ring-1T 实证）**：
     - **默认最优区间 $[\alpha, \beta] = [0.5, 5.0]$**：既能精准剔除上下两端极端失配的毒化 Token，又能充分保留长思考链（Long-CoT）的有效探索多样性；
     - **过窄区间 $[0.5, 2.0]$**：反而触发剧烈不稳定与梯度范数飙升（因误杀了过多合法探索 Token）；
     - **过宽区间 $[0.4, 5.0]$**：虽仍可稳定，但放行了更多高对数概率畸变的噪声 Token。
2. **AReaL 全异步系统（性能如何飙升至 2.77×）**：
   - *传统同步瓶颈*：同步 RL 必须等一批中最长的长尾推理全部写完才能切入训练，GPU 长期处于严重空转。
   - *四大性能调优机制*：
     1. **彻底的异步解耦（Fully Asynchronous Decoupling）**：Rollout Worker 与 Trainer Worker 物理隔离、持续并行运转，通过 Replay Buffer 异步生产/消费轨迹，彻底消除同步栅栏气泡；
     2. **可中断生成（Interruptible Generation）**：允许推理端在权重更新到达时平滑中断/续跑在途长请求，不因个别慢请求卡死全局刷新；
     3. **动态批处理与序列打包（Dynamic Batching）**：针对变长 CoT 序列动态拼批，极大提升显存与算力饱和度；
     4. **滞后上界控制（Staleness Bound $\eta$）+ Decoupled PPO**：动态调节 Rollout 与 Trainer 的算力配比将最大数据陈旧度锁死在 $\eta$ 内，并用 Decoupled PPO 将产生陈旧数据的行为策略与近端更新策略数学解耦，防止裁剪中心偏移。
   - *实测收益*：在同等 GPU 规模的数学与代码推理任务上，AReaL 较传统同步 RL 实现了高达 **2.77× 的端到端训练加速**，且最终任务精度持平甚至反超。

---

### 5.3 Alibaba Qwen（GSPO）+ Alibaba ROLL / ROLL Flash

阿里体系在算法层（Qwen 团队）与系统层（ROLL 团队）双线发力：

1. **GSPO（Group Sequence Policy Optimization — 序列级重要性比率）**：
   - *洞见*：RLVR 奖励本质上是**序列级（Sequence-level）**的，但 GRPO 却在 **Token 级**做单样本重要性采样与裁剪，导致 MoE 路由微抖动在长链条上逐 Token 放大并被错误裁剪。
   - *核心公式*：GSPO 将重要性比率上升至整条序列的**长度归一化几何平均**：
   $$s_i(\theta) = \left( \frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{\text{old}}}(y_i \mid x)} \right)^{\frac{1}{|y_i|}} = \left( \prod_{t=1}^{|y_i|} \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})} \right)^{\frac{1}{|y_i|}}$$
   $$J_{\text{GSPO}}(\theta) = \mathbb{E}_{x, \{y_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}} \left[ \frac{1}{G} \sum_{i=1}^G \min \!\left( s_i(\theta)\hat{A}_i,\ \operatorname{clip}(s_i(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i \right) \right]$$
   - *一致性价值*：序列级几何平均天然充当了“低通滤波器”，把 MoE 高频单 Token 路由波动与微小精度差在序列维度平滑掉，在许多场景下甚至可以免去复杂的 Routing Replay 基础设施。
2. **Alibaba ROLL / ROLL Flash（性能调优引擎）**：
   - **`AutoDeviceMapping`**：针对 Actor / Critic / Reference / Rollout / 沙盒环境等异构角色，自动规划最优 GPU 拓扑映射，避免训练与推理破坏性显存争抢；
   - **`DynamicSamplingScheduler` + `RollPacker`**：样本级细粒度生命周期调度、动态复制与长度打包，消灭长尾空泡；
   - **ROLL Flash 全异步队列 + NCCL Offload / Suspend-Resume 弹性重叠**：允许空闲训练卡在间隙动态挂起并切换支援 Rollout 生成，最大化千卡集群 FLOPs 利用率，同时结合 Advantage Whitening 与 Dual-Clip Loss 兜底稳定性。

---

### 5.4 OpenRLHF & Moonshot `checkpoint-engine`（状态不变与权重同步极限优化）

1. **OpenRLHF（开源轻量全能标杆）**：
   - **一致性核心——Token-in-Token-out（TITO）**：在多轮工具调用 Agent RL 中，严禁把模型输出解成字符串再拼回 Chat Template 重新 Tokenize（极易引入 BPE 边界合并错位导致 Loss 对不上），强制原始 Token ID 序列在推理引擎与训练 Loss 之间原样流转，实现多轮交互零分词漂移。
   - **性能调优三板斧**：
     - **vLLM Level-2 Sleep Mode 共卡**：在 Ray Placement Group 编排下（`--train.colocate_all --vllm.enable_sleep --ds.enable_sleep`），训练期将 vLLM 置入 Level-2 睡眠，释放 KV Cache 并卸载权重腾出 **90%+ 显存**给 DeepSpeed/FSDP，大幅降低中小集群显存门槛；
     - **NCCL GPU-to-GPU 权重广播（`--vllm.sync_backend nccl`）**：绕过慢速 Host 路径直接 GPU 间广播参数；
     - **Partial Rollout 重叠**：配合 `--train.partial_rollout_enable` 与 vLLM 暂停/恢复机制，使权重同步与 Rollout 流水线重叠。
2. **Moonshot AI `checkpoint-engine`（Kimi-K2 万亿权重同步极限优化）**：
   - *直击 Refit 瓶颈*：对于 1T 参数的 **Kimi-K2** MoE，异步分离架构下每次参数更新如果卡住 50 秒以上，不仅吞吐大跌，还会直接把 Policy Lag 拉爆引发严重训推滞后。
   - *双模式极速传输*：
     - **Broadcast Mode（静态集群同步）**：CPU 侧持分片引用 → H2D 拷贝 → 共享 CUDA IPC 缓冲广播，在 256 训练卡 → 128 推理卡上将 1T 模型同步压至 **~20 秒**；
     - **P2P RDMA Mode（弹性/异步集群）**：基于 **Mooncake TransferEngine 单边 RDMA WRITE**（彻底绕过远端 CPU 与内核协议栈），并将 H2D 拷贝、投影融合、量化与异步全局屏障全部藏在多阶段传输流水线之下，把 **1T Kimi-K2 跨机参数更新压缩至 1.2–1.3 秒**！

---

## 六、全网 12 大框架横向全景对比矩阵与演化图谱

### 6.1 12 大代表体系终极横评总表

| 框架 / 体系 | 所属机构 | 核心流派 | 训推一致达成手段 | 推理 / E2E 一致性损耗 | 核心性能调优杀手锏 | MoE / 低比特支持 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Forge V2.0**（MiniMax M4） | MiniMax | **比特对齐 + 全栈QAT + RAR + CISPO** | 共享 Quantizer/字节布局；Router & Indexer 比特等价核；`split-k=1` & 固定 TP 树；FP4/FP8 QAT 闭环；RAR；CISPO | **极低**：Rollout 损 **2.75%**，Train 损 **12.50%**，**E2E 效率 95.64%** | EPD **5–10s** 原位热切（**+50%+** 吞吐）；Fast MegaEngine（**>835 / 4,550 tok/s**）；Tree-MSA（**1.77×**）；ViT 解耦（**+5%–10%**）；MFlashKV SSD 预取；融合（-8%）+ Indexer 剥离（+10%） | **2.74T MoE + 1M MSA2 + FP4/FP8 + 国产异构万卡** |
| **Thinking Machines Lab** | Thinking Machines | **比特对齐（奠基）** | 改造 RMSNorm / 静态 Tile 非 Split-K MatMul / Fixed-Split Attention 实现批次不变 | **高**：PoC 原型推理损耗 **~61.5%** | 确立“消除动态规约切分”的第一性原理，为 SGLang/vLLM 提供算子蓝图 | Dense / BF16 理论验证为主 |
| **SGLang + slime / Miles** | THUDM / RadixArk / LMSYS | **双模：TOP 比特对齐 / 算法修正** | TOP：FA3/FlashInfer/Triton 批次不变核 + RadixCache/Chunked Prefill 兼容 + Megatron 确定性 + 固定 NCCL Ring；算法模：FP8 + TIS/MIS + R3 | TOP 模式推理损耗 **~34.35%**；算法模式 **~0%** | **CUDA Graphs** 压开销 61.5%→34.35%（**2.8×** 提速）；Miles **Mooncake P2P RDMA** 1T 权重同步 >50s→**个位数秒** | 全面支持 MoE（GLM-5 / Kimi-K2）与 FP8 |
| **verl + VeXact** | ByteDance Seed | **统一代码栈零误差 + 算法工具箱** | VeXact 复用 VeOmni FSDP 代码栈 + 批次不变核 + 关 KV-split（$\Delta t=0, \text{KL}=0$）；verl 提供 `batch_invariant` + Token-TIS / Seq-MIS / Geo-RS | VeXact 存在步级吞吐折损；verl 算法模 **~0%** | VeXact 融合 MoE/Linear CE + 乐观 KV 分配 + CUDA Graphs/PP；verl **3D-HybridEngine 零冗余 Resharding** + FP8 Block-wise | 支持 Dense / MoE 与 FP8 Rollout |
| **vLLM + Inferact `zero-mismatch-rl`** | vLLM / Inferact | **推理核复用训练 + 批次不变** | `VLLM_BATCH_INVARIANT=1`；Inferact 让训练前向直接调用 vLLM 推理核并挂自定义 VJP/Autograd，消灭跨栈分叉 | vLLM BI 约 **~30%+**；Inferact 复用推理核极低推理损耗 | 完整保留 vLLM 生产推理核速度，C0–C10 分层定位 | 支持 Dense / MoE / Mamba / MTP |
| **FlashRL** | 社区 / 学术界 | **低比特 Rollout + TIS / 定制对齐** | W8A8 INT8 / FP8 线性层 + FP8 KV Cache + TIS（$C=2$）+ 动态缩放重校准；定制对齐内核探索 | TIS 模推理 **0%**；定制对齐目标保留 **~90%+** | 低比特 Rollout + FP8 KV Cache 突破显存带宽墙，大幅压缩单步生成时间 | 支持 FP8 / INT8 量化 Rollout |
| **`MindSpeed-RL` + `vllm-ascend`** | 华为昇腾生态 | **昇腾 BI 算子 + 路由重放 + SOP** | AscendC `batch_invariant_ops`、`set_deterministic_level(3)`、FA3 对齐、Router Replay、五维正交定位与 L1–L3 门禁 | 视模型/并发而定，配对验收严格量化降幅 | **Integrated Worker 训推共卡卸载** + CANN 热点算子重构，64k 长序列 **120+ TPS/卡** | 昇腾 Atlas A3 / 950DT + Qwen/DeepSeek/GLM MoE |
| **Rollout Routing Replay (R3)** | 小米 MiMo & 北大 | **结构化状态重放（MoE）** | Rollout 记录 Top-$K$ 专家掩码，Training 前向强制重放且保留 Router 门控权重梯度回传 | **近 0%**（仅增极小索引存储/传输） | 几乎零推理速度惩罚下将 MoE 跨栈 KL 散度直接腰斩，无缝插入 Megatron/NeMo-RL/Miles/verl | 专为 MoE 设计，兼容 FP8 |
| **DeepSeek-V3.2** | DeepSeek | **双状态重放 + 无偏 KL + 序列掩码** | **Keep Routing** + **Keep Sampling Mask**（对齐 Top-p/k 截断词表）+ **Unbiased KL Estimate** + **Off-Policy Sequence Masking** | **近 0%** 推理算子开销 | 完整释放 FP8 细粒度 GEMM、MLA 与 DualPipe 极致性能，支撑 >10% 预训练算力占比的超大规模 RL | 顶级超大规模 MoE + FP8 |
| **Ring-1T / IcePop + AReaL** | Ant Group（InclusionAI） | **双侧算法掩码 + 全异步解耦** | **IcePop** 双侧区间掩码裁剪 $[\alpha, \beta]=[0.5, 5.0]$；**AReaL** Staleness Bound $\eta$ + Decoupled PPO | **0%** 推理算子开销 | **AReaL 全异步解耦 + Interruptible Generation + Dynamic Batching**，实现 **2.77×** 端到端加速 | 验证于万亿参数 **Ring-1T（50B 激活）** MoE |
| **Qwen GSPO + ROLL / ROLL Flash** | Alibaba | **序列级算法修正 + 弹性异步调度** | **GSPO** 序列级几何平均重要性比率平滑 MoE 路由抖动；ROLL 辅以 Advantage Whitening 与 Dual-Clip | **0%** 推理算子开销 | **`AutoDeviceMapping` + DynamicSamplingScheduler / RollPacker + NCCL Suspend-Resume 弹性 GPU 重叠** | 原生适配 Qwen Dense / MoE 千卡集群 |
| **OpenRLHF + Moonshot `checkpoint-engine`** | OpenRLHF / Moonshot | **TITO 状态一致 + 极速权重同步** | OpenRLHF **Token-in-Token-out** 杜绝多轮重分词漂移；`checkpoint-engine` 极限压低 Refit 延迟以控制 Policy Lag | **0%** 推理算子开销 | OpenRLHF **vLLM Level-2 Sleep 释放 >90% 显存共卡** + NCCL 广播 + Partial Rollout；Moonshot **Mooncake 单边 RDMA** 将 1T 同步压至 **1.2–1.3s** | 通用多卡共卡 / 1T Kimi-K2 分离集群 |

### 6.2 比特对齐路线：推理效率保留率量化对比

```mermaid
xychart-beta
    title "比特级训推对齐路线：推理 (Rollout) 吞吐保留率对比 (%)"
    x-axis ["Thinking Machines PoC", "SGLang TOP (CUDA Graph)", "vLLM BI (~70%估)", "FlashRL 定制对齐", "MiniMax Forge V2.0"]
    y-axis "相对未对齐基线的推理吞吐保留 (%)" 0 --> 100
    bar [38.5, 65.65, 70.0, 90.0, 97.25]
```

### 6.3 权衡空间定位图：一致性严格度 × 吞吐与扩展性

```mermaid
flowchart LR
    subgraph HighStrict["高严格度区：位级/近位级一致 (logpdiff -> 0)"]
        direction TB
        N1["Forge V2.0｜综合帕累托前沿｜E2E 95.64% · 3T/1M/FP4/万卡"]
        N2["Inferact zero-mismatch-rl｜训练复用推理核+VJP｜开源低损对齐新范式"]
        N3["SGLang TOP / VeXact / vLLM BI｜严格诊断与可复现基线｜KL=0 · 推理损耗 30%-35%+"]
    end

    subgraph MidStrict["高性价比手术区：消除离散突变 (近零推理损耗)"]
        direction TB
        N4["DeepSeek-V3.2｜Keep Routing + Keep Sampling Mask + Unbiased KL + Off-Policy Mask"]
        N5["Xiaomi R3 / NeMo-RL｜记录重放 MoE Top-K 路由｜KL 腰斩 · 极易集成"]
    end

    subgraph AlgoZone["零侵入极致吞吐区：算法吸收 + 异步解耦"]
        direction TB
        N6["Ant Ring-1T (IcePop) + AReaL｜双侧掩码 [0.5, 5.0] + 全异步 2.77x"]
        N7["Qwen GSPO + Alibaba ROLL｜序列级几何平均 + 弹性 GPU 重叠"]
        N8["verl Rollout Correction / FlashRL / OpenRLHF｜TIS/Geo-RS + FP8/Sleep/TITO"]
    end

    AlgoZone -. "叠加 MoE/长程漂移压力" .-> MidStrict
    MidStrict -. "叠加 FP4/1M Agent 严苛要求" .-> HighStrict
```

---

## 七、跨框架性能调优方法论总谱：五大工程战场实战清单

通过横切全网 12 大体系，可以清晰地看到：**“达成训推一致”与“把性能调优上去”绝不是割裂的两个步骤，而是围绕五大工程战场的协同博弈。**

### 战场 1：把“一致性税”压到 5% 以内（算子与计算图优化）
- **招式 1 — 不对称代价转移（“保推让训”）**：学习 Forge V2.0 与 Inferact `zero-mismatch-rl`，**绝不让占时 75%+ 的 Rollout 去迁就慢速训练算子**；反过来让训练前向复用推理引擎的量化布局与核函数（挂载自定义 VJP/Autograd），把 10%–15% 的对齐成本留在占时小的训练前向上，将端到端综合损失压至 **<5%**。
- **招式 2 — CUDA Graphs 消灭确定性碎片开销**：批次不变算子往往削弱了动态算子融合与自动调优，极易暴露 Host 侧 Launch 瓶颈；像 SGLang 与 VeXact 一样全面接入 CUDA Graphs，单这一项即可把确定性推理损耗从 **61.5% 砍至 34.35%**（提速 2.8×）。
- **招式 3 — 持久化巨核与深层算子融合**：在长尾 Decode 热点上，采用 Forge V2.0 的 **Fast MegaEngine** 思路（持久化巨核 + 静态图融合 Attention/MoE/投机采样）或昇腾超节点的 **QK/O+RMSNorm+RoPE+FP8+KV 写入融合（-8%）+ Indexer 剥离并发（+10%）**，直接把一致性带来的算子税“挣回来”。

### 战场 2：突破显存墙与带宽墙（精度闭环与显存复用）
- **招式 1 — QAT–RL–Serving 低比特三合一**：放弃“BF16 训练 + FP8 推理”的割裂方案，向 Forge V2.0 看齐——在中训阶段导入分层混合精度 QAT（路由专家 FP4 + 主干/共享专家 FP8 + 反向 BF16），既消除量化断层导致的 TIM，又直接将 HBM 带宽占用砍至 1/4–1/2。
- **招式 2 — 分层异步存储卸载（MFlashKV）**：面对 1M 超长上下文与 HBM 受限硬件，把冷 KV 卸载至 SSD 并通过 **4KiB 页对齐的设备驱动异步预取**完全掩盖 IO 延迟。
- **招式 3 — 共卡显存分时复用**：中小至千卡集群采用 **vLLM Level-2 Sleep Mode（OpenRLHF，释放 >90% 显存）**、**MindSpeed Integrated Worker** 或 **verl 3D-HybridEngine**，在单批卡上实现无 OOM、零冗余拷贝的训推切换。

### 战场 3：击穿万亿模型权重同步（Refit）瓶颈
- **演进阶梯**：文件/TCP 同步（数分钟） → **NCCL GPU 广播**（OpenRLHF / Moonshot Broadcast Mode，1T 模型约 **20 秒**） → **3D-HybridEngine 显存内零冗余重分片**（verl 共卡） → **Mooncake 单边 P2P RDMA WRITE + 流水线掩盖 H2D/量化/屏障**（Moonshot `checkpoint-engine` & Miles，1T 模型压至 **1.2–1.3 秒**） → **Unified Checkpoint Service 多级存储平面 + 按需专家热切**（Forge V2.0，支撑万卡 3T + 40+ 教师动态流转）。
- **一致性耦合价值**：Refit 越快，异步/半异步模式下的策略滞后（Policy Lag）越低，训推一致的算法压力就越小。

### 战场 4：消灭长尾轨迹阻塞与相位气泡（调度层革命）
- **相位失衡治理**：针对权重刷新引发的 KV 失效与 P/D 比例震荡，部署 **Predictive Scheduler + EPD 5–10 秒原位热切**（Forge V2.0，有效吞吐 **+50%+**，P99 Policy Lag **-68%**）或 **ROLL NCCL Suspend-Resume 弹性 GPU 支援**。
- **长尾清尾治理**：同步架构采用 **Partial Rollout + 专用极低延迟长尾引擎路由**（Fast MegaEngine）；分离集群直接升级为 **AReaL 全异步解耦 + Interruptible Generation + Staleness Bound $\eta$**（端到端提速 **2.77×**）。

### 战场 5：长上下文前缀复用、多模态剥离与投机采样闭环
- **前缀树重路径展平**：多轮分支 Agent 场景务必落地 **Tree-MSA（Heavy-Path-First）**，杜绝树掩码碎片化与跨行前缀重算（后期单步提速 **1.77×**）；推理侧确保 **Radix Cache** 与批次不变内核兼容。
- **多模态解耦**：原生 VLM/多模态 RL 将 **ViT 视觉编码从主 Trainer HBM 剥离**，避免多轮视觉重算与 PP 首段气泡（**+5%–10%** 吞吐）。
- **投机采样不掉速**：启用 DSpark / MTP / EAGLE 加速 Rollout 时，务必配套 **Rollout Anchor Replay（RAR）**，防止高熵拒绝锚点漂移导致长跑后期 EAL 崩塌。

---

## 八、工程落地洞察与分级架构选型指南

结合本次全网调研与工业界严谨的训推一致验收标准（如 `A/A → BI → PD → 训推双前向 → Refit` 五维正交诊断、禁用 `--use-rollout-logprobs` 假一致、L1–L3 递进门禁与配对质量/吞吐验收），面向不同规模团队给出可执行选型路线：

> [!TIP]
> **三级架构选型决策矩阵**
>
> | 团队阶段与集群规模 | 推荐主架构栈 | 训推一致落地组合 | 必配性能调优组合 | 核心目标 |
> | :--- | :--- | :--- | :--- | :--- |
> | **Tier 1：中小团队 / 快速迭代**<br/>（8–128 卡，Dense 或 30B–100B MoE） | `verl` / `slime` / `OpenRLHF` | **Token-in-Token-out (TITO)** + **Token-TIS / Geo-RS（或 GSPO）**；MoE 模型必开 **R3（Router Replay）** | **vLLM Level-2 Sleep / 3D-HybridEngine 共卡** + NCCL 权重广播 + Partial Rollout | 零底层核改造，以最小工程量消除 90%+ 崩溃风险 |
> | **Tier 2：中大型团队 / 严肃旗舰迭代**<br/>（百卡–千卡，百亿–万亿 MoE，GPU 或昇腾超节点） | `Miles (SGLang+Megatron)` / `verl` / `MindSpeed-RL + vllm-ascend` / `AReaL` | **DeepSeek 双重放（Keep Routing + Keep Sampling Mask）** + **IcePop $[0.5,5.0]$ / CISPO**；同时保留 **VeXact / SGLang TOP / 昇腾 BI 等级 3** 作为 0-KL 诊断黄金基线 | **Mooncake P2P RDMA 权重同步（秒级）** + **FP8 Block-wise Scaling** + **AReaL 全异步/弹性重叠** + CANN/CUDA Graph 算子优化 | 在不自研全套底座的前提下，实现万亿 MoE 高吞吐稳定长跑 |
> | **Tier 3：头部基模厂商 / 万卡异构集群**<br/>（万卡级、1M 上下文、多模态 Agent、FP4/国产受限算力） | 自研全栈对标 **MiniMax Forge V2.0** + **Inferact** 理念 | **QAT–RL–Serving 统一 FP4/FP8 布局** + **“保 Rollout、让 Training”逐模块比特对齐**（Router/Indexer/Quantizer/BI）+ **RAR 投机锚点重放** + **CISPO** | **Predictive Scheduler + EPD 原位热切** + **持久化巨核长尾引擎** + **Tree-MSA 重路径优先** + **ViT 解耦** + **MFlashKV SSD 异步预取** | 将一致性税压至 <5%，把万卡异构算力与长程 Agent Scaling 压榨到物理极限 |

### 结语：2026 年末的行业共识拐点

2025 年是业界“发现并诊断 TIM”的元年（Thinking Machines Lab、Feng Yao TIS、R3），而 **2026 年末以 MiniMax Forge V2.0、DeepSeek-V3.2、VeXact、Inferact 与 Miles/AReaL 为代表，行业已经正式跨越了“一致性与性能二选一”的初级阶段**：
- **底层走向“以推定训”的低损对齐与 QAT 全栈同精度**；
- **中层走向“路由 + 采样掩码 + 投机锚点”的精准状态重放**；
- **顶层走向“CISPO / IcePop / GSPO + 秒级 P2P Refit + 预测式 EPD 热切与长尾专治”的集群级极限调度**。

未来任何试图在万卡集群与国产算力上冲击前沿 Agent 智能的团队，其核心壁垒都不再只是算法公式本身，而是能否把这三层能力编织成一套**“零隐式漂移、低对齐税率、无长尾气泡”**的软硬一体系统工程。

---

## 九、附录：主流框架训推一致与性能调优实战开关速查表

> [!NOTE]
> 下表汇总各框架在官方文档与生产实践中高频使用的一线工程开关（均经公开文档与仓内规范核验），供研发调试与上线对照使用。

| 框架 / 引擎 | 一致性核心开关 / 机制 | 配套性能调优开关 / 策略 | 关键注意事项 |
| :--- | :--- | :--- | :--- |
| **MiniMax Forge V2.0** | 逐模块比特对齐（共享 Quantizer/字节布局、Router/Indexer 比特等价核、`split-k=1` GEMM、固定 TP 规约树）+ FP4/FP8 QAT + RAR + CISPO | Predictive Scheduler + EPD 5–10s 原位热切、Fast MegaEngine、Tree-MSA 重路径优先、ViT 解耦、MFlashKV 4KiB 异步预取 | 确立“保 Rollout、让 Training”原则（Rollout 97.25% / Train 87.50% / E2E 95.64%） |
| **SGLang + slime / Miles** | SGLang `--enable-deterministic-inference`（FA3 / FlashInfer / Triton）；Megatron 确定性模式 + `CUBLAS_WORKSPACE_CONFIG` + `NCCL_ALGO=Ring` | 开启 **CUDA Graphs**（将确定性推理开销从 61.5% 压至 34.35%）；高吞吐模式切至 FP8 + TIS/MIS + R3；Miles 启用 **Mooncake P2P RDMA** 权重同步 | TOP 模式支持 Chunked Prefill、Radix Cache 与 `temp > 0`；1T 模型务必用 P2P RDMA 替代常规广播 |
| **verl + VeXact** | `batch_invariant=true`；Rollout Correction 预设（如 `Token-TIS`、`decoupled_geo_rs_token_tis`）；诊断期切至 **VeXact**（统一 VeOmni FSDP + 关 KV-split） | **3D-HybridEngine** 显存内零冗余 Resharding；FP8 Block-wise Scaling + `kv_cache_dtype=fp8_e4m3`；VeXact 启用 Fused MoE / Linear CE / CUDA Graphs / 乐观 KV 分配 | `Seq-MIS` 在 $T \times \text{KL} \ge \text{CLAMP}$ 时易发生 ESS 崩塌，长序列优先选 `Token-TIS` 或 `Geo-RS` |
| **vLLM + Inferact / FlashRL** | `VLLM_BATCH_INVARIANT=1`（需算力架构 $\ge 8.0$ 如 A100/H100/H200）；Inferact 训练前向直接复用推理核并挂载自定义 VJP/Autograd | FlashRL 启用 W8A8 INT8 / FP8 线性层 + FP8 KV Cache + TIS（$C=2$）+ 每步动态缩放因子重校准 | `VLLM_BATCH_INVARIANT=1` 会限制 Split-KV，且部分混合线性注意力（如 Mamba/GDN）可能触发启动兼容检查 |
| **华为昇腾 `vllm-ascend` + `MindSpeed-RL`** | `rl_config.enable_batch_invariant: true`（或 `VLLM_BATCH_INVARIANT=1`，依赖 AscendC `batch_invariant_ops`）、`enable_training_consistency: true`；BI 诊断启用 `torch_npu.npu.set_deterministic_level(3)`；MoE 支持 Router Replay | `use_integrated_worker: true`（训推共卡卸载）；`PYTORCH_NPU_ALLOC_CONF` 显存调优；CANN 热点算子重构 | **原生性能基线严禁开启确定性等级 3**；数值验收严禁仅靠 `--use-rollout-logprobs` 或有符号均值 `logpdiff_mean = 0` 宣称位级一致；L3 全量验收须关闭 `routing replay` |
| **OpenRLHF** | **Token-in-Token-out（TITO）** 全程原样传递 Token ID 序列，杜绝多轮 Agent 字符串重分词错位 | `--train.colocate_all` + `--vllm.enable_sleep` + `--ds.enable_sleep`（Level-2 Sleep 释放 >90% 显存）；`--vllm.sync_backend nccl`；`--train.partial_rollout_enable` | 中小集群首选共卡方案；配合 Ray Placement Group 防止 vLLM 显存分析器冲突 |
| **DeepSeek-V3.2 / Xiaomi R3** | **Keep Routing**（R3 记录/重放 Top-$K$ 专家索引并保留门控权重梯度）+ **Keep Sampling Mask** + **Unbiased KL Estimate** + **Off-Policy Sequence Masking** | 推理侧近 0% 算子降速，可完整叠加 FP8 细粒度 GEMM、MLA 与 DualPipe | 对 MoE 性价比最高；Keep Sampling Mask 专门补齐 Top-p/Top-k 截断采样下的支撑集失配盲区 |
| **Ant Ring-1T (IcePop) + AReaL** | **IcePop** 双侧区间掩码裁剪 $[\alpha, \beta] = [0.5, 5.0]$；**AReaL** Staleness Bound $\eta$ + Decoupled PPO | **AReaL** 全异步训推物理分离 + Interruptible Generation + Dynamic Batching（实测 **2.77×** 端到端提速） | IcePop 区间切忌缩得过窄（如 $[0.5, 2.0]$ 会误杀合法探索 Token 反致梯度飙升） |

---

## 参考信源汇总

1. MiniMax Research: *Forge V2.0：支撑 MiniMax M4 的万卡 Agent RL 系统与算法* ([minimax.cn/blog/forge-v2](https://www.minimax.cn/blog/forge-v2)) & Hugging Face Release (*Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4*, Dec 2026)
2. MiniMax M4 Technical Report: *Scaling Model Intelligence Under Compute Constraints* (MSA2, MFlashKV, FP4/FP8 QAT, Ascend 950DT & Zhenwu M890 Co-design, Dec 2026)
3. Thinking Machines Lab (Horace He et al.): *Defeating Nondeterminism in LLM Inference* (Batch-Invariant RMSNorm / MatMul / Fixed-Split Attention)
4. LMSYS / SGLang & THUDM / RadixArk: *SGLang Deterministic Inference (CUDA Graphs 34.35% overhead)*, *slime* & *Miles* Truly On-Policy RL
5. ByteDance Seed / verl: *Diagnosing Training-Inference Mismatch in LLM Reinforcement Learning via a Zero-Mismatch Reference* (VeXact, arXiv:2605.14220) & *verl 3D-HybridEngine / Rollout Correction Docs*
6. Inferact & vLLM Team: *zero-mismatch-rl* & *vLLM `VLLM_BATCH_INVARIANT=1` Documentation*
7. Liyuan Liu et al.: *FlashRL* (W8A8 INT8/FP8 Rollouts with Truncated Importance Sampling)
8. DeepSeek-AI: *DeepSeek-V3.2 Technical Report* (Section 3.1: Unbiased KL Estimate, Off-Policy Sequence Masking, Keep Routing, Keep Sampling Mask)
9. Peking University & Xiaomi LLM-Core (MiMo): *Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers* (Rollout Routing Replay, R3)
10. InclusionAI (Ant Group): *Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale Thinking Model* (Ring-1T & IcePop) & *AReaL: A Large-Scale Asynchronous Reinforcement Learning System* (2.77× speedup)
11. Alibaba Qwen & ROLL Teams: *Group Sequence Policy Optimization (GSPO)* & *ROLL / ROLL Flash* (AutoDeviceMapping, RollPacker, Elastic GPU Overlapping)
12. OpenRLHF & Moonshot AI: *OpenRLHF Token-in-Token-out / vLLM Level-2 Sleep / NCCL Sync* & *Moonshot `checkpoint-engine`* (Broadcast 20s & Mooncake P2P RDMA 1.2–1.3s for Kimi-K2 1T)
13. 华为昇腾生态：`MindSpeed-RL` / `vllm-ascend` 训推一致与 `MindSpeed-Agent` `train-inference-consistency` 工程规范
