# MiniMax-M4 推理侧新增核心技术深度解析与开源框架（vLLM / SGLang / vLLM-Ascend）代码级对标报告

> [!NOTE]
> **调研基准与代码仓快照说明**
> - **外部资料来源**：基于 MiniMax 于 2026 年 12 月发布的 78 页官方技术报告《*MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*》及全网公开技术解读（涵盖架构规格、Section 3 软硬协同与推理系统优化、国产超节点实测数据等）。
> - **本地代码仓核验**：直接深度检视了本地三个推理框架仓库：
>   - `SGLang`：`e:/ascendproject/canndev4/learning/sglang`
>   - `vLLM`：`e:/ascendproject/canndev4/learning/vllm`
>   - `vLLM-Ascend`：`e:/ascendproject/canndev4/learning/vllm-ascend`
> - **检索结论**：经全仓正则扫描，目前三个本地仓库均已完备支持上一代 **MiniMax-M3 / M3.1（MSA v1）** 及 **DSpark 投机解码**，但**尚未合入 MiniMax-M4 / MSA2 / MFlashKV 专属代码**（M4 开源权重尚处于分阶段安全评估后的待发布状态）。然而，三大框架在其他前沿模型（如 DeepSeek-V4 / GLM-5-Next / MiniMax-M3）上已经沉淀了大量可复用组件，同时也存在若干根本性的架构缺口。

---

## 一、执行摘要与架构演进全景（M3 → M4）

MiniMax-M4 的核心工程命题十分明确：**在高端算力与 HBM 容量/带宽双重受限的条件下（以华为昇腾 950DT、阿里平头哥真武 M890 超节点为代表），通过算法—存储—算子—集群拓扑的全栈协同设计（Co-Design），将近 3 万亿参数的原生多模态模型推向工业级高吞吐部署。**

根据技术报告披露，昇腾 950DT 的峰值 FP4 算力约为 NVIDIA GB300 的 **13%**、HBM 容量约为 **50%**，但 MiniMax-M4 借助 **MSA2 + MFlashKV + 1D 块缩放 FP4 QAT + DSpark 投机解码 + 超节点算子融合与索引器剥离**，在 100 tok/s/user 的严格时延 SLA 下跑出了 **1,589 tok/s/chip** 的单芯片解码吞吐，并将线上 API 定价压至 Flash 级别（\$0.80 / M 输入，\$3.10 / M 输出）。

### 1.1 模型核心规格演进对比（MiniMax-M3/M3.1 vs MiniMax-M4）

| 维度 | MiniMax-M3 / M3.1（本地仓库已实现） | MiniMax-M4（2026.12 技术报告） | 推理侧影响 |
| :--- | :--- | :--- | :--- |
| **总参数 / 激活参数** | 428B / 23B（MoE） | **2.74T / 66B**（MoE） | 权重显存膨胀 6.4×，倒逼全链路 FP4 与大 EP/超节点部署 |
| **层数与稠密/稀疏分布** | 混合稀疏层 + 稠密层 | **68 层**（前 **4 层 Dense** + 后 **64 层 MoE**），**全 68 层 MSA2** | 全层统一稀疏注意力范式，简化混合 KV 池管理 |
| **Hidden / Expert FFN** | — | `hidden_size=7,168`，**384 路由专家（Top-4）+ 1 共享专家**，专家 `intermediate_size=5,120` | 极高稀疏度（Top-4/384），All-to-All 通信与路由负载均衡要求极高 |
| **上下文窗口** | 1M Tokens | **1M Tokens**（原生多模态：文本/图/视频/音频） | 并发场景下 HBM 绝对无法容纳全部 KV Cache |
| **注意力头布局** | GQA：`H_q=64, H_kv=4, d_h=128`（K/V 分离） | **Shared-KV MQA**：`H_q=128, H_kv=1, d_h=256`（前 64 维 RoPE，后 192 维 NoPE 且 **V 直接切片复用后 192 维**） | 单 Token KV 显存占用直降 **4×**（FP8 下仅 **256 B/token**），消除 V 的独立存储与逆旋转误差 |
| **稀疏块粒度 & Top-K** | `block_size=128`，Top-16 块（2,048 tokens） | **`block_size=16`**，**Top-128 块**（2,048 tokens）+ Sink + Local Window | 稀疏选择粒度精细 **8×**；且 $16 \times 256 \times 1\text{ B} = \mathbf{4\text{ KiB}}$ 精确对齐 SSD 物理页 |
| **索引器（Indexer）架构** | 单层同步索引，4 头 `d_I=128` | **压缩多头索引**（`H_I^q=16, H_I^k=1, d_I=128`，**4× 键池化压缩**）+ **2 层前瞻（Layer $n-2 \to n$）** | HBM 索引缓存再压 **4×**；跨 2 层创造超宽 SSD 预取掩盖窗口 |
| **KV 存储卸载机制** | HBM 驻留或 Host DRAM 稀疏卸载 | **MFlashKV**：HBM 仅存热块/Sink/压缩索引，冷 KV 卸载至 **4 KiB 对齐 NVMe SSD** 并异步预取 | 彻底突破 HBM 容量墙，I/O 延迟隐藏在 2 个 MoE + 1 个 Attn 计算中 |
| **量化范式** | MXFP8 投影 + NVFP4 专家 + NVFP4 Indexer K | **1D Block-Scaled FP4 QAT**（路由专家，贯穿中训→RL→推理）+ FP8 KV & 线性层 | 消除 PTQ 精度退化与训练/推理分布漂移，无运行时反量化开销 |
| **投机解码** | MTP / DSpark | **5 层稠密 DSpark 草稿模型**（Stopped Gradients + 顺序 Markov 头 + 置信度调度 + RL 协同） | 替代单层 MTP 头，在 2.74T 大模型与长程 Agent 轨迹下维持高接受长度 |
| **超节点极致算子优化** | 常规 Online Softmax + 基础融合 | **投机式在线 Softmax**（+10%）+ **专用索引器设备剥离**（-10% 延迟）+ **超级算子融合**（-8% 延迟） | 在国产受限算力芯片上压榨出接近/对标海外旗舰的端到端性价比 |

---

### 1.2 MiniMax-M4 八大推理技术点 vs 开源框架现状总览表

| 编号 | MiniMax-M4 推理侧新增核心技术 | vLLM 现状 | SGLang 现状 | vLLM-Ascend 现状 | 差距等级 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **T1** | **MSA2**：Shared-KV MQA (`128:1, d=256[64+192]`) + 16-token 块 + 4× 压缩索引 + **2 层前瞻** | 🟡 仅有 MSA v1（128 块/K,V 分离）+ GLM-5 KPool | 🟡 仅有 MSA v1（128 块/NVFP4 KV）+ DSA KPool | 🟡 仅有 MSA v1（含 A5 Triton）+ Ascend KPool | **高（核心重构）** |
| **T2** | **MFlashKV**：4 KiB 对齐 NVMe SSD 卸载 + 跨 2 层前瞻异步直通预取 | ❌ Tiering 仅支持 CPU 网关与请求级晋升 | ❌ HiSparse 止步 Host DRAM；L3 仅请求级预取 | 🟡 SFA Sparse KV Offload（仅 MLA + Host DRAM 同层拉取） | **极高（系统级缺口）** |
| **T3** | **投机式在线 Softmax（Speculative Online Softmax）** | ❌ 标准 Online Softmax | ❌ 标准 Online Softmax | ❌ 标准 Online Softmax | **中（内核级创新）** |
| **T4** | **专用索引器设备剥离（Indexer Disaggregation）** | ❌ 仅有同卡 CP / PD 分离 | ❌ 仅有层切分 / Indexer CP | ❌ 仅有同卡 DSA CP | **高（分布式拓扑新范式）** |
| **T5** | **1D Block-Scaled FP4 QAT 与混合精度 MoE 执行** | ✅ MXFP4 / NVFP4 W4A4/W4A8 完备 | ✅ `minimax_m3_nvfp4` + Ascend 950 MXFP4 MoE | ✅ `w4a4_mxfp4` / `w4a8_mxfp4` + MegaMoE | **低（权重格式对齐即可）** |
| **T6** | **5 层稠密 DSpark 投机解码（Markov 头 + 置信度调度）** | ✅ 已内置 `DSparkSpeculator`（含 Markov + Confidence） | ✅ 已内置 `dspark_minimax.py` + `dspark_components` | ✅ 已内置 `AscendDSparkSpeculator`（含 DCP/LmheadTP） | **低（需打通 MSA2/MFlashKV 校验）** |
| **T7** | **超节点超级算子融合（QK-Norm-RoPE-FP8-KV / O-GEMM+RS）** | 🟡 部分 CUDA 融合 | 🟡 部分 Triton/JIT + NPU FuseEP/MegaMoE | 🟡 已有 `minimax_qknorm_rope_cache` 与 `mm_reduce_scatter` Pass（需扩至 Shared-KV 与量化 GEMM） | **中（针对性适配）** |
| **T8** | **原生多模态（631M ViT + 部分 3D RoPE + 时空压缩 + 音频）** | ✅ `vision_tower.py` 已含 Conv3d + 部分 3D RoPE | ✅ `minimax_m3_vl.py` + `vit_npu_graph_runner` | ✅ `minimax_m3_vl.py` | **低（扩展参数与音频分支）** |

---

## 二、逐项技术点深度拆解与开源代码级对标

---

### 技术点 1：MSA2（MiniMax Sparse Attention 2）全层稀疏注意力架构重构

#### 1.1 M4 核心技术细节

MSA2 全面部署于 M4 的全部 **68 个注意力层**，是解决百万上下文显存与算力瓶颈的算法基石，包含四项环环相扣的设计：

1. **Shared-KV MQA 与 Rotary-Free Value 解耦**：
   - 全部 $H_q = 128$ 个 Query 头共享单一组 KV 头（$H_{kv} = 1$），单头总维度 $d_h = 256$。
   - **关键创新**：不单独维护 Key 和 Value 两个缓存张量，而是每 Token 仅存储一个 256 维的共享向量 $c_t \in \mathbb{R}^{256}$：
     $$K_t = \text{Concat}\big(\text{RoPE}(c_t[:64], t),\; c_t[64:256]\big) \in \mathbb{R}^{256}, \qquad V_t = c_t[64:256] \in \mathbb{R}^{192}$$
   - **为何摒弃 VO-RoPE 逆旋转？** 若对共享向量整体施加 RoPE 再在计算 Value 时做逆旋转，BF16/FP8 低精度下的激活离群通道（Outlier Channels）在两次旋转间会产生不可逆的舍入误差。仅对前 64 维做 RoPE、Value 直接零拷贝截取后 192 维（Rotary-Free Value），既保全了 256 维 Key 的位置与语义表达力，又保证了低精度数值稳定。
   - **显存压缩量化核算**：相比 MSA1（4 个 KV 头 × 128 维 × K/V 双份 = 1,024 元素/token），MSA2 仅需 256 元素/token，单 Token KV 显存占用直降 **4×**；在 FP8 存储下，单 Token 单层仅占 **256 Bytes**（68 层合计 17.4 KB/token，1M 上下文全量仅约 17.4 GB/请求）。

2. **存储对齐的细粒度块稀疏（$B_k = 16$，Top-128 块）**：
   - 将长上下文切分为 **16-Token 块**（相比 MSA1 的 128-Token 块，块粒度细化 **8×**），每个查询动态选取 **Top-128** 个高相关块（等效活跃稀疏预算 $128 \times 16 = 2,048$ tokens），并强制保留 Attention Sinks（起始锚点块）与局部滑动窗口（Local Window）。
   - **硬件存储精确对齐**：
     $$16\text{ tokens/block} \times 256\text{ dim} \times 1\text{ Byte (FP8)} = \mathbf{4,096\text{ Bytes} = 4\text{ KiB}}$$
     正好严丝合缝地对齐标准 NVMe SSD 的 **4 KiB 物理页大小**，使得每一次随机块读取都能做到 **零读放大（Zero Read Amplification）**。

3. **压缩多头索引分支（Compressed Multi-Head Indexer）**：
   - 独立索引分支配置 $H_I^q = 16$ 查询头、$H_I^k = 1$ 键头、索引头维 $d_I = 128$。
   - **4× 索引键池化压缩**：每连续 4 个 Token 的索引 Key 经池化合并为 1 个代表 Key，将必须常驻 HBM 的索引缓存容量进一步缩减 **4×**，确保即使在 1M 上下文高并发场景下，所有请求的索引也能轻松驻留于受限 HBM 中。

4. **2 层前瞻索引预测（2-Layer Lookahead Index Branch）**：
   - 传统稀疏注意力（如 DeepSeek DSA、MiniMax MSA1）在第 $n$ 层先算索引器、再立即算第 $n$ 层主注意力，中间没有任何时间窗口可供外存 I/O 隐藏。
   - MSA2 的第 $n$ 层索引器**直接读取第 $n-2$ 层 Post-Attention 残差流**，提前 2 层预测第 $n$ 层所需的 Top-128 块索引！
   - 由此形成横跨 **2 个 MoE 块（第 $n-2$ 层与第 $n-1$ 层）+ 1 个 Attention 块（第 $n-1$ 层）** 的超长异步执行窗口，为 MFlashKV 的 SSD 预取提供数百微秒的完美延迟掩盖。
   - **性能收益**：在 FP8 内核基准测试中，MSA2 相比初代实现了 **4.48× Prefill 吞吐** 与 **8× Decode 吞吐** 提升。

#### 1.2 开源框架代码级对标与缺口分析

* **SGLang 已有实现**：
  * MSA v1 后端 [msa_v1_backend.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py#L30-L71)：`MiniMaxMSAV1AttnBackend` 严格校验并硬编码了 M3/M3.1 规格：`sparse_block_size=128`、`sparse_topk_blocks=16`、`sparse_num_index_heads=4`、`num_attention_heads=64`、`num_key_value_heads=4`、`head_dim=128`，且采用 K/V 分离的 `MiniMaxM3Nvfp4KVPool`（Q8KV4）。
  * **可复用资产**：SGLang 在 DSA / GLM-5-Next 上已实现压缩索引缓存池 [dsa_indexer_kpool.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L1-L90) 与 `HiSparseDSATokenToKVPool` 中的 `index_kpool_compress` 参数，以及 MLA 的单一共享缓存形态（`kv_lora_rank + qk_rope_head_dim`）。
* **vLLM 已有实现**：
  * MSA v1 后端 [sparse_attention.py](file:///e:/ascendproject/canndev4/learning/vllm/vllm/models/minimax_m3/common/sparse_attention.py#L135-L172) 与 Blackwell CUTLASS 稀疏解码 [msa_cutlass_sparse_decode.py](file:///e:/ascendproject/canndev4/learning/vllm/vllm/models/minimax_m3/nvidia/msa_cutlass_sparse_decode.py#L17-L48)：同样硬编码 `_MAX_NUM_Q_HEADS=64, _MAX_NUM_KV_HEADS=4, _HEAD_DIM=128, _PAGE_SIZE=128, _TOPK=16`，且假定 K/V 各自独立存储（`kv_cache[:, 0::2]` 与 `kv_cache[:, 1::2]`）。
  * **可复用资产**：GLM-5-Next 的压缩索引器 [sparse_indexer.py](file:///e:/ascendproject/canndev4/learning/vllm/vllm/models/glm5next/sparse_indexer.py#L1-L22)（`SparseAttnIndexerKpool`）与 DeepSeek-V4 的 `sparse_mla.py`（单 KV 头 512+64 切片）。
* **vLLM-Ascend 已有实现**：
  * 昇腾 MSA v1 后端 [msa_m3.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/models/minimax_m3/msa_m3.py#L56-L155) 与 A5（昇腾 950 系列）专属 Triton 内核 [msa_m3_triton_a5.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/models/minimax_m3/ops/msa_m3_triton_a5.py#L38-L138)：硬编码 `SPARSE_BLOCK_SIZE = 128` 与 `head_sizes = [128]`；在 A2/A3 上调用 CANN `MsaIndexScore`，在 A5 上走低时延 Triton 路径。
  * **可复用资产**：昇腾已有完善的压缩索引 KPool 后端 [indexer_kpool.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/attention/indexer_kpool.py#L34-L120)（`AscendIndexerKPoolMetadataBuilder`，支持 `compress_ratio > 1` 和 `UNIFORM_BATCH` 图模式）以及 `ops/triton/fold_indexer_cache.py`。

> [!IMPORTANT]
> **MSA2 在三大框架中的核心代码缺口**
> 1. **非对称 Shared-KV（$d_K=256, d_V=192$）稀疏内核缺失**：现有 MSA v1 内核均为 K/V 分离且 $d_K=d_V=128$；现有 MLA 内核虽为共享 KV 且 $d_K \neq d_V$（576 vs 512），但其头维、Block Size（通常 64/128）及非低秩投影流程与 MSA2（$d_K=256, d_V=192, B_k=16, H_q=128$）均不兼容，需要独立编写 FP8 Shared-KV 16-token 块稀疏 Attention Kernel（CUTLASS / Triton / AscendC）。
> 2. **跨 2 层前瞻调度机制（2-Layer Lookahead Execution Graph）完全空白**：三大框架当前的 `DecoderLayer.forward` 均严格串行绑定“本层索引器 → 本层注意力”；实现 Layer $n-2$ 残差触发 Layer $n$ 索引器，需要改造模型执行循环、Layer 间跨步缓冲区管理，并确保在 CUDA Graph / ACL Graph 静态图捕获下索引缓冲区地址稳定。

---

### 技术点 2：MFlashKV 异构分层存储与 SSD 异步预取引擎

#### 2.1 M4 核心技术细节

MFlashKV 是与 MSA2 深度绑定的**存算协同（Memory-Storage Co-Design）KV 管理引擎**，其设计精髓在于把 HBM 降格为“热工作台（Hot Desk）”，把海量 1M 上下文冷历史直接下沉至廉价、大容量的本地或网络 NVMe SSD：

```mermaid
flowchart LR
    subgraph HBM["加速器 HBM (受限高速区)"]
        R_n2["Layer n-2 Post-Attn 残差流"]
        IDX_K["4x 压缩索引 K 缓存 (常驻 HBM)"]
        IDX_N["Layer n 前瞻索引器"]
        HOT["HBM 热块 / Sink 块 / 局部窗口"]
        SLOT["HBM 预留预取槽 (Prefetch Buffer)"]
        ATTN_N["Layer n MSA2 稀疏注意力"]
    end

    subgraph OVERLAP["异步隐藏时间窗 (Compute-IO Overlap)"]
        C1["Layer n-2 MoE (384 专家)"]
        C2["Layer n-1 MSA2 Attn"]
        C3["Layer n-1 MoE (384 专家)"]
    end

    subgraph STORAGE["冷存储池 (DRAM / 本地或网络 NVMe SSD)"]
        SSD["4 KiB 页对齐冷 KV 块池 (16 tokens x 256d x FP8)"]
    end

    R_n2 --> IDX_N
    IDX_K --> IDX_N
    IDX_N -- "预测 Top-128 Block IDs" --> HOT
    IDX_N -- "缺失冷块 IDs (Miss)" --> SSD
    R_n2 --> C1 --> C2 --> C3 --> ATTN_N
    SSD -. "异步直通预取 (io_uring/SPDK/GDS/RDMA)\n延迟完全隐藏于右侧 3 个计算块中" .-> SLOT
    HOT --> ATTN_N
    SLOT --> ATTN_N
```

核心工程要点：
1. **三层冷热分离**：HBM 仅常驻 4× 压缩索引、Sink 块、局部窗口与高频热块；DRAM 可作 L2 缓冲；主体历史 KV 以 **4 KiB 连续物理页** 形式落盘至本地/远端 NVMe SSD。
2. **跨 2 层计算-I/O 完全重叠**：NVMe SSD 的单次 4 KiB 随机读延迟通常在 **50–150 µs** 级别，远超单层 Attention 耗时（几十 µs）。如果同层拉取必然导致严重 Stall；而借助 MSA2 的 2 层前瞻窗口（跨越 2 个大 MoE 层 + 1 个 Attention 层，在 2.74T 模型上耗时可达数百微秒至毫秒级），SSD 异步读取得以**零阻塞隐藏**。
3. **无 CPU 瓶颈的数据面**：高频并发下的 4 KiB 随机 I/O 必须规避传统 POSIX 文件系统栈与 CPU 拷贝，依赖异步零拷贝数据通路（如用户态 NVMe/SPDK、`io_uring`、GPUDirect Storage / NPU Direct Storage 或 RDMA NVMe-oF）。

#### 2.2 开源框架代码级对标与缺口分析

这是目前 **MiniMax-M4 与开源框架差距最大、含金量最高的系统工程领域**：

* **SGLang 已有实现**：
  * **HiSparse 稀疏显存池** [hisparse_memory_pool.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/mem_cache/hisparse_memory_pool.py#L31-L127)：`HiSparseDSATokenToKVPool` 在 Device 端常驻 `index_buf_size = size * host_to_device_ratio` 的索引缓存与缩减版 KV 缓冲，全量 KV 存放在 **Host DRAM**，并通过 `load_cache_to_device_buffer_mla` 按 Top-K 索引动态拉取。
  * **昇腾稀疏驱动 KV 卸载** [manager.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/manager.py#L66-L130)：`SparseKVCacheManager` 专为昇腾 MLA 设计，使用 4 条独立 NPU Stream（`d2d_hit_stream`、`h2d_miss_stream`、`refill_stream`、`slot_map_stream`）配合 `sgl_kernel_npu.operators.mem_cache`（`slot_map_lookup`、`unidex_copy_inplace`）从 **Host 共享内存（CPU DRAM）** 拉取 Miss KV。
  * **HiCache L3 外存（SSD/分布式存储）** [storage_prefetch.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/mem_cache/storage_prefetch.py#L22-L115) 及 `mem_cache/storage/{hf3fs, mooncake_store, lmcache, nixl}`：支持卸载到 NVMe / HF3FS / Mooncake，但触发粒度为 **请求准入期 Prefix 整段加载（`StagedPrefetchPlan`）**，不支持 Decode 步内按层、按稀疏 Top-K 块从 SSD 直接流式读取。
* **vLLM 已有实现**：
  * **多级分层卸载引擎** [manager.py](file:///e:/ascendproject/canndev4/learning/vllm/vllm/v1/kv_offload/tiering/manager.py#L1-L20)：`TieringOffloadingManager` 明确采用 **“GPU ↔ CPU Primary Tier ↔ Secondary Tiers (Obj/Disk/P2P-NIXL)”** 架构，源码注释直接写明：*“Primary tier is the gateway — Secondary tiers cannot access GPU memory directly; all data flows through the CPU primary tier”*。同样是 **请求/Prefix 块晋升级别**，且缺乏稀疏 Top-K 感知与 SSD 直通 GPU 通道。
* **vLLM-Ascend 已有实现**：
  * **SFA 稀疏 KV 卸载** [sparse_kv_offload_manager.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py#L37-L140) 与 [sfa_kv_offload.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/attention/sfa_kv_offload.py#L1-L120)：
    * 工程完成度极高！Decode 阶段 **NPU 端完全不保留全量主 KV 缓存**（仅常驻 Indexer K Cache），全量 KV 置于 Host CPU DRAM（底层调用 `memfabric_hybrid.offload` 与 AICPU 算子），通过 **Fused LIM（LRU 热缓存表）+ Copy-SFA** 或 `npu_fused_sparse_attention_overlap` 将 Miss KV 从 CPU 拉回 NPU 热区。
    * **三大明确缺口**：
      1. 强耦合 **SFA/MLA 布局**（硬编码 `LIM_CACHE_BLOCK_SIZE=128`, `LIM_TOPK=2048`, `kv_lora_rank + qk_rope_head_dim`），未适配 MSA2 的 16-token 4 KiB 块。
      2. 卸载目标止步于 **Host CPU DRAM**，未下沉至 **NVMe SSD 4 KiB 物理页存储池**。
      3. 属于 **同层响应式拉取**（本层 Indexer 完成后立即拉取本层 Miss KV），没有 **跨 2 层 Lookahead 异步预取流水线**，一旦介质换成 SSD 就会因延迟无法掩盖而性能雪崩。

> [!WARNING]
> **系统演进启示**：三大开源框架目前呈现“两张皮”状态——**稀疏卸载只做到 DRAM，SSD 卸载只做到 Prefix 级**。要复刻 MFlashKV，必须将 `HiSparse / SFA Sparse KV Offload` 的 **Decode 稀疏块级命中管理（LIM/LRU）** 与 **4 KiB 页对齐异步 NVMe 引擎（SPDK/`io_uring`/MemFabric-SSD）** 融合，并由 **2-Layer Lookahead 事件驱动** 打通跨层异步流水线。

---

### 技术点 3：投机式在线 Softmax（Speculative Online Softmax）

#### 3.1 M4 核心技术细节

在标准 FlashAttention / Sparse Attention 的 Online Softmax 迭代中，每遍历一个 KV 块 $B_j$，都需要执行：
$$m_{\text{new}} = \max(m_{\text{old}}, m_j), \qquad \alpha = \exp(m_{\text{old}} - m_{\text{new}}), \qquad O \leftarrow \alpha \cdot O + \exp(S_j - m_{\text{new}}) V_j$$
在稀疏块数高达 **Top-128**（且每块仅 16 tokens）的 MSA2 中，频繁的块间 `max` 归约、标量指数计算 $\alpha$ 以及整个 $O$ 累加矩阵的向量重缩放（Rescaling）会在 GPU SIMT 或昇腾 **AI Vector（AIV）单元** 上形成显著瓶颈。

MiniMax-M4 利用了一个极其巧妙的**算法-算子协同特性**：
* MSA2 索引器输出的 Top-128 块 ID 列表**天然按相关性得分降序排列**！
* 这意味着最先被内核遍历的头部块（最高分块）**极大概率已经确立了整条序列的全局注意力最大值 $m_{\text{spec}}$**。
* **投机执行路径**：内核在首块（或前几块）确立 $m_{\text{spec}}$ 后，对后续块**乐观假设 $m_j \le m_{\text{spec}}$**，直接跳过 `alpha * O` 的输出重缩放分支，仅做纯累加 `O += exp(S_j - m_spec) @ V_j`；内核仅保留轻量级最大值监测标记，**仅当罕见出现 $m_j > m_{\text{spec}}$（数值溢出/越界）时才回退（Fallback）执行完整重缩放修正**。
* **实测收益**：仅此一项算子创新，便使 MSA2 解码/投机验证核心算子再提速 **~10%**。

#### 3.2 开源框架代码级对标与缺口分析

* **全仓核实结果**：在 `vLLM`（`flashmla_sparse.py`、`minimax_m3/.../sparse_attn.py`）、`SGLang`（`msa_v1_backend.py`、`dsa_backend.py`）和 `vLLM-Ascend`（[msa_m3_triton_a5.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/models/minimax_m3/ops/msa_m3_triton_a5.py)）中，**均无投机式在线 Softmax 实现**，全部采用保守的逐块无条件重缩放循环。
* **落地难度评估**：**中等偏低，性价比极高**。只需保证 Indexer Top-K 算子保持降序输出（多数 Bitonic / Radix Top-K 算子本就有序或低成本有序），即可在 Triton / AscendC / CUTLASS 内核的 KV 块主循环中引入 `if tl.max(m_j) <= m_spec:` 快路径，特别利好 AIV 算力配比偏紧的国产 NPU（如昇腾 950DT）。

---

### 技术点 4：专用索引器设备剥离（Dedicated Indexer Disaggregation）

#### 4.1 M4 核心技术细节

在技术报告 Section 3.3 中，MiniMax 针对国产超节点（昇腾 950DT、真武 M890，具备超高带宽卡间互联）提出了一项颇具前瞻性的集群部署范式——**索引器物理剥离（Dedicated Indexer Devices）**：

* **动机**：即使采用 2 层前瞻隐藏了 SSD I/O，但在每层都执行 `H_I^q=16, d_I=128` 索引打分与 1M 上下文全量 Top-128 排序仍会消耗主干计算卡的宝贵周期，尤其在追求 100 tok/s/user 极低 TPOT 时，索引器成为关键路径上的串行毛刺。
* **架构**：将 2 层前瞻索引器（含其 4× 压缩索引缓存与打分/Top-K 算子）从主干推理卡组中**完全解耦并部署到专用并行芯片组**。主干卡组在 Layer $n-2$ 结束后，通过超节点高速互联异步推送残差流切片给专用索引卡组；后者并行计算并提前回传 Layer $n$ 的 Top-128 Block IDs（或直接触发 MFlashKV 预取）。
* **收益**：端到端延迟再降 **~10%**，而整体集群吞吐损失 **< 2%**（极佳的延迟-吞吐帕累托最优交换）。

#### 4.2 开源框架代码级对标与缺口分析

* **现有框架最接近的机制**：
  * **SGLang**：支持 Prefill-Decode 分离（Mooncake / NIXL）、上下文并行下的层切分 KV 池 [dsa_cache_layer_split.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/hardware_backend/npu/dsa_cache_layer_split.py#L1-L99)（`LayerSplitNPUMLATokenToKVPool`）及 Indexer Context Parallel [indexer_cp.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/layers/attention/minimax_sparse_ops/indexer_cp.py)。
  * **vLLM / vLLM-Ascend**：支持 PD 分离、DSA Context Parallel（`dsa_cp.py` / `dsa_v41_cp.py`），以及各厂商探索中的 AFD（Attention-FFN 分离）。
* **核心缺口**：三大框架目前均**没有“主模型 Worker ↔ 专用 Indexer Worker”的异构角色抽象、跨设备 Group 通信原语（异步 Send Residual / Recv TopK）与统一调度编排**。若要在开源框架落地，建议复用现有 `vLLM` / `SGLang` 的异构进程组（如 `DistributedGroup` + 独立 HCCL/NCCL 子通信域）构建轻量级 `IndexerWorker` 角色。

---

### 技术点 5：1D Block-Scaled FP4 量化感知训练（QAT）与混合精度部署

#### 5.1 M4 核心技术细节

* **全链路原生 FP4 QAT**：针对 2.74T 模型中占比最高的 **384 个路由 MoE 专家**，M4 不再依赖易崩坏的训练后量化（PTQ），而是从 **1M 长文本中期训练** 开始引入 **1D Block-Scaled FP4 量化感知训练（QAT）**，并一以贯之延续至 **后训练强化学习（RL）Rollout 采样** 与 **线上生产部署**。
* **推理侧核心价值**：
  1. **零训推不一致（Zero Train-Inference Mismatch）**：RL 阶段使用的低精度算子与线上部署完全一致，规避了大规模 Agent 强化学习中常见的策略崩溃。
  2. **极致显存与带宽压缩**：2.74T 参数在 FP4 下权重体量仅约 **~1.37 TB**（外加少量 Block Scale 与 FP8/BF16 稠密/共享层），使整个旗舰模型能够塞进单套国产超节点（如 16~32 卡级互联域），大幅压缩跨机通信。
  3. **混合精度分工**：路由专家 W4A4 / W4A8 块缩放 FP4，注意力/线性投影 FP8/MXFP8，KV Cache 严格使用 FP8（保障 16×256×1B = 4 KiB 对齐）。

#### 5.2 开源框架代码级对标与现状

**这是三大开源框架准备度最高的技术领域，已具备近乎开箱即用的底层算子栈：**

* **SGLang**：
  * GPU 侧已专门为 MiniMax-M3.1 打造 [minimax_m3_nvfp4.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py#L28-L120)（`MiniMaxM3Nvfp4Config`：MXFP8 `[1, 32]` 投影 + NVFP4 `group_size=16` 路由专家 + FP8 KV + NVFP4 Indexer K），并支持 FlashInfer CUTLASS / TRT-LLM / Marlin MXFP4 MoE。
  * **昇腾 950 侧已落地原生 FP4 MoE！** 参见 [fp4_moe_methods.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/hardware_backend/npu/quantization/fp4_moe_methods.py#L1-L120)（`NPUW4A8MXFP4FusedMoEMethod`，专为 **Ascend 950** 适配 `MXFP4_BLOCK_SIZE=32` 与 E8M0 scale 的 Grouped MatMul）以及 `npu_mxfp4_w4a4.py`、`modelslim_w4a4_mxfp4_moe.py`。
* **vLLM**：
  * 全面覆盖 MXFP4（OCP 标准 `group_size=32`, E8M0）与 NVFP4（Blackwell `group_size=16`, E4M3）：`mxfp4.py`、`compressed_tensors_moe_w4a4_{mxfp4,nvfp4}.py`、`compressed_tensors_moe_w4a8_mxfp4.py`、`flashinfer_fp4_moe.py`、`modelopt_block_quant.py`。
* **vLLM-Ascend**：
  * 已完备实现昇腾 W4A4 与 W4A8 MXFP4 方案：[w4a4_mxfp4.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/quantization/methods/w4a4/w4a4_mxfp4.py#L71-L120)（`AscendW4A4MXFP4DynamicLinearMethod` 及 MoE，调用 `torch_npu.npu_dynamic_mx_quant(dst_type=torch_npu.float4_e2m1fn_x2)`，支持 CANN `MegaMoE` 与 FRACTAL_NZ 格式）及 `w4a8_mxfp4.py`、`w4a4_mxfp4_flatquant.py`。
* **剩余微调点**：待 M4 权重公开后，需核对 1D Block-Scaled FP4 的精确 `group_size`（16 vs 32）与 Scale 数据类型（E4M3 vs E8M0 / HiFP4），以及处理类似 [fp4_moe_methods.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/hardware_backend/npu/quantization/fp4_moe_methods.py#L51-L54) 中注明的 `npu_grouped_matmul_swiglu_quant_v2` 对自定义激活截断的融合限制。

---

### 技术点 6：5 层稠密 DSpark 草稿模型投机解码

#### 6.1 M4 核心技术细节

对于 2.74T 超大 MoE 模型，单 Token 解码高度受限于权重访存带宽（Memory-Bound），提升每个 Forward Step 的校验 Token 数是拉高 TPS 与压低单用户时延的关键。MiniMax-M4 并未沿用常见的单层 MTP（Multi-Token Prediction）头，而是部署了 **5 层稠密（Dense）DSpark 草稿模型**：

1. **半自回归并行起草（Semi-Autoregressive Drafting）**：
   - 使用 5 层稠密主干（停止梯度回传 Stopped Gradients，消费目标模型多中间层隐藏状态拼接特征）一次性并行生成 $N$ 个候选位置特征。
   - 引入轻量级 **顺序 Markov Head**，在并行主干之后从左至右逐位注入前缀依赖偏置，显著缓解了纯并行草稿模型（如 Medusa / DFlash）常见的“后缀 Token 接受率指数级衰减”问题。
2. **置信度自适应调度（Confidence-Scheduled Verification）**：
   - 内置 Confidence Head 预测每个草稿位置的存活概率，推理引擎可依据当前实时 Batch 并发度与算力负载，**动态截断送入 2.74T 目标模型验证的草稿长度**，防止高并发时过度投机浪费算力。
3. **与 RL（Forge V2.0）闭环协同**：
   - 解决了长程 RL 中目标策略漂移导致冻结草稿模型 EAL（期望接受长度）退化的痛点，通过在线联合微调与锚点回放保持高接受率，直接加速占预训练 20% 算力的庞大 RL Rollout 阶段。

#### 6.2 开源框架代码级对标与现状

**令人惊喜的是，本地三个开源代码仓均已提前完整合入了 DSpark 投机解码核心引擎！**

* **SGLang**：
  * 已有 MiniMax 专属草稿模型定义 [dspark_minimax.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/models/dspark_minimax.py#L32-L140)（`DSparkMiniMaxAttention`、`DSparkMiniMaxDecoder`、`MiniMaxDraftBackbone`，支持多目标层 Aux Hidden State 融合与 `kv_proj_only` 上下文 KV 预计算）。
  * 配套完整运行时组件：`speculative/dspark_components/{dspark_draft.py, dspark_deferred_draft_kv.py, dspark_draft_sampler.py}` 及昇腾 NPU 旋转优化 `hardware_backend/npu/dspark_quarot.py`。
* **vLLM**：
  * 已内置通用 [speculator.py](file:///e:/ascendproject/canndev4/learning/vllm/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py#L1-L140)（`DSparkSpeculator`），完整覆盖 Anchor-as-First 布局、顺序 Markov 采样、缩减草稿词表散射（`_d2t_scatter_index`）、**Confidence Head 自适应验证（`use_confidence_head`）** 以及 **FULL CUDA Graph 全图捕获**（同时包覆并行主干前向与顺序 Markov 采样）。
* **vLLM-Ascend**：
  * 已内置昇腾版 [speculator.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/worker/v2/spec_decode/dspark/speculator.py#L58-L100)（`AscendDSparkSpeculator`），打通了 `LmheadTPDraftSamplingMixin`、DCP（Decode Context Parallel）、PCP 与 ACL Graph。
* **面向 M4 的核心适配工作**：
  * **DSpark 目标校验（Target Verify）× MSA2 / MFlashKV 联动**：当目标模型一次性验证 $1 + N$ 个草稿 Token 时，这 $1 + N$ 个 Token 在 MSA2 2 层前瞻索引器中可能命中略有不同的 Top-128 SSD 块集合。需要像 vLLM-Ascend 中 `sfa_kv_offload.py`（行 122）对 LIM 所做的那样，将同一请求下 $1 + N$ 个 Query 选中的块做 **Union 合并去重后统一触发 SSD 预取**，并在拒绝部分草稿 Token 时正确回滚 MFlashKV 逻辑长度与尾块状态。

---

### 技术点 7：国产超节点（昇腾 950DT / 真武 M890）极致算子融合

#### 7.1 M4 核心技术细节

在昇腾 950DT 等芯片上，片外 HBM 带宽与算子 Launch 开销对小 Batch 低时延解码极为敏感。技术报告 Section 3.3 披露了两项核心算子融合，合计贡献 **~8% 端到端延迟降低**：
1. **Attention 前置超级融合**：将 QK 投影后的 **RMSNorm + 部分 RoPE（仅 64 维）+ FP8 量化 + Paged KV / 压缩索引写入** 合并为单一算子，彻底消除中间张量往返 HBM 的多次读写。
2. **Attention 后置通信计算融合**：将 **O-Projection GEMM 与跨卡 Reduce-Scatter** 深度融合（如在 Cube 计算 Tile 完成的瞬间即通过 HCCS/超节点互联发出规约通信），掩盖序列并行/张量并行同步延迟。

#### 7.2 开源框架代码级对标与改造点

* **vLLM-Ascend（已有高度契合的基础设施）**：
  * **前向超级融合 Triton 算子** [minimax_qknorm_rope_cache.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/ops/triton/msa/minimax_qknorm_rope_cache.py#L53-L120)：`_minimax_qknorm_rope_cache_kernel` **已经实现了** 打包 `[Q, K, V, idx_Q, idx_K]` 的 RMSNorm + RoPE + FP8 Clamp + 直接写入 Paged K/V/Index Cache 的单核融合！
    * **面向 M4 改造点**：去除独立 `V` 读写分支，改为 256 维 Shared-KV（仅对前 64 维执行 `_norm_rope`），并融合 4× 索引 Key 池化更新逻辑，块大小从 128 调整为 16。
  * **O-GEMM + Reduce-Scatter 图融合 Pass** [mm_reduce_scatter_fusion_pass.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/compilation/passes/mm_reduce_scatter_fusion_pass.py#L24-L110)：`vLLM-Ascend` 已内置 FX/Inductor PatternMatcher 与 NPU Graph 融合 Pass（同时还具备 `norm_quant_fusion_pass.py` 与 `qknorm_rope_fusion_pass.py`）。
    * **面向 M4 改造点**：当前 Pass 第 26–29 行限制为 `_GEMM_OP = unquantized_gemm`、`_SUPPORTED_DTYPES = (bf16, fp16)`、`_SUPPORTED_WORLD_SIZES = (2, 4, 8)`；针对 M4 在昇腾 950DT 超节点的部署，必须扩展支持 **FP8 / MXFP4 量化 GEMM + Reduce-Scatter 融合** 以及 **超节点更大通信域（World Size 16/32/64）**。
* **SGLang NPU**：已有 `hardware_backend/npu/moe/{fuseep.py, mega_moe.py}` 与 `kernels/ops/attention/minimax_m3_qk_norm_rope.py`、`minimax_store_kv_index.py`，具备清晰的算子融合扩展入口。

---

### 技术点 8：原生多模态（631M ViT + 3D RoPE + 时空压缩）推理

#### 8.1 M4 核心技术细节

* M4 并非后期拼接的多模态模型，而是从预训练即统一编码文本、图像、视频与音频。
* 视觉编码器为自研 **631M 参数 Vision Transformer（ViT）**，内置 **部分 3D RoPE** 与 **时空 Token 压缩（图像 4×、视频帧对 8×）**，大幅降低高分辨率图像与长视频进入 1M 上下文主干前的视觉 Token 数量。

#### 8.2 开源框架代码级对标

* **三大框架均已具备高度可复用的 MiniMax-M3-VL 实现**：
  * **vLLM**：[vision_tower.py](file:///e:/ascendproject/canndev4/learning/vllm/vllm/models/minimax_m3/common/vision_tower.py#L36-L100) 中的 `MiniMaxVLPatchEmbed`（基于 `Conv3dLayer` 的时空压缩 Patch Embedding）和 `MiniMaxVLAttention`（显式支持部分 3D RoPE + `triton_mrope` + `encoder_cudagraph.py`）。
  * **SGLang**：`models/minimax_m3_vl.py`、`minimax_vl_common.py`、`hardware_backend/npu/modules/minimax_m3_processor.py` 及 `vit_npu_graph_runner.py`。
  * **vLLM-Ascend**：`models/minimax_m3/minimax_m3_vl.py`。
* **适配工作量**：极低。仅需按 M4 631M ViT 权重超参更新配置，并补齐原生音频编码器（Audio Encoder）的前处理与输入嵌入接入。

---

## 三、面向 vLLM / SGLang / vLLM-Ascend 的工程落地路线图建议

若要在开源推理框架（特别是结合国产算力底座的 `vLLM-Ascend` 或 `SGLang-NPU`）中完整承接 MiniMax-M4 及其同代范式，建议按以下三个阶段推进：

```mermaid
flowchart TD
    P1["Phase 1 (P0): 功能跑通与基线对齐\n• 注册 M4 模型 (4 Dense + 64 MoE, 384x Top-4)\n• 实现 MSA2 Shared-KV (256d=64+192, B=16) 基础核\n• 对齐 1D Block-Scaled FP4 QAT 权重加载\n• 复用现有 DSpark 5 层草稿与 631M ViT"]
    P2["Phase 2 (P1): 突破 HBM 显存墙 (MFlashKV + 2-Layer Lookahead)\n• 接入 4x 压缩索引 KPool 后端\n• 重构 Layer Loop 支持 Layer n-2 -> n 跨层前瞻与静态图\n• 升级 HiSparse / SFA Offload 至 4 KiB 对齐 NVMe SSD 直通预取\n• 打通 DSpark 多草稿 Token 验证时的块索引合并预取"]
    P3["Phase 3 (P2): 压榨国产超节点极限性能\n• MSA2 内核引入 Speculative Online Softmax (+10%)\n• 升级 QK-Norm-RoPE-FP8-SharedKV 融合算子与量化 O-GEMM+RS Pass (+8%)\n• 构建专用 IndexerWorker 设备剥离拓扑 (-10% 延迟)"]

    P1 --> P2 --> P3
```

### 各阶段关键工程抓手

1. **Phase 1（P0 — 快速上线与精度对齐）**：
   - 在 `vLLM` / `SGLang` / `vLLM-Ascend` 中基于 `minimax_m3.py` 派生 `minimax_m4.py`，重点适配前 4 层 Dense + 64 层 384-expert MoE 结构。
   - 新建 `MiniMaxMSA2Backend`，支持 **单头 256 维 Shared-KV（FP8）+ V 切片 `[..., 64:]` + 16-token Paged KV**，先在 HBM / Host DRAM 模式下跑通精度与基本吞吐。
   - 直接复用现有的 `DSparkSpeculator` / `AscendDSparkSpeculator`、`w4a4_mxfp4` / `NPUW4A8MXFP4FusedMoEMethod` 和 `MiniMaxVLPatchEmbed`。
2. **Phase 2（P1 — 解锁百万上下文与高并发显存红利）**：
   - **压缩索引复用**：将 GLM-5-Next 的 `AscendIndexerKPoolMetadataBuilder` / `dsa_indexer_kpool.py` 泛化至 MSA2 的 4× 索引键池化。
   - **跨层前瞻重构**：在模型前向调度器中引入两级环形元数据缓冲区（Ring Buffer of size 2），使 `layer[n-2]` 在 Post-Attention 后异步提交 `layer[n]` 的 Indexer 与 SSD Prefetch 任务。
   - **升级稀疏卸载至 SSD 4 KiB 直通**：基于 `vLLM-Ascend` 的 `SparseKVOffloadManager`（或 `SGLang` 的 `HiSparse`），替换/扩展其底层 `memfabric_hybrid` CPU 缓冲为 **4 KiB 页对齐的异步 NVMe/RDMA 存储引擎**，实现真正的 MFlashKV。
3. **Phase 3（P2 — 极致低时延超节点调优）**：
   - 在 Ascend A5（950DT）Triton / AscendC 与 Blackwell CUTLASS MSA2 解码内核中，利用 Top-128 块得分降序特性落地 **Speculative Online Softmax**。
   - 扩展 `vLLM-Ascend` 的 `minimax_qknorm_rope_cache.py` 与 `mm_reduce_scatter_fusion_pass.py` 至 Shared-KV 与量化 GEMM。
   - 针对大规模超节点部署（32~64+ 卡），探索将 **Indexer 剥离为独立设备池**，通过超节点高速互联异步服务主干卡组，冲刺 100 tok/s/user 下的单卡千级吞吐目标。

---

## 四、核心参考来源与代码索引

* **技术报告与公开解读**：
  * MiniMax Official Technical Report: *MiniMax-M4: Scaling Model Intelligence Under Compute Constraints* (Dec 2026, `MiniMax-AI/MiniMax-M4`).
  * MiniMax Sparse Attention (MSA v1, M3): `arXiv:2606.13392`.
  * MiniMax-M2 Series & Forge RL: `arXiv:2605.26494`.
* **本地代码仓核心对标索引**：
  * **SGLang**：[msa_v1_backend.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py)、[minimax_m3.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/models/minimax_m3.py)、[dspark_minimax.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/models/dspark_minimax.py)、[hisparse_memory_pool.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/mem_cache/hisparse_memory_pool.py)、[storage_prefetch.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/mem_cache/storage_prefetch.py)、[manager.py (NPU Sparsity KV Offload)](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/hardware_backend/npu/sparsity_driven_kv_offload/manager.py)、[minimax_m3_nvfp4.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py)、[fp4_moe_methods.py (Ascend 950 MXFP4)](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/hardware_backend/npu/quantization/fp4_moe_methods.py)、[dsa_indexer_kpool.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py)、[dsa_cache_layer_split.py](file:///e:/ascendproject/canndev4/learning/sglang/python/sglang/srt/hardware_backend/npu/dsa_cache_layer_split.py)。
  * **vLLM**：[sparse_attention.py (M3)](file:///e:/ascendproject/canndev4/learning/vllm/vllm/models/minimax_m3/common/sparse_attention.py)、[msa_cutlass_sparse_decode.py](file:///e:/ascendproject/canndev4/learning/vllm/vllm/models/minimax_m3/nvidia/msa_cutlass_sparse_decode.py)、[vision_tower.py](file:///e:/ascendproject/canndev4/learning/vllm/vllm/models/minimax_m3/common/vision_tower.py)、[manager.py (Tiering Offload)](file:///e:/ascendproject/canndev4/learning/vllm/vllm/v1/kv_offload/tiering/manager.py)、[speculator.py (DSpark)](file:///e:/ascendproject/canndev4/learning/vllm/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py)、[sparse_indexer.py (GLM5 KPool)](file:///e:/ascendproject/canndev4/learning/vllm/vllm/models/glm5next/sparse_indexer.py)。
  * **vLLM-Ascend**：[minimax_m3.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/models/minimax_m3/minimax_m3.py)、[msa_m3.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/models/minimax_m3/msa_m3.py)、[msa_m3_triton_a5.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/models/minimax_m3/ops/msa_m3_triton_a5.py)、[sparse_kv_offload_manager.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py)、[sfa_kv_offload.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/attention/sfa_kv_offload.py)、[speculator.py (Ascend DSpark)](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/worker/v2/spec_decode/dspark/speculator.py)、[w4a4_mxfp4.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/quantization/methods/w4a4/w4a4_mxfp4.py)、[minimax_qknorm_rope_cache.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/ops/triton/msa/minimax_qknorm_rope_cache.py)、[mm_reduce_scatter_fusion_pass.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/compilation/passes/mm_reduce_scatter_fusion_pass.py)、[indexer_kpool.py](file:///e:/ascendproject/canndev4/learning/vllm-ascend/vllm_ascend/attention/indexer_kpool.py)。
