# MFlashKV 深度技术解析与工程架构指南

> [!NOTE]
> **开源项目与白皮书基准**
> - **开源仓库**：`https://github.com/MiniMax-AI/MFlashKV`（MIT 协议）
> - **配套技术报告**：`MFlashKV-MiniMax.pdf` & 《*MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*》
> - **核心定位**：面向百万上下文、高并发 Agent 推理场景的 **CPU-Free、零轮询、由 GPU/NPU 加速器原生直驱 NVMe SSD 的存算协同 KV 存储引擎**，原生支持 **NVIDIA Hopper+（CUDA / DOCA GPUNetIO / RoCEv2）** 与 **华为昇腾 950DT（AIV / UDMA / URMA）** 双硬件生态。
> - **配套交互式动画**：[mflashkv_deep_demo.html](./mflashkv_deep_demo.html)（含 ① 16.2µs 单边提交协议、② PD 分离共享 SSD 池、③ 768/1152 并发实测图表三视图动态演示）。

---

## 一、 核心问题：为什么长上下文推理必须走向“加速器直驱 NVMe”？

在长程软件工程（如 DeepSWE 平均 **114k 上下文**）、多轮电脑操作与 1M 窗口并发服务下，传统 KV Cache 存储体系面临不可调和的三重矛盾：

| 存储介质 / 传统方案 | 单位成本 | 核心架构瓶颈 | 高并发极限表现（2.74T M4） |
| :--- | :---: | :--- | :--- |
| **All-HBM（全高带宽显存）** | **~\$220 / GB** | 封装容量受限（国产芯片约为海外旗舰 50%），768+ 并发轻松耗尽数十 TB | 1,152 并发因频繁驱逐重算，吞吐从 38.8K **断崖崩塌至 2.1K tok/s** |
| **Node-Local DRAM（本地内存）** | ~\$5–10 / GB | 受限于 PCIe H2D 拷贝、**各节点重复缓存 Prefix 冗余**及调度倾斜 | 扩容上限仍受单机内存制约，高并发受限于节点间热点倾斜 |
| **传统 Linux VFS / CPU-SPDK SSD** | ~\$1.25 / GB | 每笔 4 KiB I/O 均需 Host CPU 参与、系统调用/中断、DRAM 二次中转拷贝 | 百万级随机 IOPS 下 Host CPU 先打满，延迟剧烈抖动 |
| **事后投机预取（如 Janus）** | ~\$1.25 / GB | 模型未针对跨层前瞻训练，猜错块触发同步补读（Fallback Stall） | Decode 阶段高达 **23.4%** 的时间卡死在等待 SSD 读盘 |
| **MFlashKV（共享 NVMe SSD 池）** | **~\$1.25 / GB（-99.4%）** | **Model-Storage Co-Design + 零 CPU 加速器直驱 + 全局池化** | 768 并发 **38.5K (14.2ms)** 持平全 HBM；1,152 并发 **47.6K (17.1ms)** 反超本地 DRAM！ |

---

## 二、 端到端系统架构：PD 分离 + 全局共享 NVMe 池 + MSA2 协同

MFlashKV 并非给现成模型外挂的纯软件插件，而是**模型架构（MSA2）、推理拓扑（PD 分离）与存储引擎（零 CPU NVMe 直驱）三位一体**的协同产物：

```mermaid
flowchart TB
    subgraph PREFILL["Prefill 集群 (算力密集)"]
        PF["计算长 Prompt (114k~1M)\n按 16-tok 满块异步 D2S 刷盘"]
    end

    subgraph POOL["全局共享 NVMe SSD 池 (~$1.25/GB · 4 KiB 严格页对齐)"]
        SSD["冷 KV 块海量化基座\n• 单块 = 16 tok × 256d × FP8 = 4,096 B (零读放大)\n• 全局唯一 Prefix，消除节点间冗余与调度倾斜"]
    end

    subgraph DECODE["Decode 集群 (访存/容量敏感 · GPU 或 昇腾 950DT)"]
        direction TB
        IDX["Layer n-2 前瞻索引器\n(吃 x'_{n-2} + HBM 4× 压缩索引)"]
        HOT["HBM 热工作台\n(Sink + 局部窗 + 高频热块 + 未满 16-tok 尾块)"]
        RING["HBM 2-Slot 环形预取槽\n(固定地址兼容 CUDA/ACL Graph)"]
        ATTN["Layer n MSA2 Attention\n(零等待消费热块 + 预取槽)"]
    end

    subgraph CTRL["mflashkv_target.ko (仅启动期参与)"]
        KO["/dev/mflashkv_target\n独占裸 NVMe 控制器 · 绕过 Linux VFS\n映射 SQ / CQ / Data Slots / Doorbell 至加速器空间"]
    end

    PF -- "异步写入定型 4 KiB 满块" --> SSD
    IDX -- "1. 过滤热块，下发缺失块 ID" --> HOT
    IDX -- "2. Submit Kernel (~16.2µs 直敲 Doorbell)" --> SSD
    SSD -. "3. 4 KiB 零拷贝 DMA/RDMA 直写\n(延迟藏于 2×MoE + 1×Attn 中)" .-> RING
    KO -. "启动期完成地址空间直通映射" .-> SSD
    HOT --> ATTN
    RING -- "4. Finish Kernel 校验 CQ 就绪 ✓" --> ATTN
```

### 为什么 MFlashKV 必须与模型协同（三大硬前提）？

1. **4 KiB 硬件物理页 1:1 严丝合缝对齐（零读放大）**：
   借助 MSA2 的 Shared-KV MQA（128 个 Q 头共享 1 条 256 维向量：前 64 维 RoPE + 后 192 维无旋转切片做 V），在 FP8 精度与 16-token 块粒度下：
   $$16\text{ tokens/block} \times 256\text{ dim} \times 1\text{ Byte (FP8)} = \mathbf{4,096\text{ Bytes} = 4\text{ KiB}}$$
   每拉取一个稀疏块恰好对应 NVMe SSD 的 **1 个 4 KiB 物理页**，读放大（Read Amplification）严格等于 **1.0**。
2. **训练期原生 2 层前瞻（2-Layer Lookahead）**：
   第 $n$ 层（$n \ge 2$）索引器在训练期就绑定于第 $n-2$ 层的 Post-Attention 残差流 $x'_{n-2}$，抢出 **「Layer $n-2$ MoE + Layer $n-1$ Attn + Layer $n-1$ MoE」** 的超宽计算隐藏窗，将 50–150µs 的 SSD 随机读隐藏到几乎零停顿（等待占比 **0.8%–1.7%**），且前瞻选块即数学 Ground-Truth，**无任何猜错回退重读**。
3. **PD 分离 + 全局闪存池化**：
   Prefill 节点把长历史写入共享 NVMe 池，多个 Decode 节点按需稀疏读取。相比节点本地 DRAM，全局共享闪存池彻底消除了**各节点重复缓存 Prefix 的空间浪费**以及**高并发调度负载倾斜**，这正是其在 1,152 并发下反超本地 DRAM 的根本原因。

---

## 三、 底层源码与硬件协议揭秘：16.2 µs 零 CPU 单边提交流程

MFlashKV 开源代码的核心突破在于**把 Host CPU 从运行时数据面彻底踢出**，让加速器自己担任 NVMe Initiator。

### 3.1 四大核心源码组件
1. **独占式内核驱动 `mflashkv_target.ko`（`mflashkv_target.c`）**：
   - 通过 `/dev/mflashkv_target` 暴露控制接口，取得目标 NVMe 控制器的**排他性控制权**（绕过 Linux VFS 与通用块设备层，部署时要求绑定专用离线裸盘）。
   - 启动期将 NVMe 的 **Submission Queue（SQ）**、**Completion Queue（CQ）**、**Data Slots** 与硬件 **Doorbell 寄存器** 直接映射到加速器可单边访问的 BAR / RDMA 内存域。
2. **无锁队列抽象 `IoLink`**：
   - 每条 `IoLink` 独占一对 NVMe 硬件 Queue Pair（SQ + CQ），无锁并发。
   - 请求按 `IoLink` 维度聚合打包，由设备端 Kernel 直接构造标准 **64-byte NVMe 命令描述符（SQE）**。
3. **两阶段设备端原生流原语（天然嵌入 CUDA / ACL Graph！）**：
   - **`Submit` 阶段（`submit_batches` / Issue Kernel）**：解析设备端缺失块列表，执行单边写入并敲响 SQ-Tail Doorbell，**全程异步、不阻塞主计算流**。
   - **`Finish` 阶段（Completion Kernel）**：在消费层（Layer $n$）Attention 前入队，校验 CQ 完成条目并更新 CQ-Head Doorbell。

### 3.2 极精妙的硬件防乱序提交链（~16.2 µs 提交延迟）

在 PCIe 与 RoCEv2 网络中，存在经典的**写乱序隐患（Relaxed Ordering Hazard）**：如果敲 Doorbell 的写包比 64B SQE 描述符写包先到达 NVMe 控制器，控制器就会读到半截脏描述符！MFlashKV 用一条三步单边硬件操作链完美解决该问题：

```mermaid
sequenceDiagram
    participant Acc as AI 加速器 (CUDA Graph / 昇腾 AIV)
    participant Fabric as 零拷贝传输面 (DOCA RoCEv2 / 昇腾 UDMA)
    participant Queue as 映射的 NVMe SQ / CQ / Doorbell
    participant NVMe as NVMe SSD 裸盘控制器

    Note over Acc,NVMe: [初始化期] mflashkv_target.ko 独占裸盘并完成 SQ/CQ/Doorbell 地址映射，此后 CPU 退出
    Acc->>Fabric: ① One-Sided Write：批量写入 64-byte NVMe SQE 描述符
    Fabric->>Queue: 落入目标 SQ 槽位
    Acc->>Fabric: ② 8-Byte Ordering Readback（保序屏障，确保 SQE 100% 全局可见！）
    Fabric-->>Acc: 返回 8B 确认
    Acc->>Fabric: ③ Fenced SQ-Tail Doorbell Write（整套提交链仅耗时 ~16.2 µs！）
    Fabric->>Queue: 敲响 SQ-Tail 门铃
    Queue->>NVMe: 唤醒控制器抓取 SQE
    par 计算与存储 I/O 完全并行重叠
        Acc->>Acc: 主干全速执行 Layer n-2 MoE + Layer n-1 Attn & MoE
    and
        NVMe-->>Acc: ④ 4 KiB 页零拷贝 DMA/RDMA 直写 HBM 2-Slot Ring Buffer
        NVMe->>Queue: 写入 CQ 完成条目
    end
    Acc->>Queue: ⑤ Finish Kernel 校验 CQ 完成并更新 CQ-Head Doorbell ✓
    Note over Acc: Layer n MSA2 Attention 零等待消费 HBM 预取槽！
```

---

## 四、 双硬件生态底层实现对比（NVIDIA CUDA vs 华为昇腾）

MFlashKV 在设计之初即面向异构算力解耦，在开源仓中同时提供两套生产级底层后端：

| 对比维度 | NVIDIA CUDA 后端（Hopper `sm_90`+） | 华为昇腾 Ascend 后端（昇腾 950 / 950DT） |
| :--- | :--- | :--- |
| **设备端驱动核** | CUDA Kernel（Issue `submit_batches` / Finish 核，直接链入 **CUDA Graph**） | **Ascend AIV（AI Vector）向量核**（适配 **ACL Graph**） |
| **底层传输协议栈** | **DOCA 3.4 GPUNetIO** + **RoCEv2** + `libibverbs` / `libmlx5` + GPUDirect RDMA `peer-memory` | **UDMA**（用户态直接内存访问）+ 本地 **URMA**（Unified Reliable Messaging Architecture）Endpoint |
| **编译与系统依赖** | Linux x86-64 · CUDA Toolkit · DOCA 3.4 · C++17 | 华为 **CANN** 软件栈 · **BiSheng（毕昇）编译器** · `ACLSHMEM` / `HCCP` 头文件 |
| **核心优势** | 支持跨节点远程共享 NVMe 池，**两端零 CPU 干预**，单次提交低至 **~16.2 µs** | 完美突破昇腾 950DT 仅 GB300 50% HBM 的容量瓶颈，支撑单芯片 **1,589 tok/s** 实测 |

---

## 五、 官方生产流量回放实测数据（DeepSWE · 平均 114k 上下文）

在 **2.74T MiniMax-M4** 模型上回放真实长程编程 Agent 负载（DeepSWE，平均上下文 **114k tokens**），官方白皮书披露了极具说服力的跨并发阶跃数据：

### 5.1 核心性能对比总表

| 并发规模 | 方案配置 | 总吞吐（tok/s） | 中位 TPOT（ms） | SSD 等待占比 | 相对全 HBM 结论 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **768 并发**（HBM 勉强可容纳） | All-HBM 全显存基线 | 38.8K | 14.2 ms | 0% | 理想上限（介质成本 ~\$220/GB） |
| **768 并发** | **MFlashKV 共享 NVMe SSD** | **38.5K** | **14.2 ms** | **1.7%** | **保留 99.3% 吞吐，中位延迟完全持平** |
| **1,152 并发**（超出物理 HBM） | All-HBM 全显存基线 | **2.1K ⛔** | 剧烈恶化 | — | 显存爆满触发驱逐与重算，吞吐暴跌 **-95%** |
| **1,152 并发** | **MFlashKV 共享 NVMe SSD** | **47.6K 🚀** | **17.1 ms** | **~0.8%** | **全 HBM 崩溃态的 22.6×，且反超本地 DRAM！** |

### 5.2 吞吐量跨并发跃迁可视化图表

```mermaid
xychart-beta
    title "2.74T MiniMax-M4 生产流量回放吞吐对比 (单位: K tok/s)"
    x-axis ["768并发 All-HBM", "768并发 MFlashKV", "1152并发 All-HBM(崩溃)", "1152并发 MFlashKV(反超)"]
    y-axis "系统总吞吐 (K tok/s)" 0 --> 55
    bar [38.8, 38.5, 2.1, 47.6]
```

### 5.3 SSD 读盘等待时间占比对比

```mermaid
xychart-beta
    title "Decode 阶段 SSD 读盘等待耗时占比对比 (%)"
    x-axis ["传统投机预取(如Janus)", "MFlashKV (768并发)", "MFlashKV (1152并发)"]
    y-axis "等待占比 (%)" 0 --> 26
    bar [23.4, 1.7, 0.8]
```

---

## 六、 与开源推理框架（vLLM / SGLang / vLLM-Ascend）的对标与集成蓝图

结合对本地三大开源框架最新源码的核验，当前开源界在 KV Offload 上存在明显的**“两张皮”断层**：

| 开源框架现有模块 | 源码位置 | 已具备能力 | 相对 MFlashKV 的核心缺口 |
| :--- | :--- | :--- | :--- |
| **vLLM `TieringOffloadingManager`** | `vllm/v1/kv_offload/tiering/manager.py` | 多级卸载（GPU → CPU Primary → Obj/Disk/P2P-NIXL） | **强制经由 CPU Primary 网关**，且仅支持 Request/Prefix 准入级整段晋升 |
| **SGLang `HiSparse` + `HiCache`** | `sglang/srt/mem_cache/hisparse_memory_pool.py` & `storage_prefetch.py` | `HiSparse` 支持 Decode 稀疏拉取；`HiCache` 支持 HF3FS/Mooncake | `HiSparse` **止步于 Host DRAM**；`HiCache` L3 仅 Request 准入期预取 |
| **vLLM-Ascend `SparseKVOffloadManager`** | `vllm_ascend/distributed/kv_transfer/sparse_kv_offload/` & `attention/sfa_kv_offload.py` | Decode **零全量主 KV** + **Fused LIM 热区过滤** + DSpark Union 去重 | 仅适配 **MLA（128-tok 块）** + 底层走 **CPU DRAM（`memfabric_hybrid`）** + **同层响应式拉取** |

### 推荐工程落地四步集成路线（以 `vLLM-Ascend` / `SGLang-NPU` 为例）

1. **保留上层热区管理，替换底层存储数据面**：
   保留 `vLLM-Ascend` 中极其成熟的 **Fused LIM（LRU 热块命中表 + DSpark 1+N Query Union 去重合并）**，将底层 `memfabric_hybrid` CPU DRAM 搬运扩展对接开源 `MFlashKV` 的 `Submit` / `Finish` 4 KiB NVMe 直通原语。
2. **固定地址 2-Slot 环形预取槽保静态图（ACLGraph / CUDAGraph）**：
   因为 MFlashKV 的 `Submit` 和 `Finish` 均为**纯设备端 Kernel（无 Host CPU Callback）**，天然支持全图捕获！只需按 `layer_id % 2` 预分配两套固定地址的 `topk_ring[2]` 与 `prefetch_kv_ring[2]`，即可做到零断图重放。
3. **16-Token 活跃尾块常驻 HBM（免疫 DSpark Reject 脏盘）**：
   严格区分“已定型满 16-token 块（异步 D2S 刷入 4 KiB SSD 页）”与“未满 16-token 活跃尾块（常驻 HBM）”。当 DSpark 投机校验发生部分拒绝（Reject）时，只需在 HBM 内回滚尾块长度指针与 4× 索引尾槽，底层 SSD 零脏页、零碎片写。
4. **基础设施与运维前置验证**：
   - 集群侧划拨**专用离线裸 NVMe 盘**供 `mflashkv_target.ko` 独占接管；
   - 昇腾侧提前验证宿主机内核版本与 CANN `BiSheng` / `ACLSHMEM` / `URMA` / `UDMA` 驱动栈；
   - 在上线前对目标单机/共享 NVMe 池做 **4 KiB 随机读队列深度与尾延迟（P99）压测**，确认落在 2 个 MoE + 1 个 Attention 的隐藏窗口内。
