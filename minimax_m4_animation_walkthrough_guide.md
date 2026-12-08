# MiniMax-M4 推理核心技术与 5 大互动动画配套讲解手册

> [!NOTE]
> 本手册将全部 **5 个交互式动画演示** 与 **MiniMax-M4 其余核心推理技术点** 整合为一套统一风格、可直接用于明天团队技术洞察现场演示的讲解脚本。每个动画模块均给出 **演示动作指引（点哪里看什么）+ 3 个核心原理解说点 + 引擎落地要点**。

---

## 一、动画 1：2 层前瞻预测（2-Layer Lookahead）流水线
* **对应动画**：[lookahead_animation.html](./lookahead_animation.html)

### 现场演示操作指引
1. 先点左上角切到 **「传统同层对比 (m=0)」**，单步走到 `L2 Attn`，让听众盯住连续两次**红灯（STALL）**。
2. 再切回 **「M4 2层前瞻 (m=2)」**，重点演示 `Step 2 → Step 5`，指给听众看 `L0 Attn → Idx(L2) → SSD 异步读 → HBM Slot 0 READY ✓` 的三流并行重叠。

### 核心讲解（讲清三个本质问题）
1. **为什么要精确卡在 `x'_{n-2}`（Post-Attention / Pre-MoE）？**
   - 传统方案（$m=0$）等到进入 Layer $n$ 才算索引、才发 SSD 读请求，50–150µs 的 SSD 随机读直接把 GPU/昇腾主干卡死（磁盘等待高达 **23.4%**）。
   - M4 让第 $n$ 层的索引器在 **Layer $n-2$ 的 Attention 刚结束、MoE 还没开始** 时就偷看残差流 $x'_{n-2}$：前半段用 **Layer $n-2$ MoE** 掩盖索引器打分与排序耗时，后半段用 **Layer $n-1$ Attn + MoE** 完整吃掉 SSD 异步读盘延迟，把磁盘等待压到 **0.8%–1.7%**。
2. **为什么不会“猜错块、掉智商”？**
   - 与事后强行猜测的投机预取（如 Janus）不同，M4 在**训练期就把 Layer $n$ 索引器原生绑定在 $x'_{n-2}$ 上**，梯度反向传播迫使残差流提前携带下游两层的检索意图。因此推理期前瞻选出的 Top-128 就是数学定义的 Ground-Truth，**100% 训推等价、零回退补读**（仅首两层 Layer 0/1 无前置层，走本地直算）。
3. **为什么右下角只需要 `Slot 0 / Slot 1` 两个槽？**
   - 任何时刻流水线上最多只有两层在途（当前正在预取的偶数层和刚启动索引的奇数层）。按 `layer_id % 2` 乒乓复用固定显存地址的 **2-Slot Ring Buffer**，显存开销极小且**天然兼容 CUDA Graph / ACL Graph 全图捕获不破图**。

---

## 二、动画 2：MFlashKV 零 CPU 直驱 NVMe Doorbell
* **对应动画**：[mflashkv_doorbell_animation.html](./mflashkv_doorbell_animation.html)

### 现场演示操作指引
1. 先切到 **「传统 CPU/VFS 对比」**，演示 1 次读盘如何触发 **4 次 CPU 介入**（同步叫醒 → 穿越 VFS/块层 → 先拷贝进 Host DRAM → 再二次 H2D 搬进 HBM）。
2. 再切回 **「MFlashKV 零CPU直驱」**，指着顶部 **💤 0% 参与** 的 Host CPU 卡片，走完 `mflashkv_target.ko 映射 → Submit 写 64B 描述符 → 直敲 Doorbell → 4 KiB 零拷贝直写 HBM → Finish 收割 CQ` 五步闭环。

### 核心讲解（讲清三个底层硬核点）
1. **为什么传统 SSD 卸载跑不动百万级 4 KiB IOPS？**
   - 瓶子口卡在 Host CPU 和 Linux 内核栈：走 VFS 要经过系统调用、中断和 Host Page Cache 二次中转拷贝；即便用 CPU 侧 SPDK/io_uring，仍免不了 Host-Device 控制面同步与 H2D 二次搬运。
2. **MFlashKV 如何把 GPU / 昇腾变成 NVMe Initiator？**
   - 启动期由独占内核模块 `mflashkv_target.ko` 接管离线裸盘，将 NVMe 的 **SQ/CQ 队列、Data Slots 和硬件 Doorbell 寄存器** 一次性映射至加速器地址空间。
   - 运行期全程零 CPU 介入：**NVIDIA Hopper+** 通过 **DOCA GPUNetIO + RoCEv2 + GPUDirect RDMA**，**华为昇腾 950DT** 通过 **AIV 核 + UDMA / URMA**，由设备端 `submit_batches` 自行拼装 64B NVMe 描述符、直敲 SQ-Tail Doorbell，4 KiB 数据零拷贝直落 HBM 预取槽，最后由 `Finish Kernel` 收割 CQ。
3. **实测收益与静态图红利**：
   - 存储单价从 **~\$220/GB（HBM）** 骤降至 **~\$1.25/GB（SSD，降本 99.4%）**；768 并发中位 TPOT **14.2 ms**（保留 **99.3%** 全 HBM 吞吐），1,152 并发跑出 **47.6K tok/s** 反超本地 DRAM（全 HBM 此时崩至 2.1K tok/s）。
   - 更重要的是：`Submit` / `Finish` 都是**纯设备端 Kernel**，无需 Host Callback，对推理框架开启 FULL CUDA/ACL Graph 极其友好！

---

## 三、动画 3：投机式在线 Softmax（Speculative Online Softmax）
* **对应动画**：[spec_online_softmax_animation.html](./spec_online_softmax_animation.html)

### 现场演示操作指引
1. 先看 **「传统 Online Softmax」**，指出中间红色卡片 **③ AIV 向量单元** 在每个块都被强制拉响重缩放警报。
2. 切回 **「M4 投机快路径 (+10%)」**，看 `Block 1..5` 全程绿灯 **`SKIPPED ✓`**。
3. 点击顶部 **「注入越界块」**（令 `Block 3 = 9.2 > 8.4`），向听众证明：**哪怕出现极罕见越界，黄灯 Fallback 会自动用 $\alpha=\exp(8.4-9.2)$ 无损修正，数学精度 100% 等价！**

### 核心讲解（讲清为什么对昇腾收益格外大）
1. **MSA2 的副作用：块循环暴增 8×**
   - 为了对齐 4 KiB SSD 页，MSA2 把块大小从 128 缩到 16，同样 2,048 个活跃 Token 的 Attention 循环次数从 16 次暴增到 **128 次**。
   - 传统 Online Softmax 每轮都无条件执行 `O_acc *= exp(m_old - m_new)`，在 `[128, 192]` 累加器上产生海量向量乘法，在 **昇腾 Cube/AIV 异构分离架构** 上极易把 AIV 单元打成短板、拖慢 Cube 流水线。
2. **神来之笔：借 Top-128 降序特性走投机快路径**
   - 索引器吐出的 Top-128 块天然按相关性得分降序排列，最先算的头部块大概率已经锁死了全局最大标尺 $m_{\text{spec}}$。
   - 后续 127 块只需做一次轻量级标量比较 `m_j <= m_spec + EPS_GUARD`，绝大多数块直接跳过重缩放、纯 Cube 全速累加；仅罕见越界才触发 Fallback 修正。
3. **高 ROI 空白点**：实测带来 **~10%** 的 MSA2 算子净提速，且改造严格封在 Attention Kernel 内部（零上层侵入），三大开源框架目前均为 **0 实现**。

---

## 四、动画 4：DSpark 5 层草稿 × MFlashKV Union 合并与尾块保护
* **对应动画**：[dspark_union_animation.html](./dspark_union_animation.html)

### 核心讲解
1. **半自回归 + 置信度裁决**：5 层稠密草稿主干并行起草 + 顺序 Markov 头补齐前缀依赖（缓解纯并行草稿后缀衰减），Confidence Head 按实时并发度动态截断验证长度，Forge V2.0 在线锚点回放防止 RL 策略漂移（EAL=5 单流 **>835 tok/s**，32 并发 **4,550 tok/s**）。
2. **Request 级 Union 去重合并**：一次校验 `Anchor + 5 Drafts = 6` 个相邻位置，其 Top-128 块重合度 >92%；合并去重成 1 份 Request-Owned Hot Row，将读盘量从 `768 块` 压至 `~138 块`，立省 **82%+** SSD IOPS 与 HBM 预取槽。
3. **16-Token 尾块常驻 HBM 免疫脏盘**：未满 16 tokens（4 KiB）的活跃尾块永不落盘，草稿部分 Reject 时仅回滚 HBM 尾块长度指针，底层 SSD 零脏页、零碎片写。

---

## 五、动画 5：专用索引器设备剥离（Dedicated Indexer Disaggregation）
* **对应动画**：[indexer_disagg_animation.html](./indexer_disagg_animation.html)

### 核心讲解
1. **破除同卡双重争抢**：1M 上下文下每层需对 25 万个 4× 压缩键打分并做 Top-128 排序；同卡混部不仅在 68 层关键路径上撕出控制流气泡，还挤占国产芯片本就紧张的 HBM。
2. **极小通信换取物理完全并行**：利用昇腾 950DT / 真武 M890 超节点高速卡间互联（HCCS），主干卡异步推送极小的 `x'_{n-2}` 残差切片，专用索引卡并行打分并回传仅 **512 字节（128 × int32）** 的 Block ID（甚至直联触发 MFlashKV）。
3. **帕累托最优交换**：以全群极小卡比代价（吞吐损失 **<2%**），换取主干卡零气泡运行、端到端延迟直降 **~10%**。

---

## 六、其余四大核心推理特性速讲卡（补齐整场汇报闭环）

1. **MSA2 Shared-KV MQA（64 RoPE + 192 无旋转 V 切片）**
   - 128 个 Q 头共享 1 条 256 维向量：前 64 维做 RoPE，后 192 维保持 NoPE 并由 Value 直接零拷贝切片复用（弃用 VO-RoPE 是为避免低精度离群通道正反旋转产生不可逆舍入误差）。
   - 单 Token 单层 KV 压至 **256 Bytes（FP8）**，比 MSA1 缩 **4×**，且 $16 \times 256 \times 1\text{B} = \mathbf{4\text{ KiB}}$ 精确对齐 SSD 页；FP8 微基准 Prefill **4.48×**、Decode **8.0×**。
2. **1D Block-Scaled FP4 QAT（全链路低比特零偏移）**
   - 384 路由专家从 1M 中期训练贯穿至 20% 算力的 RL Rollout 与线上推理全采用原生 1D 块缩放 FP4，把 2.74T 权重压至 **~1.37 TB** 装入国产超节点高速域，彻底根治 PTQ 掉点与 RL 训推偏差（配 Zero-Centered RMSNorm + QK-Norm 护栏）。
3. **MoE 通信重构：AFD 解耦 + 跨微批共享专家融合**
   - 针对 384 选 4 在大 EP 下的 **All-to-All Combine 网络带宽墙**，通过 Attention-FFN 解耦（AFD）动态聚合多路 Attention Token 形成大 Batch 拉满 MoE 算术强度，并跨 Micro-Batch 合并共享专家计算以深度掩盖 Dispatch/Combine 通信。
4. **超节点关键路径超级算子融合（端到端延迟 -8%）**
   - 前置将 QK GEMM 后置 RMSNorm + 64 维 RoPE + FP8 量化 + 4 KiB Shared-KV 写入焊成单核（消除 4 次 HBM 往返）；后置将 O-GEMM 与 HCCS Reduce-Scatter 做 Tile 级通算重叠（在 `vLLM-Ascend` 中可直接基于 `minimax_qknorm_rope_cache.py` 与 `mm_reduce_scatter_fusion_pass.py` 扩展落地）。
