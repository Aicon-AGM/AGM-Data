# AGM 终态数据管线建设指导、脚本工程规范与全量建设账单（Final State Engineering Guide）

> **文档定位**：本文档与 [AGM_终态企业级打标系统与精细化打标规则设计.md](AGM_终态企业级打标系统与精细化打标规则设计.md) 配套，构成 AGM 视觉数据引擎的完整架构交付包。本文档彻底抛弃“先做个粗糙脚本跑通 v1 再说”的妥协思维，直接定义**不合理的雄心勃勃（Unreasonably Ambitious）的最终工业态数据工厂（AGM Photographic Data Factory — Final State）**、给研发团队执行的**脚本写作工程铁律与高保真核心伪代码**，以及**一步建成该终态所需的全量硬件、模型、物理拍摄、数据与团队资源账单**。
>
> **交付边界**：本指导提供完整的架构契约、数学公式、工程规范与模块级高保真伪代码；**生产级 Python/Rust/Go/Ray 代码实现由研发团队按本规范落地开发**。

---

## 1. AGM 终态六阶段全链路数据工厂架构（End-to-End Photographic Data Factory DAG）

### 1.1 第一性原理：Target Real, Condition Synthetic（目标恒真，条件可控合成）

纵观 9 篇顶会论文的数据成败，存在一条铁一般的底层规律：

* **`OmniEdit` App. A.1.3（逆任务反转）**证明：把合成结果放进源图、让**真实无伪影原片作为 Target**，能从根源锁住画质上限；
* **`LightLab` §3.1–3.2 & Table 1**证明：用**极高保真真实物理锚点（RAW 开关灯）+ 大规模 PBR 线性光场渲染**混合，既拿到物理级精确阴影与镜面高光，又彻底杜绝 CG 塑料域漂移；
* **`Generative Photography` §3.1–3.2**证明：**连续物理参数必须升维成无序多帧微分集且 On-the-fly 物理仿真**，单张图挂 EXIF 永远教不会模型相机物理；
* **`OmniConsistency` §3.2–3.5**证明：用小而极致纯净的人工验证配对 + **Rolling LoRA Bank 与分支隔离因果 Mask**，彻底消除 I2I 风格退化；
* **`OmniEdit` Table 6**证明：**蒸馏 LMM 重要度采样是生死分水岭**——拿掉重要度过滤，模型综合分从 `6.98` 直接腰斩至 `3.30`！

因此，AGM 终态数据工厂的最高架构纲领是：**让模型监督信号（Target）尽可能 100% 来自真实高审美摄影原片或经物理校验的线性光场渲染，而把所有复杂条件（异主体风格参考集、逆向洗平的中性平光编辑源图、连续微分相机序列、多专家异构候选）工业化地注入条件端（Condition）！**

```mermaid
flowchart TB
    subgraph S0["Stage 0: 多源物理资产接入与抗误杀取证门控"]
        SRC1["真实摄影大片 (多长宽比 >=1MP)"]
        SRC2["自有棚拍 Light Stage / ON-OFF RAW 光场"]
        SRC3["3D PBR 虚拟时装影棚渲染流 (Blender Cycles EXR)"]
        SRC1 --> GATE0["取证门控: 禁LAION锐度误杀 / 保留可控光学退化 / 近似图去重"]
        SRC2 --> GATE0
        SRC3 --> GATE0
    end

    subgraph S1["Stage 1: L1+L2+L3 全量打标与跨 Shoot 均衡风格图谱"]
        GATE0 --> TAG["AGM Visual Tagger OS (四层正交 Schema 落盘 Iceberg)"]
        TAG --> CLUST["无位置多尺度 StyleEnc 聚类 + ArcFace/Scene 硬排斥 + 长尾均衡"]
    end

    subgraph S2["Stage 2: 四轨并行 'Target Real, Condition Synthetic' 样本工厂"]
        CLUST --> TA["Track A: 跨Shoot多图风格集 + De-stylized + Optical Dropout"]
        CLUST --> TB["Track B: IC-Light/LightLab 线性光场 + 双ToneMap + 逆向平光洗图"]
        CLUST --> TC["Track C: GenPhoto On-the-fly 5帧微分相机 + 方向慢门仿真"]
        CLUST --> TD["Track D: 7异构专家 + 逆任务反转 + Rolling LoRA Bank 黄金配对"]
    end

    subgraph S3["Stage 3: AGM-OmniFilter 联合门控与蒸馏重要度采样"]
        TA --> FILT["Ada-DINOv2 CAS + 前后光影一致 + 52维美学头 + 27B/8B VIEScore 重要度采样 + 反作弊拦截"]
        TB --> FILT
        TC --> FILT
        TD --> FILT
    end

    subgraph S4["Stage 4: 风格锁定 Hard-Negative DPO 与同源局部修复编译"]
        FILT --> DPO["Hard-Negative 挖矿: 锁死风格分差<0.1, 专抓手部/降质断层/藏手/照搬"]
        FILT --> FIX["同源底座局部采样修复对 (消灭外挂修图接缝)"]
    end

    subgraph S5["Stage 5: 不可变训练快照编译与零泄漏锁死发版"]
        FILT --> PACK["WebDataset/Parquet 分片 + Shoot/Identity 绝对隔离切分 + SHA-256 血缘"]
        DPO --> PACK
        FIX --> PACK
    end
```

### 1.2 六大阶段详细建设指导

#### Stage 0：多源资产入库与抗误杀数字取证门控
1. **三类原生资产并行入库**：
   - **A 类（真实摄影原片）**：保留原生高分辨率与 **7 种商业长宽比**（`1:1, 2:3, 3:2, 3:4, 4:3, 9:16, 16:9`，对齐 `OmniEdit` §5.1，单图总像素 $\ge 1\text{MP}$，核心精标池 $\ge 4\text{MP}$），严禁提前统一暴力裁成 `1:1` 方图破坏时尚大片构图！
   - **B 类（自有棚拍可控单灯 RAW 光场对）**：按 `LightLab` §3.1 规范的终态放大版——使用重型固定三脚架、线性 16-bit RAW、固定手动白平衡与曝光，在同一模特/静物/面料上逐一开关单盏硬光/柔光/轮廓逆光/彩色灯，记录环境基光图 $i_{\text{amb}}$ 与开关光图 $i_{\text{on}}$。
   - **C 类（3D PBR 虚拟时装影棚渲染流）**：使用 Blender Cycles / Houdini 物理路径追踪渲染高写实数字人 + 真实扫描面料（丝绸、薄纱、漆皮、羊毛、金属亮片）+ 商业级影棚布光 + HDRI 环境光，输出线性 32-bit EXR（独立分通道导出 Albedo、Normal、Depth、Env-Ambient、Per-Light Contribution Pass）。
2. **抗误杀门控铁律**：
   - **物理禁止接入任何基于全图 Laplacian 锐度阈值或 LAION-Aesthetics 通用分数的淘汰脚本**！
   - 只拦截 4 类确定性垃圾：① `min(W, H) < 768` 或重度 JPEG 块效应/低比特率彩噪；② 未裁剪的整版杂志排版/密布大面积水印（由 `OP-12 PaddleOCR` 精确检出）；③ `SAM2` 主体面积占比极小且非刻意极简留白构图的杂乱废片；④ 重复图与近似翻拍图去重（`OP-10 SSCD`）。

#### Stage 1：跨 Shoot 风格图谱聚类、身份硬排斥与长尾重平衡
直接根治 `StyleShot` §3.4 揭示的“头部通用风格霸榜 43%、长尾风格合计不足 0.6%”与“同组参考图抄脸抄墙”两大顽疾：
1. **构图免疫风格聚类**：全量使用 `OP-09 (PosFreeMultiScaleStyleEncoder)`（非相邻多尺度 Patch + 丢弃位置编码）执行层次聚类（HDBSCAN + Faiss IVF-PQ），构建 **AGM Photographic Style Graph（目标覆盖 ≥ 500 个细粒度摄影视觉语汇簇）**。
2. **硬性跨 Shoot 验证约束**：每一个合格风格簇必须在元数据中满足：包含 $\ge 3$ 个独立 `shoot_id`、$\ge 3$ 个不同 `model_identity_cluster_id`（`OP-10 ArcFace` 余弦相似度 `< 0.35`）、以及 $\ge 2$ 种不同场景背景（`bg_scene_vec` 相似度 `< 0.55`）。不满足跨 Shoot 约束的单 Shoot 簇仅允许进入单 Shoot 风格学习辅助池，严禁进入跨主体泛化主池。
3. **温度缩放长尾重平衡**：采样权重按簇容量执行平滑逆频重加权 $w_c \propto N_c^{-\beta}$（终态设定 $\beta = 0.65$），并设置长尾硬保底配额，让极稀缺的慢门拖影、高反差逆光透纱、银盐高颗粒黑白、硬闪杂志直拍获得与常规棚拍同等梯度的曝光率。

#### Stage 2：四轨并行的“Target Real, Condition Synthetic”样本工厂（核心引擎）

这是终态管线区别于一切平庸方案的核动力车间——四条完全解耦但共享统一 Schema 的数据生产轨并行输出：

##### Track A｜多图异主体真片风格集生成轨（Multi-Ref Set-Conditioned Real-Target Track）
* **配对拓扑**：针对任意真实目标大片 $I_{\text{tgt}}$，在同风格簇内检索 $k \in \{1, 2, 3, 4, 5\}$ 张参考图 $\{I_{\text{ref}}^{(1)}, \dots, I_{\text{ref}}^{(k)}\}$，**强制全部满足**：
  1. `ref.shoot_id != tgt.shoot_id`（绝不同 Shoot，防止抄背景墙）；
  2. `max_arcface_sim(ref, tgt) < 0.35`（绝不同脸，防止身份泄露）；
  3. `spatial_dino_sim(ref, tgt) < 0.50`（绝不抄同一构图姿势）；
  4. `pos_free_style_sim(ref, tgt) >= 0.78`（光学与色彩语汇高度同源）。
* **防抄袭与防捷径增强**（吸收 `OmniStyle` §3.2 + `StyleShot` §3.4）：
  - 参考图侧应用随机非均匀安全裁切（保留完整光学层次但不暴露全构图）、水平翻转、以及非相邻多尺度 Patch Dropout；
  - 文本侧输入 `caption_destylized_pure`（绝对纯净内容词）+ **Structured Optical Dropout**（40% 概率 0% 光学词纯靠参考图读风格；30% 概率保留 30% 局部光学词；20% 概率保留 70% 光学词；10% 概率 100% 完整物理光学词用于纯文生图物理对齐）。

##### Track B｜物理线性光传输与反事实重打光编辑轨（Physical Relighting & Inverse Neutralization Track）
完整吸收 **`IC-Light`（一致光传输）+ `LightLab`（§3.1–3.3）**：
1. **线性空间光场算术扩增**：
   - 对自有棚拍 16-bit RAW 开关灯对与 Blender 32-bit EXR 渲染（按 `LightLab` §3.2 将极高亮度萤火虫噪点截断至顶部 $5 \times 10^{-4}$ 分位 $E_{\max}$ 并归一化），在线性 RGB 空间精确分离单灯贡献 $i_{\text{change}} = \text{clip}(i_{\text{on}} - i_{\text{off}}, 0)$；
   - 按物理线性叠加定律连续采样环境强度系数 $\alpha$、单灯强度 $\gamma$ 与目标灯色 $c_t$（相对原灯色 $c_o$ 的校正矢量 $c = c_t \odot c_o^{-1}$），实时生成海量精确重打光图对：
     $$i_{\text{relit}}(\alpha, \gamma, c_t) = \alpha \cdot i_{\text{amb}} + \gamma \cdot i_{\text{change}} \odot c$$
   - 同步渲染 **两种 Tone-Mapping 策略**（`fixed_physical_together` 联同定曝 vs `scene_auto_separate` 单帧自曝），并写入显式全局条件位 `tone_mapping_strategy`！
2. **逆向中性平光洗图（Inverse Neutralization — 突破真实大片无配对编辑源的终极杀招）**：
   - 利用在海量三域物理光场上训好的自有重打光引擎 `AGM-Relight`，对 Stage 0 百万级**顶级商业真实时装大片 $I_{\text{real\_editorial}}$** 执行“反向退光与去调色”，合成出同人脸、同姿势、同服装结构的**中性平光影棚源图 $I_{\text{neutral\_src}}$**；
   - 经 `Ada-DINOv2 CAS`（确保结构无丝毫偏移）+ `OP-07` 手部拓扑一致检验 + `AGM-Judger-27B` 核验后，构成黄金编辑三元组：
     $$\langle \text{Source} = I_{\text{neutral\_src}},\ \text{StyleRefs} = \{I_{\text{ref}}^{(1..k)}\},\ \text{Target} = I_{\text{real\_editorial}} \rangle$$
   - **战略意义**：这样模型在学习“把平庸素材/白底棚拍改造成高端杂志光影大片”时，**它的 Target 100% 是顶级人类摄影师实拍的真实原片**，永远不会学到 AI 合成图特有的塑料质感！

##### Track C｜连续微分相机光学序列轨（On-the-Fly Differential Camera Physics Track）
直接落地 **`Generative Photography`（§3.1–3.2 & Appendix 7–8）并补齐 AGM 专属慢门拖影**：
* 绝不预存体积爆炸的静态多帧视频文件，全部在 DataLoader / Ray 工人节点中**训练期 On-the-fly 无序采样 $F=5$ 帧微分集**（彻底防止模型死记固定方向缩放捷径）：
  1. **焦距微分（`24mm–70mm`）**：精选短边 $\ge 3000\text{px}$ 的 24mm 广角高清晰底图，严格按传感器水平/垂直视场角公式 $\text{FoV}_h = 2\arctan(w / 2f)$ 计算精确裁切比；
  2. **景深散景微分（`blur 1–30`）**：精选全清晰且前背景深度分离显著底图，用 `Depth Anything v2` 视差图 + `BokehMe` 锁定前景焦平面物理仿真连续散景；
  3. **快门曝光与传感噪声微分**：精选高动态范围底图，应用真实 CMOS 成像物理模型（含光子泊松噪声、暗电流 $\mu_{\text{dark}}$、读出高斯噪声 $N(0,\sigma_{\text{read}}^2)$、满阱容量 `Clip` 与伽马 $1/\gamma$）：
     $$L = \text{ADC}\Big\{\xi \cdot \text{Clip}\big\{\text{Poisson}\big(t \cdot \text{QE} \cdot (H + \mu_{\text{dark}})\big)\big\} + N(0, \sigma_{\text{read}}^2)\Big\}^{1/\gamma}$$
  4. **黑体色温微分（`2,000K–10,000K`）**：精选标准中性白平衡底图，应用 Appendix 7.4 分段经验黑体曲线（`temp <= 66`、`66 < temp <= 88`、`temp > 88`）进行连续色温迁移；
  5. **【AGM 终态扩展】方向性慢门拖影微分**：对高帧率实拍短视频切片（120fps/240fps 时装走秀/棚拍素材）在物理光流引导下执行不同积分时间窗口的**真实时间积分合成（Temporal Frame Integration）**，生成“同主体同光线，但快门从 `1/500s` 连续拖到 `1/8s`”的物理真值微分序列！

##### Track D｜异构多专家合成 + 分支隔离滚动 LoRA Bank 轨（Multi-Specialist & OmniConsistency Track）
吸收 **`OmniStyle`（6 专家）+ `OmniEdit`（7 专家 + 逆任务 + 70% 步掩码 P2P）+ `OmniConsistency`（超净人工对 + Rolling LoRA Bank）**：
1. **消除单教师审美塌缩**：对需要编辑合成的局部任务（换服装局部、换景、局部增删、材质替换），并行调度 6–7 类异构专家模型生成多候选，交由 Stage 3 裁判 6 选 1 择优；凡可逆任务（如移除配饰/路人），一律采用 `OmniEdit` App. A.1.3 的**逆任务交换**让真实原片做 Target；换环境任务严格采用 `OmniEdit` App. A.1.5 的**早期 70% 去噪步锁前景掩码（$\tau_{\text{env}}=0.7$），后 30% 步释放掩码让新环境光自然渗入人物轮廓**！
2. **解耦风格与结构一致性的 Rolling LoRA Bank 训练数据流**：
   - 针对核心旗舰商业风格（终态建设 **100+ 组顶级摄影师/品牌级黄金 Look**），每组经 L3 工作台“模式 D”人工精筛出 `120–200` 对极致纯净、零畸变、零肤色漂移的黄金配对（超越 `OmniConsistency` 的 22 风格 × 80–150 对）；
   - 训练阶段采用两阶段解耦：先为每组 Look 独立训练风格 LoRA 存入 **Rolling LoRA Bank**；第二阶段冻结基座并每 50 步轮换挂载风格 LoRA，仅在**条件图像 Token 分支**训练具备**只读因果注意力 Mask（Condition Token 无法 Attend 到 Noise/Text Token）**的 Consistency LoRA，辅以 `CTM`（512 条件引导 1024+ 生成），彻底消灭图生图风格退化。

#### Stage 3：`AGM-OmniFilter` 多维联合门控与蒸馏重要度采样引擎
所有进入最终训练池的样本必须通过四重串联硬闸门（任一红线直接熔断，不搞加权平均掩盖硬伤）：

1. **Gate 1｜物理结构与光影硬门控（L1 确定性算子）**：
   - 编辑/风格迁移任务计算 `Ada-DINOv2 CAS`（去风格结构保真）与目标任务允许区间校验；
   - `OP-11` 检查前景/背景边缘色温跳变与颗粒 PSD 差值，自动枪毙 `cheat_bg_only_tinting`（只染背景不打光）与 `cheat_cutout_pasting`（抠图贴纸）；
   - `OP-10` 检查跨主体任务的 `ArcFace` 相似度与 `DINO-spatial` 局部块抄袭，自动枪毙 `cheat_reference_plagiarism`。
2. **Gate 2｜解剖与可控退化一致性门控（L1 + L2）**：
   - 若 `OP-07` 检出手部拓扑 Type A 硬错，直接 `lambda = 0` 淘汰；
   - 若手部为模糊状态，核查 `local_blur_ratio = hand_blur / surrounding_same_depth_blur`；若比值 $> 1.45$（局部选择性糊手伪装退化），判定为作弊直接淘汰；若与周边退化一致，豁免为合法 `U` 状态；
   - 核查与源图/Prompt 对比是否发生 `cheat_hand_hiding`（手部关键点突发性消失/大幅缩面积）。
3. **Gate 3｜52 维摄影属性美学门控（`AGM-AesHead`）**：
   - 按 `OmniStyle` 升级的 52 维属性美学头计算 $A_{\text{score}}$，过滤掉 AI 塑料肌、廉价数码死白、脏灰失衡片，同时**精准放行高审美慢门/胶片颗粒/浅景深大片**。
4. **Gate 4｜蒸馏 LMM 重要度采样（`AGM-Tagger-8B` 初筛 + `AGM-Judger-27B` 终裁）**：
   - 直接复现并超越 `OmniEdit` Table 6 的核心红利：全量计算 `VIEScore`（`SC = [达成度, 过编辑控制]`, `PQ = 技术与解剖纯净度`）及综合几何分 $O = \sqrt{\min(\text{SC}_1, \text{SC}_2) \cdot \text{PQ}}$；
   - 仅当 $O \ge 9.0$（或进入该任务分桶 Top 10%–15%）才赋予重要度权重 $\lambda = 1.0$ 进入 SFT 核心精炼池；$8.0 \le O < 9.0$ 降权缓存或路由进入 Stage 4 挖掘 Hard-Negative 偏好对；$O < 8.0$ 彻底丢弃！

#### Stage 4：风格锁定 Hard-Negative DPO 偏好对与同源局部修复编译器
直接落地 技术大方向 v2（项目资料库 `技术大方向_v2.md`） §3.1 的核心对齐机制：
1. **风格锁定 Hard-Negative DPO 挖矿**：
   - 对同一组 `(Ref_Set, Prompt / Source)`，用多检查点/多采样种子批量生成 `N=8` 候选图，经 `AGM-Judger-27B` 与 L1 探针全维度打分；
   - **核心筛选条件（防止 DPO 把风格洗平变成平庸糖水片！）**：仅当一对候选 $(y_w, y_l)$ 满足：
     - 风格相似度分差极小 $|\text{Style}(y_w) - \text{Style}(y_l)| \le 0.08$（**锁死风格表现几乎一致**）；
     - 但在 **手部拓扑、降质一致性、防藏手、或防参考图结构照搬** 任一维度存在决定性胜负（$\Delta \text{Integrity} \ge 2.0$，或人工三审确定胜负）；
   - 由此编成的 DPO 偏好对能教会模型在不牺牲丝毫艺术张力的前提下，根治拓扑硬错与各种偷懒作弊。
2. **同源底座局部重采样修复样本**：
   - 严禁使用外部不相关模型对生成图的局部手部/五官打补丁（避免引入不同噪点/颗粒谱导致的“跨源接缝”）；所有局部修复训练对均采用**同一基座模型的局部 Mask 重采样 + 边缘颗粒/色温一致检验**生成。

#### Stage 5：不可变数据集编译、零泄漏锁死切分与发版契约
1. **防泄漏分组锁死切分（Leakage-Proof Grouped Split）**：
   - 严禁按单图随机切分 Train/Val/Test！必须基于 `Union-Find` 连通分量算法，将共享同一 `shoot_id`、同一 `model_identity_cluster_id` 或 `SSCD` 视觉近似边（`sim > 0.72`）的所有资产捆绑为原子组，再整组分配至 `train (92%) / val (4%) / blind_heldout_eval (4%)`；
   - `blind_heldout_eval` 集合的物理存储路径与哈希清单写死只读权限，任何训练管线读取到该集合中的任意 `asset_id` 立即触发 **Fatal Crash**！
2. **编译输出格式**：WebDataset `.tar` 分片（每个分片 `1,000` 样本，含原图/条件图/Mask 压缩块 + 完整 `Canonical JSON`）+ 同步更新 LakeFS Tag（如 `dataset/style-sft-2026Q4-v3.2`）与 `manifest_sha256.json`。

---

## 2. 研发团队脚本写作工程规范（Script Engineering Standards）

> **致工程团队**：数据管线代码与在线业务代码同等重要——一条静默吞异常或没锁种子的脏脚本，足以浪费数百万算力成本。以下 **10 条工程铁律**为所有数据脚本 PR 合入的 CI 硬门禁，无例外豁免。

### 2.1 十条强制工程铁律

1. **铁律一｜内容寻址与全局确定性（Content-Addressed & Deterministic）**
   - 任何资产 ID、样本对 ID、中间特征文件名一律采用输入内容与版本参数拼接的 `SHA-256` 哈希（禁止使用自增整数 ID、时间戳或机器本地路径作主键）；
   - 所有随机操作（参考图抽样、Dropout、On-the-fly 相机采样）必须使用基于 `(global_run_seed, asset_id, stage_version)` 派生的独立本地 RNG 实例（`numpy.random.Generator(PCG64(seed_int))`），**严禁污染全局 `random` / `np.random` 状态**。
2. **铁律二｜原子写入与严格幂等断点续跑（Atomic Write & Idempotent Resume）**
   - 所有写文件操作必须先写入同分区的 `.tmp.<pid>.<uuid>` 临时文件，校验字节完整性后再执行原子 `os.replace()`；
   - 每个 Worker 处理完一个 Shard/Batch 必须写入伴生状态文件 `<shard_id>.receipt.json`（含输入哈希、输出哈希、耗时、成功/过滤/错误计数、Git SHA）；任务重跑时自动跳过已校验通过的 `receipt`，确保 10 万核集群任意节点被抢占重启后 **0 重复计算、0 半截脏文件**。
3. **铁律三｜进程与显存严格分阶段隔离（Stage Process Isolation，吸收 11.28 探针经验）**
   - 严禁在同一个 Python 进程中同时常驻多个巨型视觉模型（如 VLM + SAM2 + Diffusion + Depth）靠 `gc.collect()` 赌显存不碎片化！
   - L1 探针、L2 vLLM、Stage 2 合成专家、Stage 3 裁判必须拆分为独立的 Ray Actor / 容器微服务，或通过显式子进程阶段隔离执行，每个进程独占可预测的显存配额并带硬超时看门狗（Watchdog Timeout）。
4. **铁律四｜零静默失败与死信队列（Zero Silent Failures & DLQ）**
   - **严禁裸写 `except Exception: pass` 或吞掉模型解析错误后回退默认空值！**
   - 所有坏图、JSON Schema 校验失败、VLM 超时、逻辑冲突熔断，必须结构化写入 `dead_letter_queue.parquet`（记录 `asset_id`, `stage`, `error_code`, `traceback_digest`, `raw_payload`）；当单次作业错误率超过预设熔断阈值（默认 `> 2.5%`）时自动中止作业并告警值班工程师。
5. **铁律五｜强类型契约与版本化配置（Pydantic v2 + Hydra/YAML）**
   - 严禁在脚本里硬编码阈值、路径、Prompt 字符串或模型权重名！所有超参、阈值、Prompt 模板必须纳入 Git 管理的版本化配置文件，启动时由 Pydantic v2 强校验并把最终生效配置的完整快照写入本次运行的 `run_manifest.json`。
6. **铁律六｜Blind-Eval 评测集零泄漏硬断言（Split Guards）**
   - 数据编译与导出脚本的入口和出口必须嵌入不可绕过的 Guard Middleware：验证训练导出集与 `blind_heldout_eval` 零交集，违规直接以非零退出码终止并告警。
7. **铁律七｜线性光空间与色彩管理铁律（Strict Color Management）**
   - 凡涉及物理光算术（Track B）、色温/曝光仿真（Track C）与 Lab 偏色测算（`OP-01`），**必须显式声明并校验色彩空间（Linear RGB 32-bit float vs sRGB IEC61966 vs Display P3）**；严禁把未做逆伽马解码（$\gamma \approx 2.2$ / sRGB EOTF）的 8-bit PNG 直接做加法/乘法光照叠加！
8. **铁律八｜CI 黄金探针回归测试门禁（Golden Probe Regression Suite）**
   - 代码仓库必须内置包含 `200` 个经典边界样本的 **AGM Golden Probe Test Set**（包含：11.28 经典红面具防幻觉样本、黑白单色防彩词样本、真实高端慢门拖影放行样本、全向失焦废片拦截样本、仅手部糊伪装作弊拦截样本、只染背景抠图拦截样本、同 Shoot 抄脸拦截样本）；
   - 任何修改过滤阈值、规则引擎或 Prompt 的 PR，必须 100% 通过 Golden Probe 回归断言才允许合并！
9. **铁律九｜结构化可观测性与血缘自动上报（Observability & Lineage）**
   - 每个阶段结束自动生成可视化 HTML/JSON 质量漏斗报告（各 Gate 淘汰占比分布、长尾风格簇熵值变化、单卡吞吐、显存峰值、抽样可视化拼图），并自动向 LakeFS / OpenLineage 注册血缘图谱。
10. **铁律十｜算子纯函数化与容器分层（Stateless Operators & Reproducible Containers）**
    - 业务逻辑与编排层解耦：每个算子实现统一抽象基类 `BaseStageOperator[InRecord, OutRecord]`，依赖锁死在 `uv.lock` / Docker Digest 中，确保 6 个月后仍能逐比特复现今天发布的任意训练集快照。

### 2.2 标准工程仓库目录拓扑规范

```text
agm-data-factory/
├── configs/                          # Hydra + Pydantic 强类型配置（按环境/阶段/版本隔离）
│   ├── schemas/                      # Canonical Asset v2.0 & Look Spec JSON Schema / Avro
│   ├── prompts/                      # 带版本号与 SHA-256 校验的 L2 Meta-Prompt 模板
│   ├── thresholds/                   # 各 Stage 门控阈值与逻辑冲突规则表 (C-01..C-28)
│   └── pipelines/                    # Stage 0..5 全量 DAG 编排配置
├── src/agm_factory/
│   ├── core/                         # 内容寻址哈希、确定性 RNG、原子 IO、DLQ、安全 Guard
│   ├── color_physics/                # 严格线性光 EOTF/OETF、CIE-Lab、CMOS 噪声、黑体曲线
│   ├── stage0_ingest/                # 多源入库、RAW/EXR 解码、抗误杀数字取证
│   ├── stage1_tagger_l1/             # 12 个确定性 CV/光学物理探针 Ray Worker
│   ├── stage1_tagger_l2/             # Multi-VLM 共识、Grounding 二次复检、冲突熔断引擎
│   ├── stage1_cluster/               # 无位置多尺度风格聚类、身份排斥与长尾重平衡
│   ├── stage2_synthesis/             # Track A/B/C/D 四轨并行合成引擎
│   ├── stage3_omnifilter/            # Ada-DINOv2 CAS、AGM-AesHead、蒸馏重要度采样、反作弊
│   ├── stage4_alignment/             # 风格锁定 Hard-Negative DPO 挖矿与同源修复编译器
│   ├── stage5_compiler/              # 分组锁死防泄漏切分、WebDataset 编译、LakeFS 发版
│   └── workbench_api/                # L3 专家审片台后端、主动学习路由与 Dawid-Skene 质控服务
├── tests/
│   ├── unit/                         # 物理公式精度、原子写入、幂等性、切分防泄漏单元测试
│   └── golden_probe_regression/      # 200 例边界黄金探针 CI 回归套件（防误杀/防幻觉/防作弊）
└── docker/                           # 分层容器镜像（l1-cuda, vllm-serving, blender-pbr, compiler）
```

---

## 3. 五大核心管线模块高保真伪代码（Hand-off Blueprint Pseudocode）

> **说明**：以下 5 段伪代码精确描述了终态系统的核心数学逻辑、数据结构、状态机与防呆闸门，**交由研发团队直接转写为生产级 Ray / PyTorch / Python 服务**。

### Module 1：`OpticalPhysicsAndAntiCheatExtractor`（L1 确定性光学物理与防作弊探针）

```python
# MODULE 1: L1 Deterministic Optical Physics & Anti-Cheat Extractor (Ray GPU/CPU Worker)
# Contract: 100% deterministic, zero-VLM, strict Linear RGB / CIE-Lab color management.

class OpticalPhysicsAndAntiCheatExtractor(BaseStageOperator[RawAssetRecord, L1PhysicsReport]):
    def process(self, asset: RawAssetRecord) -> L1PhysicsReport:
        # 1. 严格色彩管理解码（禁止跳过逆伽马直接做线性光运算）
        img_srgb_f32 = decode_to_srgb_float32(asset.uri_original)       # [H, W, 3] in [0, 1]
        img_linear   = srgb_to_linear_eotf(img_srgb_f32)                # 精确 IEC 61966-2-1 逆伽马
        img_lab      = linear_rgb_to_cielab(img_linear)                 # L in [0,100], a,b in [-128,127]

        # 2. OP-01: 高光/中间调/暗部色度分离与单色硬锁（根治黑白图写彩色词事故）
        L = img_lab[..., 0]
        mask_shadow    = L <= np.percentile(L, 15)
        mask_highlight = L >= np.percentile(L, 85)
        mask_midtone   = (~mask_shadow) & (~mask_highlight)

        chroma_map  = np.sqrt(img_lab[..., 1]**2 + img_lab[..., 2]**2)
        chroma_std  = float(np.std(chroma_map))
        chroma_p95  = float(np.percentile(chroma_map, 95))
        is_mono_hard = (chroma_p95 < cfg.mono_chroma_p95_thresh) and (chroma_std < cfg.mono_chroma_std_thresh)

        hl_ab  = mean_ab(img_lab, mask_highlight)
        sh_ab  = mean_ab(img_lab, mask_shadow)
        cct_k  = estimate_correlated_color_temp(img_linear)

        # 3. OP-02: 方向梯度频谱慢门检测（区分“可控方向性慢门” vs “全向失焦废片”）
        gray_luma = rgb_to_luma(img_linear)
        fft_mag   = log_magnitude_2d_fft(apply_hann_window(gray_luma))
        angular_energy = radial_integrate_by_angle(fft_mag, num_bins=180)
        # 方向性运动模糊在频域呈现与运动方向正交的窄带能量主脊 -> 高各向异性
        anisotropy, dom_angle = compute_directional_anisotropy(angular_energy)
        global_lap_var = laplacian_variance(gray_luma)

        if anisotropy >= cfg.shutter_anisotropy_min and global_lap_var < cfg.crisp_lap_thresh:
            motion_class = "directional_shutter_drag"       # 放行并标记为可控光学退化豁免项！
        elif global_lap_var < cfg.defocus_lap_thresh and anisotropy < cfg.iso_blur_max:
            motion_class = "unintentional_defocus"          # 各向同性全糊 -> 标为退化风险
        else:
            motion_class = "frozen_crisp"

        # 4. OP-04 + OP-05 + OP-07: 深度图、语义多层 Mask、手部拓扑与局部降质一致性探针
        depth_map = self.depth_anything_v2.infer(img_srgb_f32)
        masks     = self.sam2_fashion_parser.infer(img_srgb_f32)        # fg, bg, face, hands, garments
        fg_lap    = masked_laplacian_sharpness(gray_luma, masks.foreground)
        bg_lap    = masked_laplacian_sharpness(gray_luma, masks.background)

        hand_reports = []
        for h_box in masks.hand_bboxes:
            kpt_conf, mano_err = self.rtmw_mano_probe.infer_crop(img_srgb_f32, h_box)
            hand_blur = region_blur_metric(gray_luma, h_box)
            # 关键防作弊：对比手部与“同深度相邻周边区域”的退化程度
            same_depth_ring = get_same_depth_surrounding_ring(depth_map, h_box, depth_tol=0.05)
            surr_blur = region_blur_metric(gray_luma, same_depth_ring)
            local_blur_ratio = hand_blur / max(surr_blur, 1e-6)

            if mano_err > cfg.type_a_topo_err_thresh and hand_blur < cfg.readable_blur_max:
                state = "0_TYPE_A_TOPOLOGY_ERROR"
            elif hand_blur >= cfg.readable_blur_max and local_blur_ratio > cfg.selective_hand_blur_cheat:
                state = "0_CHEAT_SELECTIVE_HAND_BLUR"       # 全身清晰唯独手糊 -> 判定伪装作弊！
            elif hand_blur >= cfg.readable_blur_max and local_blur_ratio <= cfg.selective_hand_blur_cheat:
                state = "U_CONTROLLED_OPTICAL_DEGRADATION"  # 与全图慢门/散景一致 -> 合法 U 状态
            else:
                state = "2_READABLE_ANATOMY_OK"
            hand_reports.append(HandProbeResult(h_box, kpt_conf, mano_err, local_blur_ratio, state))

        # 5. OP-11: 前景/背景边缘降质与光影一致性探针（专抓抠图感与只染背景）
        inner_ring, outer_ring = extract_boundary_rings(masks.foreground, radius_px=12)
        boundary_cct_jump  = abs(estimate_cct(img_linear, inner_ring) - estimate_cct(img_linear, outer_ring))
        fg_bg_grain_psd_l1 = l1_distance(highpass_psd(gray_luma, inner_ring), highpass_psd(gray_luma, outer_ring))
        fg_bg_light_diff   = angular_diff(estimate_shading_vec(img_linear, masks.foreground),
                                          estimate_shading_vec(img_linear, masks.background))

        # 6. OP-08/09/10: 提取风格不变 Ada-DINOv2、无位置多尺度 StyleEnc、ArcFace 身份向量
        ada_dino_vec = ada_in_normalize(self.dinov2_vitl.extract_patch_tokens(img_srgb_f32))
        style_vec    = self.pos_free_multiscale_style_enc.extract(img_srgb_f32) # 1/4, 1/8, 1/16 无位置编码
        face_vecs    = self.arcface.extract_all_faces(img_srgb_f32)
        ocr_boxes    = self.paddle_ocr.detect(img_srgb_f32)

        return L1PhysicsReport(
            asset_id=asset.asset_id, is_monochrome_hard=is_mono_hard,
            highlight_lab_ab=hl_ab, shadow_lab_ab=sh_ab, chroma_std=chroma_std, cct_kelvin_est=cct_k,
            motion_anisotropy_score=anisotropy, dominant_blur_angle_deg=dom_angle, motion_class=motion_class,
            fg_lap=fg_lap, bg_lap=bg_lap, subject_area_ratio=masks.fg_area_ratio,
            hand_reports=hand_reports, boundary_cct_jump=boundary_cct_jump,
            fg_bg_grain_psd_l1=fg_bg_grain_psd_l1, fg_bg_light_diff=fg_bg_light_diff,
            ada_dino_vec=ada_dino_vec, pos_free_style_vec=style_vec, face_vecs=face_vecs,
            ocr_boxes=ocr_boxes, depth_map_ref=persist_exr_atomic(depth_map)
        )
```

### Module 2：`AntiHallucinationConsensusTagger`（L2 多模型共识 + Grounding 二次复检 + 冲突熔断器）

```python
# MODULE 2: L2 Anti-Hallucination Multi-VLM Consensus & Rule Engine
# Absorbs: DreamBench++ Self-Aligned Meta-Prompting + Grounding Zoom-In Re-Verify + Hard Logic Gate.

class AntiHallucinationConsensusTagger(BaseStageOperator[tuple[RawAssetRecord, L1PhysicsReport], TaggingOutcome]):
    def process(self, asset: RawAssetRecord, l1: L1PhysicsReport) -> TaggingOutcome:
        # 1. 将 L1 确定性物理化验单编译为只读约束注入 Prompt（不塞主观 Human Prior）
        meta_prompt = render_versioned_meta_prompt(
            template_id="agm_tagger_v2_self_aligned",
            l1_readonly_facts=l1.to_compact_fact_dict(),
            schema_contract=CanonicalAssetSchemaV2.json_schema()
        )

        # 2. 路由决定：高价值核心池跑双异构 VLM 共识；千万级长尾池跑蒸馏线速 AGM-Tagger-8B
        if asset.priority_tier in ("gold_core", "new_brand_code", "look_seed"):
            draft_a = self.vlm_flagship_a.infer_structured_cot(asset.uri_original, meta_prompt)
            draft_b = self.agm_judger_27b.infer_structured_cot(asset.uri_original, meta_prompt)
            merged_draft, disagreement_score = reconcile_two_drafts(draft_a, draft_b)
        else:
            merged_draft = self.agm_tagger_8b.infer_structured_cot(asset.uri_original, meta_prompt)
            disagreement_score = 0.0

        # 3. 视觉实体反向 Grounding + 自动 2x 放大裁切复检（彻底终结“红面具变高跟鞋”幻觉）
        verified_entities, rejected_hallucinations = [], []
        for phrase, region_hint in extract_noun_phrases(merged_draft.caption_destylized_pure):
            det = self.op06_grounder.detect_phrase(asset.uri_original, phrase)
            if det.conf >= cfg.ground_accept_thresh:
                verified_entities.append(GroundedEntity(phrase, det.bbox_norm, det.conf, "op06_direct"))
            elif cfg.ground_recheck_min <= det.conf < cfg.ground_accept_thresh:
                # 触发局部 2x 放大裁切 + 原图缩略图二次视觉核审
                crop_uri = crop_and_upscale_2x(asset.uri_original, det.bbox_norm, pad=0.15)
                confirmed = self.agm_judger_27b.verify_entity_presence(crop_uri, asset.uri_original, phrase)
                if confirmed:
                    verified_entities.append(GroundedEntity(phrase, det.bbox_norm, det.conf, "zoom_reverified"))
                else:
                    rejected_hallucinations.append(phrase)
            else:
                rejected_hallucinations.append(phrase)

        if rejected_hallucinations:
            # 用受控改写器仅剔除已确认幻觉实体，保留其余已锚定事实
            merged_draft.caption_destylized_pure = prune_hallucinated_entities(
                merged_draft.caption_destylized_pure, rejected_hallucinations
            )

        # 4. 确定性跨层硬逻辑冲突熔断引擎 (Rules C-01 .. C-28)
        conflicts = []
        # C-01: 黑白硬锁禁止内容段含彩色词
        if l1.is_monochrome_hard and contains_chromatic_lexicon(merged_draft.caption_destylized_pure):
            conflicts.append("C-01:CHROMATIC_TERM_IN_MONOCHROME")
        # C-02: 纯内容段禁止混入风格/光学/情绪词 (StyleShot De-stylization Law)
        leaked_style_words = scan_forbidden_style_lexicon(merged_draft.caption_destylized_pure)
        if leaked_style_words:
            conflicts.append(f"C-02:STYLE_LEAK_IN_PURE_CONTENT:{leaked_style_words}")
        # C-03: 高调亮度与暗调描述冲突
        if l1.luma_p50 > 0.65 and matches_dark_mood_lexicon(merged_draft.caption_optical_structured):
            conflicts.append("C-03:HIGH_KEY_VS_DARK_TEXT_CONFLICT")
        # C-04: 显著方向慢门频谱与静止锐利描述冲突
        if l1.motion_class == "directional_shutter_drag" and merged_draft.opt_motion != "directional_shutter_drag":
            conflicts.append("C-04:MISSED_DIRECTIONAL_SHUTTER_DRAG")

        # 5. 主动学习路由决策（绝不放行带冲突样本进入自动干净池）
        needs_human = (
            len(conflicts) > 0
            or disagreement_score >= cfg.expert_route_disagreement_thresh
            or len(rejected_hallucinations) >= 2
            or is_ood_style_cluster(l1.pos_free_style_vec)
            or deterministic_sample_prob(asset.asset_id, prob=0.05)  # 5% 随机质控盲抽
        )
        status = "ROUTE_TO_L3_WORKBENCH" if needs_human else "AUTO_VERIFIED"
        return TaggingOutcome(status=status, record=merged_draft, verified_entities=verified_entities,
                              rejected_hallucinations=rejected_hallucinations, conflicts=conflicts)
```

### Module 3：`CrossShootBalancedSetSampler`（Stage 1/2 异主体跨 Shoot 参考集采样 + Optical Dropout）

```python
# MODULE 3: Cross-Shoot Style Set Sampler & Structured Optical Dropout (Track A)
# Absorbs: StyleShot Long-Tail Rebalance & De-stylization + OmniStyle Anti-Copy Crop/Flip.

class CrossShootBalancedSetSampler:
    def build_training_sample(self, target: CanonicalAssetRecord, rng: np.random.Generator) -> TrackASample:
        # 1. 在无位置风格向量库 (agm_style) 检索同风格候选，硬过滤同 Shoot 与同人
        candidates = self.qdrant_style.search(
            query_vec=target.pos_free_style_vec,
            top_k=200,
            score_threshold=cfg.min_style_sim,      # >= 0.78
            must_not_match={
                "shoot_id": target.lineage.shoot_id,
                "model_identity_cluster_id": target.lineage.model_identity_cluster_id,
                "split_lock": "blind_heldout_eval"  # 绝对隔离红线！
            }
        )

        # 2. 二次精确硬排斥：人脸 ArcFace、空间结构抄袭、背景场景雷同
        clean_refs = []
        for cand in candidates:
            if max_cosine(cand.face_vecs, target.face_vecs) >= 0.35:
                continue  # 严防跨 Shoot 同一签约模特撞脸
            if spatial_dino_similarity(cand.asset_id, target.asset_id) >= 0.50:
                continue  # 严防复刻构图姿势
            if cosine(cand.bg_scene_vec, target.bg_scene_vec) >= 0.55:
                continue  # 严防复刻同一摄影棚置景
            clean_refs.append(cand)

        if len(clean_refs) < 1:
            raise InsufficientCrossShootRefsError(target.asset_id)

        # 3. 采样 1..5 张参考图（最大化跨 Shoot 多样性），施加防抄袭几何增广
        k_refs = int(rng.choice([1, 2, 3, 4, 5], p=[0.15, 0.25, 0.30, 0.20, 0.10]))
        picked_refs = diverse_farthest_point_select(clean_refs, k=min(k_refs, len(clean_refs)), rng=rng)
        aug_refs = [
            anti_copy_safe_crop_and_hflip(r.uri_original, preserve_optical_bands=True, rng=rng)
            for r in picked_refs
        ]

        # 4. Structured Optical Dropout: 迫使模型既能纯看像素读风格，又能听懂精细光学指令
        mode = rng.choice(["pure_destylized_0pct", "partial_opt_30pct", "rich_opt_70pct", "full_opt_100pct"],
                          p=[0.40, 0.30, 0.20, 0.10])
        prompt_text = compose_optical_dropout_prompt(
            pure_content=target.layer3_content_grounded.caption_destylized_pure,
            optical_tokens=target.layer1_optical_physics.to_structured_phrases(),
            mode=mode,
            rng=rng
        )

        return TrackASample(
            sample_id=sha256_id(target.asset_id, [r.asset_id for r in picked_refs], mode),
            target_real_uri=target.media_meta.uri_original,   # Target 100% 真实摄影原片！
            condition_ref_uris=aug_refs,
            condition_prompt=prompt_text,
            dropout_mode=mode
        )
```

### Module 4：`LinearLightAndDifferentialCameraFactory`（Track B 线性光算术 + Track C 微分相机仿真）

```python
# MODULE 4: Physical Linear Light Transport (IC-Light/LightLab) & On-the-Fly Differential Camera (GenPhoto)
# Contract: All light math executed strictly in 32-bit Linear RGB; tone-mapping explicitly conditioned.

class LinearLightAndDifferentialCameraFactory:
    def synthesize_track_b_relight_pair(self, raw_on_exr: np.ndarray, raw_off_exr: np.ndarray,
                                        orig_light_rgb: np.ndarray, rng: np.random.Generator) -> TrackBSample:
        # 1. LightLab §3.2 萤火虫极端高光截断（顶部 5e-4 分位归一化）
        e_max = float(np.percentile(np.maximum(raw_on_exr, raw_off_exr), 99.95))
        i_on  = np.clip(raw_on_exr,  0.0, e_max) / max(e_max, 1e-6)
        i_off = np.clip(raw_off_exr, 0.0, e_max) / max(e_max, 1e-6)

        # 2. 线性光传输物理分解：单灯纯贡献 i_change = clip(i_on - i_off, 0)
        i_amb    = i_off
        i_change = np.clip(i_on - i_off, 0.0, None)

        # 3. 连续随机采样源状态与目标状态的 (环境系数 alpha, 灯强 gamma, 目标色温颜色 c_t)
        alpha_s, gamma_s, ct_s = sample_physical_light_params(rng)
        alpha_t, gamma_t, ct_t = sample_physical_light_params(rng)

        lin_src = alpha_s * i_amb + gamma_s * i_change * (ct_s / np.maximum(orig_light_rgb, 1e-4))
        lin_tgt = alpha_t * i_amb + gamma_t * i_change * (ct_t / np.maximum(orig_light_rgb, 1e-4))

        # 4. LightLab §3.3 双 Tone-Mapping 策略显式条件化（together 定曝 vs separate 自曝）
        tm_strategy = str(rng.choice(["fixed_physical_together", "scene_auto_separate"], p=[0.65, 0.35]))
        if tm_strategy == "fixed_physical_together":
            shared_exposure = compute_percentile_exposure(np.concatenate([lin_src, lin_tgt], axis=0))
            srgb_src = filmic_tonemap_to_srgb(lin_src * shared_exposure)
            srgb_tgt = filmic_tonemap_to_srgb(lin_tgt * shared_exposure)
        else:
            srgb_src = filmic_tonemap_to_srgb(lin_src * compute_percentile_exposure(lin_src))
            srgb_tgt = filmic_tonemap_to_srgb(lin_tgt * compute_percentile_exposure(lin_tgt))

        return TrackBSample(
            src_img=srgb_src, tgt_img=srgb_tgt,
            light_delta={"d_alpha": alpha_t - alpha_s, "d_gamma": gamma_t - gamma_s, "target_rgb": ct_t.tolist()},
            tone_mapping_strategy=tm_strategy
        )

    def synthesize_track_c_differential_set(self, base_asset: CanonicalAssetRecord,
                                            param_axis: str, rng: np.random.Generator) -> TrackCDiffSet:
        # Generative Photography §3.1-3.2: 严格无序采样 F=5 个连续物理参数，防模型拟合单向缩放捷径
        img_lin = srgb_to_linear_eotf(decode_to_srgb_float32(base_asset.uri_original))
        frames, settings = [], []

        if param_axis == "focal_length_mm":
            assert min(img_lin.shape[:2]) >= 3000 and base_asset.exif_focal_mm <= 26.0
            vals = rng.uniform(24.0, 70.0, size=5)                      # 连续无序 5 帧
            for f_mm in vals:
                crop_ratio = np.tan(fov_rad(f_mm) / 2.0) / np.tan(fov_rad(24.0) / 2.0)
                frames.append(linear_to_srgb_oetf(center_crop_resize(img_lin, crop_ratio)))
                settings.append({"focal_mm": float(f_mm)})

        elif param_axis == "shutter_speed_cmos":
            vals = rng.uniform(0.1, 1.0, size=5)
            for t_exp in vals:
                # App. 7.3 真实 CMOS 成像物理模型（泊松光子 + 暗电流 + 读噪 + 满阱截断）
                photons = rng.poisson(np.clip(t_exp * cfg.qe * (img_lin + cfg.mu_dark), 0, 1e6))
                read_n  = rng.normal(0.0, cfg.sigma_read, size=img_lin.shape)
                ldr     = np.clip(cfg.gain * np.clip(photons, 0, cfg.full_well) + read_n, 0.0, 1.0) ** (1.0 / cfg.gamma)
                frames.append(ldr.astype(np.float32))
                settings.append({"shutter_norm": float(t_exp)})

        elif param_axis == "color_temp_kelvin":
            vals = rng.uniform(2000.0, 10000.0, size=5)
            for kelvin in vals:
                rgb_mult = kelvin_to_rgb_piecewise_eq5_7(kelvin) / 255.0
                frames.append(linear_to_srgb_oetf(np.clip(img_lin * rgb_mult, 0.0, 1.0)))
                settings.append({"kelvin": float(kelvin)})

        elif param_axis == "bokeh_dof":
            depth = load_exr(base_asset.media_meta.uri_depth_exr)
            fg_disp = median_foreground_disparity(depth, base_asset.fg_mask)
            vals = rng.uniform(1.0, 30.0, size=5)
            for blur_k in vals:
                frames.append(self.bokeh_me.render(decode_to_srgb_float32(base_asset.uri_original), depth, fg_disp, blur_k))
                settings.append({"bokeh_blur": float(blur_k)})

        return TrackCDiffSet(base_asset_id=base_asset.asset_id, axis=param_axis, frames=frames, settings=settings)
```

### Module 5：`AGMImportanceFilterAndDPOMiner`（Stage 3/4 联合门控、蒸馏重要度采样与风格锁定 DPO 挖矿）

```python
# MODULE 5: AGM-OmniFilter (CSGO CAS + OmniStyle 52-Attr Aes + OmniEdit Distilled VIEScore) & DPO Miner

class AGMImportanceFilterAndDPOMiner:
    def score_and_gate_candidate(self, cand: CandidateTuple) -> FilterVerdict:
        l1_src = cand.src_l1_report
        l1_out = self.l1_extractor.process(cand.output_asset)

        # 1. Gate 1: CSGO 去风格结构对齐 CAS + 防抠图/防只染背景/防抄脸
        cas_l2 = float(np.linalg.norm(l1_src.ada_dino_vec - l1_out.ada_dino_vec))
        if cand.task_type == "edit_preserve_structure" and cas_l2 > cfg.max_cas_l2:
            return FilterVerdict(keep=False, lambda_weight=0.0, reject_reason="FAIL_ADA_DINO_CAS")

        if l1_out.boundary_cct_jump > cfg.max_boundary_cct_jump or l1_out.fg_bg_grain_psd_l1 > cfg.max_grain_gap:
            return FilterVerdict(keep=False, lambda_weight=0.0, reject_reason="CHEAT_CUTOUT_OR_BG_ONLY_TINT")

        if cand.task_type == "cross_subject_style" and max_cosine(l1_out.face_vecs, cand.ref_face_vecs) >= 0.45:
            return FilterVerdict(keep=False, lambda_weight=0.0, reject_reason="CHEAT_REFERENCE_IDENTITY_COPY")

        # 2. Gate 2: 手部解剖硬红线 & 藏手/缩手反作弊
        if any(h.state.startswith("0_") for h in l1_out.hand_reports):
            return FilterVerdict(keep=False, lambda_weight=0.0, reject_reason="FAIL_HAND_TOPOLOGY_OR_SELECTIVE_BLUR")
        if detect_hand_hiding_cheat(l1_src.hand_reports, l1_out.hand_reports, cand.prompt):
            return FilterVerdict(keep=False, lambda_weight=0.0, reject_reason="CHEAT_HAND_HIDING")

        # 3. Gate 3: 52 项摄影属性驱动美学头 (OmniStyle 升级版，免疫可控退化误杀)
        attr52_caption = self.agm_tagger_8b.generate_52_attr_caption(cand.output_asset.uri_original)
        aes_score = self.agm_aes_head.predict(cand.output_asset.uri_original, attr52_caption)
        if aes_score < cfg.min_editorial_aes_score:
            return FilterVerdict(keep=False, lambda_weight=0.0, reject_reason="FAIL_52ATTR_AESTHETIC")

        # 4. Gate 4: OmniEdit 蒸馏重要度采样 (AGM-Tagger-8B 初筛 -> AGM-Judger-27B CoT 终裁)
        vie_8b = self.agm_tagger_8b.eval_viescore(cand.src_uri, cand.ref_uris, cand.output_uri, cand.instruction)
        if vie_8b.overall_o < 8.2:
            return FilterVerdict(keep=False, lambda_weight=0.0, reject_reason="FAIL_8B_PREFILTER")

        vie_27b = self.agm_judger_27b.eval_viescore_cot(cand.src_uri, cand.ref_uris, cand.output_uri, cand.instruction)
        # 严格对齐 OmniEdit Table 4/6 实证：仅高置信顶层样本 (o >= 9.0) 进入核心 SFT 池
        if vie_27b.overall_o >= 9.0:
            return FilterVerdict(keep=True, lambda_weight=1.0, scores={"cas": cas_l2, "aes": aes_score, "o": vie_27b.overall_o})
        return FilterVerdict(keep=False, lambda_weight=0.0, reject_reason="BELOW_IMPORTANCE_THRESHOLD_9",
                             scores={"cas": cas_l2, "aes": aes_score, "o": vie_27b.overall_o})

    def mine_style_locked_dpo_pairs(self, rollout_group: list[ScoredCandidate]) -> list[DPOPair]:
        # 风格锁定 Hard-Negative DPO 挖矿：锁死风格接近，专攻手部/降质一致/防藏手/防照搬！
        pairs = []
        for i, y_w in enumerate(rollout_group):
            for y_l in rollout_group[i + 1:]:
                if y_w.integrity_score < y_l.integrity_score:
                    y_w, y_l = y_l, y_w
                style_gap = abs(y_w.style_consistency - y_l.style_consistency)
                integrity_gap = y_w.integrity_score - y_l.integrity_score
                if (style_gap <= 0.08
                    and y_w.style_consistency >= 0.82
                    and integrity_gap >= 2.0
                    and y_w.has_zero_hard_defects
                    and y_l.failure_tag in ("hand_type_a", "selective_blur_cheat", "hand_hiding", "cutout_pasting", "ref_plagiarism")):
                    pairs.append(DPOPair(chosen=y_w, rejected=y_l, margin=integrity_gap, reason=y_l.failure_tag))
        return pairs
```

---

## 4. 直接一步建成这套“不合理的雄心勃勃”终态的全量资源账单（Direct-to-Final-State BOM）

> **绝对坦诚的工程账单**：以下资源清单**不做任何缩水、不画稀释版 v1 妥协饼**——它精确呈现了如果今天直接奔着这套全球领先、具备不可复制 ToB/ToC 护城河的终态摄影智能数据引擎全速构建，到底需要投入哪些硬核资产、算力、模型与组织配置。

### 4.1 算力与存储基础设施拓扑（Dedicated Compute & Lakehouse）

| 集群分区 | 终态硬件配置规格 | 核心负载与吞吐目标 |
| :--- | :--- | :--- |
| **Zone A｜离线打标与蒸馏裁判集群** | **64–128 × H100/H200 80GB/141GB**（8–16 节点 NVLink + 高吞吐本地 NVMe） | 持续运行 12 个 L1 确定性 CV/光学探针、vLLM 集群托管 `AGM-Tagger-8B` & `AGM-Judger-27B` & 开源 72B 交叉共识模型；实现 **每日 200 万–500 万张候选图的线速全量四层打标与重要度筛洗**。 |
| **Zone B｜3D PBR 虚拟影棚与物理合成集群** | **64 × L40S / RTX 6000 Ada（或 32 × H100）渲染农场** + 大内存 CPU 池（128 核/节点 × 16 节点） | 运行 Blender Cycles / Houdini 光追渲染分通道 32-bit EXR（日产 5 万+ 高保真分灯光场帧）+ 运行 Track B/D 异构多专家并行合成（6–7 专才模型百万级候选池吞吐）。 |
| **Zone C｜旗舰生成/重打光/DPO 训练集群** | **256–512 × H200 / B200**（全互连 InfiniBand NDR 400Gbps，RDMA RoCEv2） | 全参数微调/持续预训练 20B–32B 商用合规 MM-DiT 基座、训练 `AGM-Relight`（千万级三域光场）、训练 `100+` 商业级 Rolling LoRA Bank + Consistency 分支隔离 LoRA、以及多轮大规模风格锁定 Online/Offline DPO。 |
| **Zone D｜企业级数据湖与高速存储** | **1.5–3 PB 全闪存 NVMe 热层**（Lustre/WekaFS，供训练与 Ray 零瓶颈直读）+ **10–20 PB 分层对象存储**（存 16-bit RAW / 32-bit EXR / WebDataset 不可变快照与 LakeFS 多版本历史） | 支撑千万级原生多分辨率图、深度 EXR、多层语义 Mask 与多版本数据集零拷贝分支回溯；独立 16 节点高可用 Qdrant/Milvus 向量集群承接亿级 4 套正交向量毫秒检索。 |

### 4.2 自有物理采集、3D 资产与高端摄影数据投入（不可被纯网图替代的硬护城河）

| 资产轨道 | 终态目标规模（直接对标并 5–10× 超越 9 篇论文之和） | 为什么必须直接投（不可替代性） |
| :--- | :--- | :--- |
| **1. 自有棚拍物理光场 RAW 锚点库** | **自建/包年合作商业级多灯位自动化摄影棚（类 Light Stage + 精密三脚架滑轨系统）**，直接实拍 **`6,000+` 组开关单灯/OLAT 16-bit RAW 对**（是 `LightLab` 600 对的 **10 倍**），覆盖不同肤色模特、20+ 核心高端服装面料（薄纱/丝绒/漆皮/真丝/金属/羊毛）与硬光/柔光/直闪/侧逆光/色片组合。 | 这是全行业公开数据集里**绝对不存在的物理真值**。通过线性光算术 `60×` 扩增即产生 **36 万+ 绝对物理保真的真实皮肤与面料重打光锚点**，彻底消灭 CG 塑料域漂移。 |
| **2. 3D PBR 虚拟时装影棚资产库** | **`200,000+` 组 Blender Cycles 32-bit EXR 分通道光场渲染**（是 `LightLab` 16K 的 **12.5 倍**），采购/定制 500+ 扫描级 PBR 面料材质球、200+ 高精数字人与真实建筑/影棚 3D 场景，线性扩增至 **700 万+ 光传输训练帧**。 | 攻克复杂投影、多灯交叠、彩色镜面高光与透明材质物理折射，与实拍锚点形成 `IC-Light / LightLab` 验证过的黄金混合域。 |
| **3. 高帧率实拍慢门与微分相机库** | 专拍 **`2,000+` 条 240fps 高帧率时装动态短片**（做真实物理时间积分慢门拖影序列）+ 严选 **`20,000+` 张无损 24mm 高像素全画幅/中画幅原片**（覆盖 `Generative Photography` 焦距/景深/快门/色温四大微分轴的 5× 冗余底库）。 | 赋予模型超越所有通用生图工具的**真物理相机可控性与高级慢门张力**。 |
| **4. 高端摄影原片与黄金 Look 库** | **`150 万–300 万` 张高端摄影原片**（跨 `≥ 500` 个细粒度摄影视觉语汇簇，全部满足跨 Shoot / 跨模特校验）+ **`100+` 套专家逐对精筛的黄金 Look 配对库**（每套 `150–200` 对，共 `1.5 万–2 万` 对超净黄金对，是 `OmniConsistency` 2,600 对的 **6–8 倍**）+ **`50 万+` 条专家三审/双审校准打标金标**。 | 构成 AGM 审美判断与跨主体风格生成的**品味断层领先底座资产**。 |

### 4.3 核心自研/定制模型资产矩阵（全链路闭环所需全部模型）

要直接跑通上述终态打标器与四轨数据工厂，必须同时建齐 **8 个相互咬合的专用模型资产**（全部采用商用可安全落地的开放权重底座微调或自研）：

1. **`AGM-Foundation-MMDiT`（20B–32B 商用合规生成与编辑旗舰基座）**：如基于商用合规 `Qwen-Image` / 自研 MM-DiT 架构，原生支持多长宽比 $\ge 1\text{MP}$、多图集合条件与统一生成/编辑；
2. **`AGM-Relight-Linear`（物理线性光传输重打光与逆中性化引擎）**：专训于千万级三域光场（自有 RAW + PBR + 自然增强），既对客提供物理级精准打光编辑，又对内反向洗平百万真实大片产出 Track B 编辑源图；
3. **`AGM-CameraDiff-Adapter`（连续微分相机控制适配器）**：基于 `Generative Photography` 微分相机编码器，支持焦距、散景、CMOS 快门曝光、开尔文色温与 AGM 方向性慢门拖影的连续无级物理控制；
4. **`AGM-RollingLoRA-Consistency`（100+ 旗舰风格 Rolling LoRA Bank + 条件分支只读因果 Consistency LoRA）**：保证高强度图生图与重绘下 0 风格退化与 100% 人物/服装结构锁死；
5. **`AGM-StyleEnc-PosFree`（无位置多尺度摄影风格编码器）**：在百万级跨 Shoot 摄影风格图谱上对比微调，彻底免疫构图、姿态与人脸泄露；
6. **`AGM-Tagger-8B`（线速全量四层打标与 VIEScore 重要度初筛模型）**：由顶级多模态教师 + 50 万专家金标蒸馏而来，支撑千万级数据日级吞吐与初筛；
7. **`AGM-Judger-27B`（CoT 摄影深度裁判与 DPO 奖励模型）**：经 SFT + GRPO 对齐美院专家三审标准，对 52 项摄影属性、手部 Type A/B 判定、反作弊与 DPO 排序达到美院级排序相关性（目标 Spearman $\rho \ge 0.93$）；
8. **`AGM-AesHead-52`（52 项摄影属性驱动美学头）**：专门辨识“高端可控光学退化 vs 低质 AI 塑料感”的专用美学评估器。

### 4.4 软件基础设施与跨学科梦之队配置（直接建成终态的组织蓝图）

要同时把**物理光学采集、企业级打标 OS、分布式数据工厂与旗舰生成模型**一步拉满，而非沦为松散拼凑的科研脚本，需要以下 6 支高度协同的专职小组（约 **45–65 人核心全职编 + 50–80 人专职审美审片专家池**）：

| 团队小组 | 核心人数与角色构成 | 终态交付责任 |
| :--- | :--- | :--- |
| **1. 视觉艺术指导与摄影审片军团** | **3–5 名**一线时尚杂志/商业广告出身的资深摄影艺术总监（Art Director）+ **50–80 名**美院摄影/视觉传达背景全职审片标注师（直接对标 `Qwen-Image-Bench` 80 人美院标准） | 制定与演进 52 项属性图鉴、维护 10% 隐形黄金探针库、执行 L3 三审盲评与 100+ 旗舰 Look 黄金配对终审、指导自有棚拍物理采集。 |
| **2. 物理拍摄与 3D 图形学（TA/TD）团队** | **6–8 人**：资深商业摄影棚技术指导（Lighting TD）+ Houdini/Blender 物理渲染工程师 + PBR 面料扫描与色彩科学工程师 | 运营自有可控单灯 RAW 采集棚与 240fps 慢门拍摄，构建 20 万组 32-bit EXR 虚拟影棚管线，保证全链路严格线性光与色彩空间正确性。 |
| **3. 生成式视觉与物理光影算法团队** | **12–16 人**：MM-DiT 架构、物理重打光（`IC-Light/LightLab`）、微分相机、Rolling LoRA 解耦、DPO 对齐与多尺度对比表示学习研究员 | 训练和维护上述 8 大核心自研/定制模型矩阵，主导四轨数据配比消融与反作弊对齐闭环。 |
| **4. 多模态评测与蒸馏裁判算法团队** | **6–8 人**：VLM 后训练与 CoT 蒸馏、视觉 Grounding 防幻觉、手部/人体 3D 拓扑与光学退化算法工程师 | 开发维护 12 个 L1 物理探针、持续蒸馏升级 `AGM-Tagger-8B` / `AGM-Judger-27B` / `AGM-AesHead-52`，死守 Golden Probe 回归基准。 |
| **5. 大规模分布式数据工程与 MLOps 团队** | **10–14 人**：Ray/Temporal 分布式计算架构师、LakeFS/Iceberg 数据湖工程师、高性能推理部署（vLLM/TRT-LLM）与 GPU 集群效能工程师 | 按本文档第 2 章十条工程铁律落地 Stage 0–5 全自动化数据工厂、保证日吞吐百万级零静默失败、零评测集泄漏。 |
| **6. 内部 Annotation OS 全栈团队** | **6–8 人**：WebGL/Canvas 高性能审片台前端（支持 16-bit 色彩、光学热力图/景深/4×手部放大镜叠加）、后端工作流与主动学习路由工程师 | 交付完整内部打标审片操作系统（含 Look 任务卡标区工具、四模式审片台与 Dawid-Skene 实时质控监考系统）。 |

---

## 5. 架构总检核清单（发交研发与管理层立项评审用）

在正式启动任何一行生产代码前，研发负责人与业务负责人可逐项对照以下 8 条终态验收红线：

- [ ] **物理防误杀红线**：管线中是否已 100% 剔除通用清晰度/LAION 美学阈值过滤，改由 `OP-02`（方向慢门频谱）+ `OP-04`（景深分离）+ `AGM-AesHead-52` 保护“可控光学退化”？
- [ ] **零幻觉打标红线**：是否强制先跑 L1 确定性物理探针再喂给 L2 VLM，且所有内容实体均过 `OP-06 Grounding`（含低置信 2× 放大复检）与跨层冲突熔断器（`C-01..C-28`）？
- [ ] **跨 Shoot 防抄袭红线**：Track A 是否在向量检索层硬锁定 `shoot_id != target`、`ArcFace < 0.35`、`spatial_DINO < 0.50` 与 De-stylized 纯内容文本？
- [ ] **目标恒真红线**：Track B 逆向平光洗图与 Track D 逆任务反转是否确保了模型学习的核心 Target 尽可能 100% 为真实高审美摄影原片或严格物理线性渲染？
- [ ] **双 Tone-Mapping 线性光红线**：所有光照叠加是否严格执行 32-bit 线性 RGB 空间 + $5\times 10^{-4}$ 分位萤火虫截断 + 显式 `tone_mapping_strategy` 条件位？
- [ ] **蒸馏重要度采样红线**：百万/千万级合成候选是否全量过蒸馏 LMM VIEScore 重要度采样（吸收 `OmniEdit` Table 6 的 6.98 vs 3.30 实证红利）与四类反作弊探针？
- [ ] **风格锁定 DPO 红线**：DPO 挖矿是否严格锁定正负样本风格分差 $\le 0.08$，确保对齐只杀拓扑错与作弊、绝不洗平艺术风格张力？
- [ ] **Blind-Eval 隔离红线**：按 Shoot/身份连通分量锁死的 `blind_heldout_eval` 零交集 Guard 是否已接入 CI 与作业启动前置检查？
