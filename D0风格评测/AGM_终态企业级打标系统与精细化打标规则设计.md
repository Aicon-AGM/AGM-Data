# AGM 终态企业级视觉打标系统与精细化打标规则设计（Final State Blueprint）

> **文档定位**：本设计为 AGM（Aesthetic Generation & Visual Intelligence）视觉数据引擎的**不妥协终态（Uncompromising Final State）架构蓝图**，专门面向工程团队、算法团队与摄影审片团队交付落地。本文档不迁就短期人力约束、不做稀释版 v1 妥协，直接定义完整的企业级内部打标操作系统（**AGM Visual Tagger OS**）与精细化摄影打标规则；**具体业务代码实现转交研发团队按本文档契约编码**。
>
> **实证基础**：深度吸收并融合 9 篇顶会论文的数据处理与评测核心机理——OmniStyle（项目资料库 `D0风格评测/论文/22_OmniStyle.pdf`）、CSGO（项目资料库 `D0风格评测/论文/23_CSGO.pdf`）、StyleShot（项目资料库 `D0风格评测/论文/24_StyleShot.pdf`）、IC-Light（ICLR 2025 Oral）、LightLab（项目资料库 `D0风格评测/论文/25_LightLab.pdf`）、Generative Photography（项目资料库 `D0风格评测/论文/26_GenerativePhotography.pdf`）、OmniConsistency（项目资料库 `D0风格评测/论文/27_OmniConsistency.pdf`）、DreamBench++（项目资料库 `D0风格评测/论文/28_DreamBenchPP.pdf`）、OmniEdit（项目资料库 `D0风格评测/论文/29_OmniEdit.pdf`），并结合 DreamOmni2（项目资料库 `D0风格评测/论文/21_DreamOmni2.pdf`） 精解、Qwen-Image-Bench（项目资料库 `D0风格评测/论文/15_Qwen-Image-Bench.md`）、AGM [摄影审美评分与标注规范](摄影审美评分与标注规范.md)、技术大方向 v2（项目资料库 `技术大方向_v2.md`） 与 11.28 DreamOmni2 探针实测诊断（项目资料库 `日志图/day1128工作日志.md`）。
>
> **配套文档**：端到端六阶段数据工厂、脚本工程写作铁律、高保真模块伪代码与终态全量建设资源账单，见姊妹篇 [AGM_终态数据管线建设指导与脚本工程规范.md](AGM_终态数据管线建设指导与脚本工程规范.md)。

---

## 0. 设计宣言与九篇顶会论文数据处理机理总图谱

### 0.1 为什么绝不做一个“通用 VLM 写 Caption + 简单清晰度过滤”的稀释版系统

AGM 在 技术大方向 v2（项目资料库 `技术大方向_v2.md`） 与 11.28 探针诊断中已经用一线实证暴露了通用视觉管线的三大致命塌方：

1. **把“可控光学退化”误杀成废片**：顶级时装与商业摄影的灵魂（慢门方向性拖影、浅景深散景、逆光透纱、高反差暗部颗粒、故意偏色与胶片色调曲线）在通用清晰度/LAION 美学过滤器眼里全是“低质噪声”。用通用规则洗数据，洗掉的恰恰是 AGM 最昂贵的壁垒。
2. **单 VLM 无约束打标必然制造幻觉与自相矛盾**：11.28 探针实测中，DreamOmni2 的原生改写 VLM 在 `L01–L04` 中连续 4 次把“红色猫眼面具”幻觉成 `red high-heeled shoes`，把冷青绿高调逆光改写成“昏暗赛博红蓝霓虹”，并在 `L04` 黑白风格要求下同时在内容段保留 `red glossy jacket`。没有底层物理探针锚定和跨段逻辑校验的 VLM 打标，本质上是在往训练集注入系统性毒药。
3. **风格、光影、构图与主体结构混作一团**：不做物理光学解耦、不做跨 Shoot 身份隔离、不做内容去风格化（De-stylization），训练出的模型只会“抄参考图的脸、姿势和背景墙”，而无法真正学会跨主体的视觉语法迁移。

### 0.2 九篇顶会论文（+ DreamOmni2 / Qwen-Image-Bench）实证机理映射总表

下表严格区分 `【论文实证】`（来自已验证原文、公式与消融表）与 `【AGM 终态落位】`（直接吸收进 AGM 打标器与数据工厂的具体子系统）：

| 编号与论文 | 核心数据处理 / 过滤 / 评测机理【论文实证】 | 关键量化证据【论文实证】 | AGM 终态落位模块【AGM 终态扩展】 |
| :--- | :--- | :--- | :--- |
| **1. OmniStyle**<br>`arXiv:2505.14028`<br>CVPR 2025 | 6 个异构 SOTA 风格教师并行造 `OmniStyle-1M`，经三支柱 **`OmniFilter`**（内容 `CLIP+DINOv2`、对比微调 `Style30K` 风格编码器、**40 项视觉属性驱动美学头**）6 选 1 筛至 `150K`；训练时对风格参考图做随机裁剪+水平翻转防抄袭（§3.1–3.2, Table 8, Table 11）。 | 三支柱逐步加入使 Style Loss 连续下降：`0.1577 → 0.1434 → 0.1405`；人工 Rank-1 指令风格化达 `86.90%`（Table 9, 11）。 | **L2 属性驱动美学头 `AGM-AesHead`**（扩展至 52 项摄影属性）+ **Stage 2 Track D 多专家融合** + **Stage 3 三维门控骨架**。 |
| **2. CSGO**<br>`arXiv:2408.16766`<br>NeurIPS 2024 | 用 `B-LoRA` 内容/风格解耦造 `IMAGStyle`（210K 三元组）；提出**风格不变内容对齐分 `CAS`**（Eq. 1–2：对 DINOv2 特征做 AdaIN 去均值方差后再算 $L_2$ 距离）；发现内容控制分支需预注入风格嵌入以阻止原图平光泄漏（§3.2–3.3）。 | $\text{CAS}_i = \|\text{Ada}(\phi(C)) - \text{Ada}(\phi(T_i))\|_2$ 剥离色彩/亮度统计量，精准筛选强风格变换下仍保结构的样本。 | **L1 `Ada-DINOv2` 去风格结构探针**（替代脆弱的像素 LPIPS/SSIM，让强色调变换/黑白化不再被误判为结构崩坏）。 |
| **3. StyleShot**<br>`arXiv:2407.01414`<br>2024 | 诊断 LAION-Aesthetics 仅 `7.7%` 具风格且 `43%` 坍缩于单一绘画类；构建跨主题均衡 `StyleGallery`；**训练文本彻底 De-stylize**（剥离所有风格词防捷径）；内容图经 `HED+阈值+膨胀` 防高阶风格泄漏；风格编码器用**非相邻多尺度 Patch（$1/4, 1/8, 1/16$）且丢弃位置编码**（§3.2–3.4）。 | 42 类长尾风格在 LAION 中合计 `<0.6%`，均衡化后大幅消除低阶纹理塌缩与构图照搬。 | **Layer 3 强制 De-stylized 内容词表** + **L1 无位置多尺度 Patch 风格向量** + **Stage 1 跨 Shoot 长尾重平衡**。 |
| **4. IC-Light**<br>ICLR 2025 Oral<br>OpenReview `u1cQYxRI1H` | 施加**一致光传输线性约束（Consistent Light Transport）** $I_{L_1+L_2} = I_{L_1} + I_{L_2}$，锁死物体固有反照率与几何；使用超 `10M` 混合三域数据（真实 Light Stage OLAT + 3D PBR 渲染 + 自然光影增强）。 | 在 SDXL/FLUX 尺度上实现跨物理域光影重打光而不引发“结构引导的随机重绘”。 | **Stage 2 Track B 物理光传输引擎**与 **L1 反照率/光照分离检验**（确保重打光只改光影不篡改面料固有色与人脸结构）。 |
| **5. LightLab**<br>`arXiv:2505.09608`<br>SIGGRAPH 2025 | 极少真实锚点（仅 `600` 组三脚架 RAW 开关灯对，线性 RGB 差分 $i_{\text{change}} = \text{clip}(i_{\text{on}}-i_{\text{off}},0)$ 扩增 `60×` 至 `36K`）+ `16,000` PBR Blender 渲染（截断顶部 $5\times 10^{-4}$ 分位消萤火虫，扩增 `36×` 至 `600K`）；**双 Tone-Mapping（together vs separate）显式条件化**（§3.1–3.3, Table 1）。 | Table 1 证明纯实拍丢精细投影/镜面高光，纯合成致 CG 域漂移，**真实+合成加权混合全指标最优**；双 Tone-mapping 彻底解决调亮主灯反使环境变暗的自动曝光伪影。 | **Layer 1 Tone-Mapping 策略显式标签** + **Stage 0 自有棚拍 RAW 开关灯锚点采集** + **Stage 2 Track B 线性光算术合成**。 |
| **6. Generative Photography**<br>`arXiv:2412.02168`<br>CVPR 2025 Highlight | **升维 + 无序 5 帧微分相机集**（§3.1–3.2, App. 7–9）：绕过“单图孤立 EXIF 无法学相机物理”的困境，在固定场景下连续随机采样色温（2000–10000K 黑体分段公式）、快门（CMOS 泊松/暗电流/读噪模型）、焦距（24–70mm FoV 裁切）、散景（BokehMe 前景锁焦），**训练时 On-the-fly 物理仿真**。 | 每类参数仅需约 `1,000` 张高合格底图即可涌现连续相机物理控制；App. 9 用物理趋势相关系数（Laplacian/SIFT/亮度/均值色）验收。 | **Layer 1 连续物理光学参数 Schema** + **L1 物理趋势验真算子** + **Stage 2 Track C On-the-fly 微分光学仿真**（扩展方向慢门）。 |
| **7. OmniConsistency**<br>`arXiv:2505.18445`<br>2025 | 5,000 GPT-4o 候选对经极严人工淘汰（删性别/年龄/肤色/姿态/构图/风格偏差）浓缩为 `2,600` 超净配对（22 风格，互斥场景）；**两阶段风格-一致性解耦** + **Rolling LoRA Bank（每 50 步切风格 LoRA）** + **条件分支隔离的一致性 LoRA 与只读因果 Mask** + `CTM`（512→1024）（§3.2–3.5）。 | 根治 I2I 训练导致的风格退化，证明“小规模极致纯净人工精筛配对”对解耦结构一致性的杠杆效应远大于百万脏数据。 | **L3 人类专家超净黄金配对工坊** + **Stage 2 Track D Rolling LoRA Bank 架构** + **L3 质控逐项剔除清单**。 |
| **8. DreamBench++**<br>`arXiv:2406.16855`<br>ICLR 2025 | 证明对 MLLM 而言**0–4 绝对整数分**优于成对比较（消除位置偏置与 $O(N^2)$ 成本）；提出两步**自对齐 Meta-Prompting**（先让模型内部总结标准并制定评测计划再打分）；用 SAM 主体面积过滤小主体 + 人工去噪背景（§2.1–2.2, Table 3–4）。 | 概念保留与指令遵循与人一致性达 `83.31% / 98.71%`（比 DINO/CLIP 高 `+32.59% / +37.23%`）；Table 3 证去 `Scoring Criteria` 崩 `-0.227`，硬塞 `Human Prior` 反降 `-0.033`。 | **L2 自对齐 Meta-Prompt 协议**（严禁跳过规则总结、严禁强塞主观先验）+ **L1 SAM2 主体占比过滤**。 |
| **9. OmniEdit**<br>`arXiv:2411.07199`<br>ICLR 2025 | **7 专才模型造多长宽比（7 种比例，$\ge 1\text{MP}$）520 万原对**；用 `GPT-4o` 按 VIEScore（`SC=[成功度,过编辑]` + `PQ=技术伪影/肢体比例`）标 5 万/任务，**蒸馏 8B `InternVL2` 裁判**全量打分并按 `o-score >= 9` 重要度采样至 `1.22M`；**逆任务反转**（去物换源/目标得加物，让真图做 Target）；早期 70% 步掩码 P2P（§3.1–3.3, App. A.1, Table 4, 6）。 | **Table 6 核弹级证据**：去掉重要度采样后，GPT-4o VIEScore 总分从 `6.98` 暴跌至 `3.30`（Gemini 从 `5.78` 暴跌至 `2.25`）！未蒸馏 InternVL2 漏抓肢体畸形，蒸馏后稳定拦截。 | **L2 蒸馏线速裁判 `AGM-Tagger-8B` / `AGM-Judger-27B`** + **Stage 3 重要度权重 $\lambda$** + **Track B/D 真图做 Target 的逆向合成原则**。 |
| **补充基线：DreamOmni2 & Qwen-Image-Bench** | DreamOmni2：跨主题抽象风格多模态融合与 VLM 指令改写；Qwen-Image-Bench：5 L1 → 23 L2 → 56 L3 三级体系、80 位美院标注员盲审三复核、非线性映射 `{0→0, 1→60, 2→100}`、27B CoT 裁判（Spearman $\rho=0.92$）。 | `Q-Judger`（27B CoT）与人类美院专家排序相关性达 `0.92`。 | **L3 专家三审盲评与非线性评分体系** + **防 DreamOmni2 式 VLM 幻觉硬闸门**。 |

---

## 1. AGM 终态精细化数据打标规则（Photographic Taxonomy & Labeling Rules vFinal）

AGM 的打标规则严格坚持 [摄影审美评分与标注规范](摄影审美评分与标注规范.md) 的三大底座原则——**描述（Description）、规范（Specification）、评测（Evaluation）物理分离**，并在终态扩展为 **四层正交打标本体（4-Layer Orthogonal Photographic Ontology）**。任何一张资产进入 AGM 数据湖，都必须同时产出这四层严格解耦、可机读、可回溯证据区域的结构化标签。

```mermaid
flowchart TB
    IMG["原始视觉资产 / 多图 Look 集 / 生成样本"] --> L1["Layer 1: 物理成像与光学退化层 (连续物理量 + 区域证据)"]
    IMG --> L2["Layer 2: 导演决策与编辑语汇层 (构图/置景/姿态/面料光学)"]
    IMG --> L3["Layer 3: 去风格防幻觉内容层 (De-stylized 实体 + BBox 锚定)"]
    IMG --> L4["Layer 4: 解剖/降质一致性与防作弊质检层"]
    L1 --> GATE["跨层硬逻辑一致性熔断校验 (Anti-Contradiction Gate)"]
    L2 --> GATE
    L3 --> GATE
    L4 --> GATE
    GATE -->|"通过"| CANON["Canonical Asset Record vFinal (Iceberg + Vector Store)"]
    GATE -->|"冲突/低置信"| ROUTE["主动学习路由 -> 企业级专家打标工作台 (L3 Workbench)"]
```

### 1.1 Layer 1：物理成像与光学退化层（Physical Imaging & Controlled Degradation Layer）

**核心规则**：绝不允许用模糊的形容词（如“高级感”“电影感”“氛围感”）替代光学事实。每一个光学字段都必须同时具备 **连续物理估测值（L1 CV 探针写入）**、**结构化离散枚举（L2/L3 校验写入）** 与 **画面可见证据锚点（区域 Mask/坐标或证据描述）**。

| 维度代码 | 维度名称 | 连续物理量（L1 自动测定） | 结构化分类枚举（受控词表） | 可控光学退化判据与豁免规则 |
| :--- | :--- | :--- | :--- | :--- |
| `OPT.01` | **焦段与透视压缩** | `focal_equiv_mm`（`14–200mm` 透视估计）、`fov_deg` | `ultra_wide(<24)`, `wide(24-35)`, `standard(35-55)`, `portrait_tele(70-105)`, `compressed_tele(>105)` | 广角近拍产生的四肢透视拉伸记录为 `intentional_perspective`，不得误判为解剖畸形。 |
| `OPT.02` | **景深与散景特性** | `dof_blur_radius_px`、`fg_sharpness_lap`、`bg_sharpness_lap`、`depth_sep_ratio` | `deep_all_focus`, `moderate_dof`, `shallow_bokeh`, `tilt_shift_selective`, `soft_focus_lens` | **豁免规则**：前景焦点锐利而背景高度虚化时，背景模糊分不计入质量扣分；记录焦平面偏移位置（如焦点落在衣领而非双眼时标记 `intentional_off_eye_focus`）。 |
| `OPT.03` | **快门与运动拖影矢量** | `motion_anisotropy_score`（方向梯度频谱各向异性 `0–1`）、`dominant_blur_angle_deg`（`0–180°`）、`blur_length_px` | `frozen_crisp`, `subtle_kinetic_edge`, `directional_shutter_drag`, `panning_subject_sharp`, `long_exposure_ghosting`, `unintentional_defocus` | **核心区分规则**：只有当频谱呈现显著主方向峰（`anisotropy >= 0.45`）或前景实+拖尾轨迹共存时，才标记为 `directional_shutter_drag`（可控慢门美学）；各向同性糊片标记为 `unintentional_defocus`（退化废片）。 |
| `OPT.04` | **主光传输几何与软硬质** | `key_light_azimuth_deg`、`key_light_elevation_deg`、`shadow_edge_gradient`（影边过渡宽度）、`key_to_fill_ratio_ev` | `hard_direct_sun`, `hard_studio_spot`, `hard_on_camera_flash`, `soft_diffused_window`, `soft_overcast_wrap`, `rim_backlight_halo`, `mixed_practical_ambient` | **实证对齐 LightLab/IC-Light**：同时区分“光源类型”与“影边软硬”，并标注是否存在**直闪贴脸平影**（硬边缘紧贴轮廓，区别于侧逆光长投影）。 |
| `OPT.05` | **色温与高光/暗部分离偏色** | `cct_kelvin_est`（`2000K–10000K`）、`highlight_lab_ab`（亮度 top 15% 均值 $a^*, b^*$）、`midtone_lab_ab`、`shadow_lab_ab`（亮度 bottom 15% 均值 $a^*, b^*$）、`chroma_std` | `neutral_balanced`, `monochrome_bw`, `warm_amber_overall`, `cool_cyan_overall`, `split_warm_hl_cool_sh`, `split_cool_hl_warm_sh`, `cross_processed_green_cyan`, `tinted_monochrome` | **防自相矛盾铁律**：当 `chroma_std < 3.5`（Lab 饱和度极低）强制锁定 `monochrome_bw`，自动触发 Layer 3 熔断——禁止内容文本中出现任何未验证的彩色形容词（彻底消灭 11.28 `L04` 黑白图写“红夹克”事故）。 |
| `OPT.06` | **反差曲线与动态范围** | `luma_p02`, `luma_p50`, `luma_p98`、`shadow_crush_ratio`、`highlight_rolloff_slope` | `high_key_airy`, `low_key_chiaroscuro`, `filmic_s_curve`, `lifted_matte_blacks`, `bleached_overexposed_hl`, `flat_neutral_log` | 明确区分“高调过曝高光美学（`bleached_overexposed_hl`）”与“传感器死白截断缺陷”，区分“胶片抬黑（`lifted_matte_blacks`）”与“对比度缺失发灰”。 |
| `OPT.07` | **颗粒、暗部噪点与光学微瑕** | `grain_psd_peak_freq`（高通残差功率谱峰值）、`chroma_vs_luma_noise_ratio`、`halation_red_fringe_score`、`vignette_ev_drop` | `clean_digital_medium_format`, `fine_35mm_luma_grain`, `coarse_pushed_film_grain`, `halation_bloom`, `subtle_lens_flare`, `chromatic_aberration`, `digital_banding_artifact` | **核心区分**：亮度型有机银盐颗粒（`chroma_vs_luma_noise_ratio < 0.25`）为正面摄影特征；彩色条带、JPEG 块效应、AI 塑料光滑肌为负面伪影（`digital_banding_artifact` / `ai_plastic_skin`）。 |
| `OPT.08` | **Tone-Mapping 与曝光策略** | `global_exposure_ev_offset`、`local_contrast_clahe_idx` | `fixed_physical_together`（物理固定曝光）, `scene_auto_separate`（单帧自适应曝光）, `hdr_compressed_editorial` | 直接吸收 **LightLab §3.3**：显式记录图像/序列的曝光映射机制，确保编辑模型学会区分“灯变亮但环境不变”与“相机自动降曝光压暗背景”。 |

### 1.2 Layer 2：导演决策与编辑语汇层（Directorial & Editorial Grammar Layer）

严格把“拍摄光学”与“导演调度/美术指导”分开打标，避免模型将某种构图或姿势绑定死在某种光影风格上：

1. **构图与主体空间关系**
   - `subject_area_ratio`（SAM2 实测面积占比，直接借鉴 `DreamBench++` §2.2 剔除主体过小无效图）；
   - `shot_scale`：`extreme_closeup`, `closeup_portrait`, `medium_bust`, `three_quarter_fashion`, `full_body_lookbook`, `environmental_wide`；
   - `framing_grammar`：`center_monumental`, `rule_of_thirds_asymmetric`, `cropped_head_editorial`, `negative_space_dominant`, `dutch_angle_tension`, `foreground_occlusion_frame`；
   - `camera_elevation`：`worm_eye_low`, `waist_level_fashion`, `eye_level`, `high_angle_overhead`。
2. **人物姿态与编辑情绪语汇**
   - `pose_energy`：`static_sculptural`, `editorial_contraposto`, `mid_stride_kinetic`, `candid_unposed`, `reclining_draped`；
   - `gaze_direction`：`direct_piercing_lens`, `averted_off_frame`, `downcast_introspective`, `eyes_closed_or_obscured`。
3. **置景空间与材质光学交互（AGM 时尚摄影核心差异化字段）**
   - `set_complexity`：`seamless_studio_backdrop`, `architectural_minimal`, `lived_in_interior`, `urban_street_night`, `natural_landscape_raw`；
   - `material_light_interactions`（多选 + Mask 区域）：`backlit_sheer_translucency`（逆光透纱）、`velvet_light_absorption`（丝绒吸光）、`patent_leather_specular`（漆皮强反射）、`metallic_anisotropic_sheen`（金属/亮片各向异性反光）、`wet_skin_micro_specular`（皮肤油光/水光微高光）、`matte_wool_micro_texture`（粗纺毛呢漫反射）。
4. **Look 多图规范卡（Look Specification Card，仅针对多图风格组资产）**
   - 继承 [摄影审美评分与标注规范](摄影审美评分与标注规范.md) §2：每组 Look 需由 **≥3 张跨镜头/跨主体参考图**聚合生成一张规范卡：
     - `invariant_anchors`（至少在 ≥2/3 参考图中稳定复现的光学与调色核心不变量，必须绑定跨图证据区域）；
     - `non_invariant_distractors`（显式列出参考图中**绝不能被当成风格抄走**的干扰项：如单图中的特定红面具、宠物、特定椅子、模特脸部特征、特定服装款式）；
     - `style_cluster_id` & `cross_shoot_verified`（布尔值：是否已验证含 ≥2 个独立 Shoot 与不同模特身份）。

### 1.3 Layer 3：去风格防幻觉内容层（De-stylized Anti-Hallucination Content Layer）

本层吸收 `StyleShot` §3.4（**文本去风格化**）与 11.28 探针血泪教训，是训练生成与编辑模型**不偷懒、不幻觉、不冲突**的命门：

1. **三版本并行文本契约（同一资产必须同时存 3 套受控文本，按训练阶段精准投喂）**：
   - `caption_destylized_pure`（**绝对纯净内容描述**）：**硬性禁止**出现任何光学、打光、色调、胶片、景深、模糊、滤镜、画家/摄影师名字与情绪形容词！只写客观实体、服装剪裁、材质本色（黑白图严禁写颜色词）、动作、空间位置与背景物体。用于风格迁移/多图参考训练，彻底堵死模型从文字走捷径的漏洞。
   - `caption_optical_structured`（**物理光学解耦描述**）：将 Layer 1 的客观光学参数编译为标准化摄影术语短句（不含主观空话），用于 **Structured Optical Dropout** 训练（按概率随机保留 0% / 30% / 70% / 100% 光学词，让模型既听懂精细摄影指令，又能纯靠参考图读懂风格）。
   - `caption_edit_delta`（**最小充分编辑差分指令**，仅针对成对编辑样本）：仅描述源图与目标图之间的物理/光学变化量，严格禁止复述未改变区域（避免 `OmniEdit` 中的过编辑诱因）。
2. **强制视觉实体锚定规则（Visual Entity Grounding Law）**：
   - `caption_destylized_pure` 中提到的**每一个显著前景物体、配饰与服装单品**（如“猫眼面具”“漆皮风衣”“透明雨伞”），都必须附带一个经 L1 开放词表检测器（GroundingDINO-1.5 / Florence-2 + SAM2）验证通过的 `bbox_norm` + `grounding_conf >= 0.55`！
   - 若 VLM 写出了 `red high-heeled shoes`，但 L1 检测器在全图找不到鞋类检测框（`conf < 0.35`），系统**当场判定为幻觉词并强制退回二次局部放大裁切复检或删词**！从根源彻底终结“红面具变高跟鞋”事件。
3. **跨层硬冲突熔断表（100% 确定性规则引擎执行）**：
   - 规则 `C-01`：`OPT.05 == monochrome_bw` 且文本含显式彩色词（如 `red/blue/green/yellow/neon`）$\to$ **阻断入库，剥离颜色词或退回修正**。
   - 规则 `C-02`：L1 `key_light_elevation` 与 `luma_p50` 为高调强亮光（`luma_p50 > 0.65`），而文本含 `dimly-lit / dark noir / moody night` $\to$ **阻断入库，触发 VLM 重审**。
   - 规则 `C-03`：L1 `motion_anisotropy_score >= 0.50`（显著方向慢门），而 `OPT.03` 未标慢门或文本写 `razor sharp frozen` $\to$ **阻断并修正**。
   - 规则 `C-04`：目标图与参考图 `ArcFace_sim >= 0.58` 且并非同人 IP 保持任务 $\to$ **标记为 `identity_leakage_copy`，严禁进入跨主体风格训练集**。

### 1.4 Layer 4：解剖、降质一致性与防作弊质检层（Integrity & Anti-Cheat Layer）

1. **52 项 AGM 摄影视觉属性字典（扩展自 `OmniStyle` Table 8 的 40 项标准视觉属性）**：
   - **完整继承 OmniStyle 40 项原属性**【论文实证】：`composition`, `balance`, `color harmony`, `lighting`, `contrast`, `texture`, `sharpness`, `depth of field`, `simplicity`, `symmetry and patterns`, `framing`, `leading lines`, `rule of thirds`, `perspective`, `emotional impact`, `uniqueness`, `visual storytelling`, `rhythm`, `harmony`, `proportion`, `gradation`, `tonal range`, `vibrance`, `clarity`, `negative space`, `detail`, `mood`, `geometric elements`, `visual hierarchy`, `light quality`, `visual tension`, `focus and depth`, `cultural significance`, `form and shape`, `saturation`, `motion blur`, `point of view (POV)`, `symbolism`, `consistency`, `foreground and background interaction`。
   - **AGM 终态新增 12 项高端时尚摄影专属属性**【AGM 终态扩展】：
     1. `skin_micro_texture_naturalness`（皮肤微纹理自然度，反 AI 磨皮塑料感）
     2. `fabric_drape_and_specular_physics`（织物垂坠与高光物理真实性）
     3. `shadow_contact_and_grounding`（接触阴影与物体落地物理咬合）
     4. `fg_bg_optical_degradation_coherence`（前背景光学降质与颗粒频谱一致性，反“抠图贴纸感”）
     5. `highlight_rolloff_organicness`（高光滚落有机性，反数码死白硬切）
     6. `shadow_color_separation_richness`（暗部色相层次丰富度）
     7. `directional_motion_elegance`（方向性运动拖影美学张力）
     8. `optical_halation_and_flare_authenticity`（真实光学晕光与炫光可信度）
     9. `garment_silhouette_and_seam_integrity`（服装廓形、接缝与结构忠实度）
     10. `hand_and_extremity_topological_integrity`（手部与肢体拓扑正确性）
     11. `editorial_restraint_and_taste`（编辑克制感，反过度堆砌饱和与网感 AI 甜腻）
     12. `brand_dna_visual_resonance`（品牌视觉代码契合度，用于 ToB 专属库）
2. **手部与局部解剖双态判定规程（直接落地 技术大方向 v2（项目资料库 `技术大方向_v2.md`） §3.1）**：
   - **Type A（确定拓扑硬错，一票否决 `0` 分）**：在可辨认状态下出现多指/缺指、关节反折、手掌融化粘连、穿模入衣料、严重左右手互换。
   - **Type B（风格导致的不可辨认，记 `U` 状态，绝不误判为错）**：因画面级慢门拖影、极浅景深焦外、高反差逆光剪影导致手部细节落入光学不可辨认区。判定条件：**该手部局部模糊/曝光程度必须与周边同深度区域的光学退化一致**。若全身清晰锐利唯独手部一团糊，则直接升级为 **Type A 伪装作弊（`local_selective_blur_cheat`）**！
3. **四类显式反作弊标签（Anti-Cheat Flags）**：
   - `cheat_hand_hiding`：与源图或 Prompt 要求相比，刻意把手藏到身后/裁出画外/极端缩手以逃避解剖扣分；
   - `cheat_bg_only_tinting`：只把背景涂成参考图颜色，前景人物仍保留原图平光或未受环境光渗色（通过前景/背景边缘色温与光照方向一致性探针检出）；
   - `cheat_cutout_pasting`：前景锐度/颗粒频谱与背景严重脱节，呈 PS 硬抠图感；
   - `cheat_reference_plagiarism`：风格参考图的构图、人脸、背景物件被直接复刻进目标图（通过 `ArcFace` + `DINOv2-spatial` 局部块匹配检出）。
4. **多级评分量表与非线性映射（融合 `摄影审美评分与标注规范` + `Qwen-Image-Bench` + `DreamBench++`）**：
   - **原子维度合规/质量评分（L3 人工 & 蒸馏裁判通用）**：使用 5 态符号 `{0, 1, 2, U, NA}`：
     - `2`（完全达成/卓越）$\to$ `100` 分；
     - `1`（部分达成/轻微可接受偏差）$\to$ `60` 分；
     - `0`（失败/严重幻觉/拓扑硬错）$\to$ `0` 分；
     - `U`（受控光学退化下不可判定，不计入分母惩罚，但触发降质一致性校验）；
     - `NA`（本任务不适用，不计入分母）。
   - **端到端生成/编辑综合分（参考 `DreamBench++` 0–4 绝对分制 & `OmniEdit` 0–10 VIEScore）**：
     - 离线重要度采样采用 `SC`（`[编辑/风格达成度 0–10, 过度篡改惩罚 0–10]`）与 `PQ`（`技术真实与解剖质量 0–10`）几何综合分 $O = \sqrt{\min(\text{SC}_1, \text{SC}_2) \cdot \text{PQ}}$；
     - 人工基准评测采用 `0–4` 绝对整数锚定分（杜绝成对评测的位置偏置与 $O(N^2)$ 爆炸），仅在盲测终审做随机换边成对胜率（Win-Rate）校验。

---

## 2. 终态企业级内部打标系统（AGM Visual Tagger OS）全栈架构设计

> **给研发团队的交付边界**：本节完整定义企业级打标器的四平面架构、12 个确定性物理探针算子、多 VLM 共识与蒸馏裁判引擎、人类专家协同工作台 UI/UX 及质控数学协议、以及完整数据与 API 契约。代码工程实现交由后端/算法/前端团队按契约分工编码。

### 2.1 系统总架构图（四平面解耦架构）

```mermaid
flowchart TB
    subgraph P1["Plane 1: 资产接入与版本化数据湖 (Lakehouse)"]
        RAW["多源资产流 (自有RAW/摄影大片/PBR渲染/生成图)"] --> INGEST["去重 / SHA-256内容寻址入库"]
        INGEST --> LAKE["LakeFS + Apache Iceberg (不可变元数据表)"]
        INGEST --> OBJ["S3/OSS 分层对象存储 (RAW/16bit EXR/WebP/Mask)"]
    end

    subgraph P2["Plane 2: L1 确定性 CV 与物理光学探针集群 (Zero-Hallucination Ray Workers)"]
        L1A["光学物理组: Lab偏色 / 方向梯度慢门 / 高光曲线 / 颗粒PSD"]
        L1B["几何语义组: SAM2掩码 / DepthAnythingV2 / GroundingDINO / PaddleOCR"]
        L1C["特征与防作弊组: Ada-DINOv2 / 无位置多尺度StyleEnc / ArcFace / RTMW手部"]
    end

    subgraph P3["Plane 3: L2 证据共识与蒸馏多模态大脑 (vLLM / TRT-LLM Serving Cluster)"]
        VLM_ENS["多VLM交叉打标集群 (旗舰闭源+开源多模态共识)"]
        GROUND["Visual Grounding 二次裁切复检器 (消除幻觉)"]
        LOGIC["确定性跨层冲突熔断引擎 (Rule Engine)"]
        DISTILL["蒸馏线速引擎: AGM-Tagger-8B / AGM-Judger-27B / AGM-AesHead"]
    end

    subgraph P4["Plane 4: L3 人类专家协同打标台 (Annotation OS Workbench)"]
        ROUTER["主动学习不确定性路由器 (仅推高分歧/OOD/新Look)"]
        UI["四模式专业Web审片台 (单图/Look任务卡/光学标定/盲测仲裁)"]
        QC["实时质控引擎: 隐形金标题 / 重复题 / Dawid-Skene信誉加权 / 三审仲裁"]
    end

    LAKE --> P2
    P2 -->|"物理事实JSON + Mask + 向量"| P3
    P3 -->|"高置信自动落盘"| LAKE
    P3 -->|"冲突/低置信/抽检"| ROUTER
    ROUTER --> UI
    UI --> QC
    QC -->|"金标回流微调蒸馏模型"| DISTILL
    QC -->|"专家认证入库"| LAKE
```

### 2.2 Plane 2：L1 确定性 CV 与物理光学探针微服务集群（12 大标准算子规格）

L1 集群运行在 Ray 分布式 GPU/CPU 工作池上，**所有算子必须 100% 确定性（同输入同字节输出）、零幻觉、无状态**。先跑完 L1 再跑 L2，让 VLM 在“看到完整物理化验单”的前提下工作，而不是盲猜。

| 算子 ID | 算子名称 | 核心底座算法与物理计算机制 | 强制输出契约（写入 `l1_physics_report`） |
| :--- | :--- | :--- | :--- |
| `OP-01` | `ColorimetrySplitProbe` | sRGB/Linear 逆伽马转 CIE-Lab；按亮度分位数切 `Shadow(0-15%) / Mid(15-85%) / Highlight(85-100%)` 统计均值 $(a^*, b^*)$、全图色度标准差 `chroma_std` 与黑体相关色温 `cct_kelvin_est`。 | `highlight_lab_ab`, `midtone_lab_ab`, `shadow_lab_ab`, `chroma_std`, `is_monochrome_hard`, `cct_kelvin_est` |
| `OP-02` | `DirectionalMotionSpectrumProbe` | 2D FFT 功率谱 + 多方向 Gabor/结构张量梯度分析；计算方向各向异性指标与主运动角，并与全图 Laplacian 锐度图联合区分“有方向慢门 vs 全向失焦”。 | `motion_anisotropy_score`, `dominant_blur_angle_deg`, `blur_length_px`, `motion_class` |
| `OP-03` | `ToneCurveAndGrainProbe` | 亮度直方图 `P02/P10/P50/P90/P98`、死黑/死白截断比；基于 Wavelet/高通残差分离亮度噪声与色度噪声功率谱（区分有机胶片颗粒 vs 数码彩噪/JPEG 块）。 | `luma_percentiles`, `shadow_crush_ratio`, `highlight_clip_ratio`, `grain_psd_peak`, `chroma_luma_noise_ratio`, `halation_score` |
| `OP-04` | `DepthAndBokehAnalyzer` | `Depth Anything v2 (Large)` 输出相对深度图；结合前景/背景 Mask 分别计算高频梯度比与散景模糊等效核半径（对齐 `Generative Photography` App. 7/9）。 | `depth_map_uri`, `fg_bg_depth_sep`, `fg_lap_sharpness`, `bg_lap_sharpness`, `est_bokeh_radius` |
| `OP-05` | `SemanticRegionSegmenter` | `SAM2-Large` + 时尚人体解析（Human Parsing：人脸、皮肤、头发、上装、下装、外套、配饰、手部、纯背景）输出精细多层语义掩码与面积占比。 | `masks_parquet_uri`, `subject_area_ratio`, `part_area_map` |
| `OP-06` | `OpenVocabEntityGrounder` | `GroundingDINO-1.5 / Florence-2` 开放词表定位；专门承接 L2 VLM 输出的所有名词短语做反向检测验证，提供 BBox 与置信度。 | `grounded_entities[{phrase, bbox_norm, conf, mask_iou}]` |
| `OP-07` | `HandAnatomyAndVisibilityProbe` | `RTMW-x` 全身/手部 21 关键点 + `HaMeR/MANO` 3D 手部网格重构置信度；计算每只手的可见度、与周边同深度区域模糊度比值（抓“仅手部局部发糊作弊”）。 | `hands[{bbox, kpt_conf, mano_mesh_err, local_blur_ratio, hand_visibility_state}]` |
| `OP-08` | `AdaDINOv2StructureEncoder` | **直接落地 `CSGO` Eq. 1–2**：提取 `DINOv2-ViT-L/14` 空间 Patch Token 后沿通道执行 AdaIN 去均值/去方差标准化 $\text{Ada}(F) = (F - \mu(F))/\sigma(F)$，导出风格不变结构特征。 | `ada_dinov2_vec`（存入向量库用于计算跨风格结构保真 `CAS`） |
| `OP-09` | `PosFreeMultiScaleStyleEncoder` | **直接落地 `StyleShot` §3.2 + `OmniStyle` §3.1**：将图像切为非相邻多尺度 Patch（$1/4, 1/8, 1/16$），**剥离位置编码**，经对比微调摄影风格编码器池化输出纯风格嵌入。 | `pos_free_style_vec`（存入向量库，专用于跨 Shoot 聚类与风格检索，免疫构图抄袭） |
| `OP-10` | `IdentityAndSceneDedupProbe` | `InsightFace (ArcFace)` 人脸特征向量 + `pHash/SSCD` 版权近似图查重向量 + 背景子图嵌入（用于严格执行同 Shoot / 同脸硬隔离）。 | `face_embeddings[]`, `sscd_copy_vec`, `bg_scene_vec` |
| `OP-11` | `ForegroundBackgroundCoherenceProbe` | 计算前景人物边界带（Mask 膨胀 12px 内外环）的 Lab 色温跳变、主光梯度方向夹角、高频噪点 PSD 差异（专抓 `cheat_bg_only_tinting` 与 `cheat_cutout_pasting`）。 | `boundary_cct_jump`, `fg_bg_light_angle_diff`, `fg_bg_grain_psd_l1`, `cutout_suspicion_score` |
| `OP-12` | `OCRWatermarkAndExifProbe` | `PaddleOCR v4` 检测杂志标题/页码/摄影师水印/Logo 边框 + `ExifTool / LibRaw` 解析真实相机型号、焦距、光圈、快门、ISO、线性 RAW 白平衡系数。 | `ocr_boxes[]`, `has_magazine_typography`, `has_watermark`, `raw_exif_dict` |

### 2.3 Plane 3：L2 证据锚定、防幻觉多模态大脑与蒸馏裁判集群

L2 绝不是把图直接扔给单个 VLM 问“请描述这张图”，而是严格由 **4 个串行闭环组件** 构成：

#### 2.3.1 物理事实注入 + 两步自对齐 Meta-Prompting 协议（吸收 `DreamBench++` §2.1 & Table 3）

* **关键科学纪律**（已由 `DreamBench++` Table 3 消融证实）：
  1. 必须完整包含 `Task Definition + Explicit Scoring Criteria + Range + JSON Output Schema`（删去 `Scoring Criteria` 会导致人机一致率暴跌 `-0.227`）；
  2. 必须启用 **两步自对齐思考（Self-Aligned Internal Thinking）**：第一步让模型结合 L1 物理化验单总结本图的判断约束并列出逐项核查计划，第二步才输出结构化标签与分数；
  3. **严禁塞入主观笼统的 Human Prior 提示**（如“请你像人类一样凭直觉打高分”，实证反而掉点 `-0.033`），一切必须锚定客观视觉证据！

```text
[L2 终态打标器核心 System Meta-Prompt 架构模板（供团队配置化管理）]

<ROLE>
你是 AGM 摄影视觉光学与图像结构审核引擎。你必须严格依据输入图像与 L1 确定性物理化验单输出客观、可验证、零幻觉的 JSON 标注。
</ROLE>

<L1_PHYSICS_FACTS_READONLY>
{注入 OP-01 至 OP-12 的确定性测量结果：is_monochrome_hard, highlight/shadow Lab, motion_anisotropy, depth_sep, hands_status, ocr_boxes}
</L1_PHYSICS_FACTS_READONLY>

<HARD_CONSTRAINTS>
1. 内容描述段 (caption_destylized_pure) 严禁出现任何打光、色调、滤镜、景深、模糊、年代、摄影师或情绪词汇；若 is_monochrome_hard=true，严禁出现任何颜色形容词。
2. 每一个描述出的显著实体/配饰必须填写大致空间方位 (region_hint) 供 L1 Grounder 复检；绝不允许猜测画面外或被遮挡不可见的部位（如被裁掉的鞋子）。
3. 光学退化判定必须与 L1 物理化验单一致；若视觉判断与 L1 化验单冲突，必须在 conflict_flags 中显式声明理由，禁止静默覆盖。
</HARD_CONSTRAINTS>

<STEP_1_SELF_ALIGNED_PLAN>
在输出最终 JSON 前，先在 <thinking> 块内完成：
(a) 复核 L1 物理化验单中的硬约束（单色/慢门/高光/手部可见性）；
(b) 逐区域扫描前景主体、服装材质光学、配饰、手部、背景置景，列出确定可见的证据清单；
(c) 逐项核对是否存在“脑补不可见物体”或“把风格词混入内容段”的风险。
</STEP_1_SELF_ALIGNED_PLAN>

<STEP_2_OUTPUT_CONTRACT>
严格按 Canonical Asset Schema vFinal 输出单一合法 JSON，所有评分项遵循 {0, 1, 2, U, NA} 并附带 15 字以内的可见证据短语。
</STEP_2_OUTPUT_CONTRACT>
```

#### 2.3.2 多模型交叉共识与 Visual Grounding 二次裁切复检（Anti-Hallucination Loop）

对于核心训练池与新建 Look 池，L2 执行 **异构双模型共识 + 局部放大仲裁**：

1. **双源独立打标**：同一资产并行调用两套异构视觉大脑（例如旗舰多模态模型 A + 开源 72B 视觉模型 B，或自研蒸馏 `AGM-Judger-27B`），独立输出 Layer 1–4 JSON。
2. **实体反向 Grounding 核查**：抽取两套输出中的全部实体名词短语送入 `OP-06 (OpenVocabEntityGrounder)`。
   - 若 `conf >= 0.60`：实体确认通过，绑定精确 `bbox_norm`；
   - 若 `0.30 <= conf < 0.60`：**触发自动裁切放大二次复检（Zoom-In Crop Re-Verification）**，把候选区域放大 2× 连同原图缩略图送回 VLM 做二选一确认；
   - 若 `conf < 0.30` 且另一模型未提及：**直接判定为幻觉词并物理剔除**，同时记录 `hallucination_rejected_tokens` 供后续迭代微调打标模型。
3. **跨层确定性冲突熔断器（Rule Engine）**：执行 §1.3 定义的 `C-01` 至 `C-04` 及扩展的 28 条确定性逻辑规则（例如：单色硬锁、亮度/暗调矛盾、慢门频谱矛盾、前景/背景抠图跳变、手部局部糊作弊）。任何规则触犯即把该样本状态标为 `NEEDS_EXPERT_REVIEW`，绝不放行进干净训练池。

#### 2.3.3 蒸馏线速打标模型与属性美学头（百万/千万级吞吐的核心引擎）

直接调用闭源旗舰 API 标千万级候选池成本过高且吞吐受限，因此终态架构直接吸收 **`OmniEdit` §3.3** + **`OmniStyle` §3.1** + **`Qwen-Image-Bench` Q-Judger**，构建三驾自有离线模型马车：

1. **`AGM-Tagger-8B`（线速全量打标与重要度初筛引擎）**：
   - 训练数据：由旗舰多模态教师 + 人类专家金标库（覆盖每类任务 ≥50K–100K 含完整 CoT 推理链与 L1 物理事实的黄金记录）SFT 蒸馏而来（基座采用商用合规 `Qwen2.5-VL / InternVL` 8B 级架构）；
   - 职责：在私有集群内以每秒数百张的高吞吐，完成千万级候选池的全量 Layer 1–4 预打标及 VIEScore 重要度初筛（彻底弥补原版 8B 模型抓不住肢体比例畸形与半成品编辑的短板，实证见 `OmniEdit` §3.3）。
2. **`AGM-Judger-27B`（CoT 深度裁判与 DPO 偏好打分引擎）**：
   - 参考 `Qwen-Image-Bench` `Q-Judger`（27B CoT，与美院人工 Spearman $\rho=0.92$），结合 `DreamBench++` 0–4 绝对分协议与 AGM 52 项摄影属性，用人类美院专家三审金标做 SFT + RL（GRPO）对齐；
   - 职责：对通过初筛的百万级精炼池执行高精度打分、反作弊判决与 Hard-Negative DPO 偏好排序。
3. **`AGM-AesHead`（52 项属性驱动摄影美学头）**：
   - 直接升级 `OmniStyle` Fig. 11：用 `AGM-Tagger-8B` 生成 52 项摄影属性的结构化文本，将其文本特征与高分辨率视觉编码器特征拼接，在 `AVA + BAID + AGM 内部美院摄影审片金标（含可控退化正样本！）` 上联合训练 MLP 美学头；
   - 关键突破：因为训练集中显式加入了“高审美慢门/高反差颗粒/浅景深”高分正样本与“廉价高锐度网感 AI 塑料图”低分负样本，`AGM-AesHead` 彻底纠正通用美学模型“偏爱高饱和高锐度糖水片”的审美畸变！

### 2.4 Plane 4：L3 企业级人类专家协同打标台（Annotation OS Workbench）

终态的人类标注台不是外包拉框工具，而是专为**美院摄影编辑、艺术指导与品牌视觉总监**打造的 **Enterprise Visual Review OS**。

#### 2.4.1 四大专属专业工作模式（UI/UX 设计规范）

1. **模式 A｜单图独立审美与物理校准模式（Isolated Aesthetic & Physics Mode）**
   - 强制先独立展示单图（隐藏任何来源模型、Prompt、其他参考图），防止锚定偏置；
   - 侧边栏提供“光学透视镜”叠加开关：一键叠加 L1 生成的 **高光/暗部偏色热力图、Depth 景深图、手部局部 4× 放大镜、方向慢门 FFT 频谱预览、以及边缘降质差频高亮**；
   - 专家仅需对 L2 自动预填的异常/低置信字段执行“确认 / 一键纠偏 / 标区举证”，平均单图复核耗时压缩至 25–40 秒。
2. **模式 B｜Look 多图任务卡共性提炼模式（Look Specification Card Studio）**
   - 同屏展示 3–8 张同集群跨 Shoot 参考图，支持专家用色标画笔在至少 2 张图上直接圈出“稳定光学不变量证据区”（如高光滚落处、逆光发丝透射区、暗部偏青区），并用红叉标出“禁止学习干扰项”（如特定红面具、模特特定发型）；
   - 自动导出标准化 `Look Spec Card JSON`，直接供内部 Look 资产库与评测基准使用。
3. **模式 C｜盲测成对/多图仲裁模式（Blind Arena & DPO Adjudicator）**
   - 严格双盲：隐藏模型版本号与参数，每轮随机左右换边（Swap-Order Randomization）；
   - 强制分步锁死打分（参考 [摄影审美评分与标注规范](摄影审美评分与标注规范.md) §4）：先独立打各维度 `0/1/2/U/NA`，再给总胜负与核心决定因素标签（例如“胜因：边缘降质更一致且无藏手”），防止“一眼好看就全给满分”的晕轮效应。
4. **模式 D｜超净黄金配对精筛工坊（OmniConsistency-Grade Curated Pair Studio）**
   - 借鉴 `OmniConsistency` §3.5 的严苛精筛流：专门针对核心 Style/Relight LoRA 训练集做 6 项硬性逐一排雷勾选（性别年龄一致、肤色不漂移、姿态与手部拓扑无损、构图布局不坍塌、目标风格完全到位、无原图灯光残影），任何一项打红灯即整对淘汰。

#### 2.4.2 主动学习路由与防漂移质控数学协议（Anti-Drift QA Engine）

1. **四维主动学习路由策略（不浪费 1 分钟专家工时在简单样本上）**：
   - 自动路由至 L3 工作台的仅限以下 4 类资产：① 双 VLM 交叉共识在关键维度分歧 $\ge 1$ 档；② 触发跨层逻辑冲突熔断器（`C-01..C-28`）；③ 距离现有聚类中心余弦距离大于阈值的新长尾风格 / 新 Look 组；④ 5% 随机分层质控抽检（监控自动系统整体漂移）。
2. **标注员防漂移实时监考机制**：
   - **10% 隐形黄金探针题（Honey-Pot Gold Items）**：在专家任务流中无缝混入已由首席艺术总监定标的隐形题，实时追踪个体准确率；
   - **5% 同图延迟重复题 & 随机换边题**：检验单人前后自一致性（Intra-Annotator Consistency）与左右位置偏好；
   - **Dawid-Skene 信誉加权 + 三人盲评仲裁（Triple-Review）**：核心金标集与 DPO 基准强制 3 人独立盲标，按 Dawid-Skene 算法动态估算每位专家的混淆矩阵权重；当任务级 Fleiss' $\kappa < 0.72$ 时自动触发仲裁池，由 L4 资深艺术总监一锤定音并自动更新《边界案例图鉴》推送给全员校准。
   - **动态熔断降级**：标注员连续 2 轮黄金探针准确率 $< 85\%$ 或重复题自一致率 $< 80\%$，系统自动暂停其生产池派单，强制转入 15 分钟校准微课复训通过后解锁。

---

## 3. 核心数据契约、存储拓扑与内部 API 规范（研发直接落地契约）

### 3.1 Canonical Asset Record vFinal（核心打标 JSON / Parquet Schema）

所有进入数据湖的资产必须通过以下强类型 Schema（研发团队使用 Pydantic v2 + Apache Avro/Iceberg 同步定义，禁止弱类型自由 JSON 落盘）：

```json
{
  "schema_version": "agm.asset.v2.0",
  "asset_id": "sha256:9f86d081884c7d659a2feaa0c55ad015...",
  "lineage": {
    "source_type": "real_editorial_shoot",
    "shoot_id": "shoot_novembre_ss26_004",
    "photographer_id": "anon_ph_0812",
    "model_identity_cluster_id": "id_cluster_00942",
    "parent_asset_ids": [],
    "synthesis_track": "none_real_target",
    "pipeline_git_sha": "a1b2c3d4",
    "created_at_utc": "2026-12-01T10:30:00Z"
  },
  "data_hygiene": {
    "has_magazine_typography": false,
    "has_watermark": false,
    "split_lock": "train"
  },
  "media_meta": {
    "uri_original": "s3://agm-assets-global/raw/9f/86/9f86d081.png",
    "uri_masks_parquet": "s3://agm-assets-global/masks/9f/86/9f86d081.parquet",
    "uri_depth_exr": "s3://agm-assets-global/depth/9f/86/9f86d081.exr",
    "width": 2048,
    "height": 2730,
    "aspect_bucket": "3:4",
    "megapixels": 5.59,
    "color_space": "sRGB_IEC61966",
    "exif_raw": { "camera": "Hasselblad X2D", "focal_mm": 55.0, "aperture_f": 2.8, "shutter_s": 0.0667, "iso": 800 }
  },
  "layer1_optical_physics": {
    "focal_equiv_mm": 55.0,
    "focal_bucket": "standard(35-55)",
    "dof_bucket": "shallow_bokeh",
    "fg_bg_depth_sep": 0.78,
    "est_bokeh_radius_px": 14.2,
    "motion_anisotropy_score": 0.68,
    "dominant_blur_angle_deg": 12.5,
    "motion_class": "directional_shutter_drag",
    "key_light_azimuth_deg": 145.0,
    "key_light_elevation_deg": 22.0,
    "light_quality": "rim_backlight_halo",
    "key_to_fill_ratio_ev": 3.4,
    "cct_kelvin_est": 3400,
    "color_grading_class": "split_warm_hl_cool_sh",
    "is_monochrome_hard": false,
    "highlight_lab_ab": [14.2, 26.8],
    "midtone_lab_ab": [6.1, 12.4],
    "shadow_lab_ab": [-4.8, -9.2],
    "chroma_std": 21.6,
    "tone_curve_class": "filmic_s_curve",
    "luma_percentiles": { "p02": 0.03, "p50": 0.41, "p98": 0.94 },
    "grain_class": "fine_35mm_luma_grain",
    "chroma_luma_noise_ratio": 0.14,
    "halation_score": 0.42,
    "tone_mapping_strategy": "fixed_physical_together",
    "controlled_degradation_exemptions": ["directional_shutter_drag", "shallow_bokeh"]
  },
  "layer2_directorial": {
    "subject_area_ratio": 0.46,
    "shot_scale": "three_quarter_fashion",
    "framing_grammar": ["rule_of_thirds_asymmetric", "negative_space_dominant"],
    "camera_elevation": "waist_level_fashion",
    "pose_energy": "mid_stride_kinetic",
    "gaze_direction": "averted_off_frame",
    "set_complexity": "architectural_minimal",
    "material_light_interactions": [
      { "tag": "backlit_sheer_translucency", "region_bbox_norm": [0.31, 0.28, 0.64, 0.72] }
    ],
    "look_spec_card_id": "look_warm_gold_shutter_v3"
  },
  "layer3_content_grounded": {
    "caption_destylized_pure": "A woman walking from left to right across a minimalist concrete corridor, wearing a semi-sheer long-sleeved draped gown and dark trousers, head turned slightly toward the right frame edge.",
    "caption_optical_structured": "Shot on 55mm with shallow depth of field and directional horizontal shutter drag; strong warm-amber rim backlighting from rear-right creating sheer fabric translucency and subtle halation, with cool slate shadows and fine 35mm luminance grain.",
    "grounded_entities": [
      { "phrase": "woman", "bbox_norm": [0.24, 0.08, 0.71, 0.96], "conf": 0.94, "verified_by": "op06_grounder" },
      { "phrase": "semi-sheer long-sleeved draped gown", "bbox_norm": [0.28, 0.24, 0.68, 0.78], "conf": 0.86, "verified_by": "op06_grounder" },
      { "phrase": "concrete corridor", "bbox_norm": [0.0, 0.0, 1.0, 1.0], "conf": 0.79, "verified_by": "op06_grounder" }
    ],
    "hallucination_rejected_tokens": [],
    "cross_layer_conflict_flags": []
  },
  "layer4_integrity_and_scores": {
    "hand_assessment": [
      { "hand_idx": 0, "bbox_norm": [0.58, 0.52, 0.65, 0.61], "state": "U", "reason": "consistent_directional_shutter_drag", "local_blur_ratio": 1.04 }
    ],
    "anti_cheat_flags": {
      "cheat_hand_hiding": false,
      "cheat_bg_only_tinting": false,
      "cheat_cutout_pasting": false,
      "cheat_reference_plagiarism": false
    },
    "aesthetic_52attr_score": 8.92,
    "judger_27b_pq_score": 9.4,
    "importance_weight_lambda": 1.0,
    "review_provenance": {
      "tier": "expert_triple_verified",
      "fleiss_kappa": 0.89,
      "adjudicator_id": "art_dir_03",
      "reviewed_at_utc": "2026-12-01T14:15:00Z"
    }
  },
  "vector_refs": {
    "ada_dinov2_id": "qdrant://agm_struct/9f86d081",
    "pos_free_style_id": "qdrant://agm_style/9f86d081",
    "face_identity_ids": ["qdrant://agm_face/9f86d081_f0"]
  }
}
```

### 3.2 企业存储拓扑与核心服务 API 契约

| 组件层级 | 选型标准（终态企业级） | 核心职责与 SLO 指标 |
| :--- | :--- | :--- |
| **不可变对象与版本层** | 对象存储（S3/OSS 分层）+ **LakeFS** | Git 式数据分支/Tag/零拷贝快照；任何一次打标升级或过滤阈值调整都产生独立 Commit，100% 可回滚。 |
| **结构化表与元数据湖** | **Apache Iceberg** + DuckDB/Trino 查询层 | 支持亿级 `Canonical Asset Record` 的 ACID 事务更新、时间旅行（Time-Travel）与按 `shoot_id / style_cluster_id` 分区剪枝。 |
| **多模态向量检索引擎** | **Qdrant / Milvus 分布式集群**（分 Collection） | 独立维护 `agm_style`（无位置风格向量）、`agm_struct`（`Ada-DINOv2`）、`agm_face`（ArcFace 身份排斥）、`agm_scene`（场景去重），P99 召回延迟 `< 30ms`。 |
| **工作流与任务编排** | **Temporal**（状态机事务）+ **Ray**（异构 GPU 计算） | Temporal 保证每张图 L1 $\to$ L2 $\to$ 冲突校验 $\to$ L3 人工审核的长周期状态机不丢单；Ray 弹性调度 L1 物理探针与 vLLM 推理。 |
| **内部核心服务接口** | gRPC（批处理内部通信）+ REST/OpenAPI（内部工作台网关） | 核心端点：`POST /v2/assets/ingest`、`POST /v2/tagger/run-l1-l2`、`POST /v2/looks/compile-spec-card`、`GET /v2/workbench/next-task`、`POST /v2/workbench/submit-verdict`、`POST /v2/datasets/compile-snapshot`。 |

> **关键设计收口**：这套内部打标系统将“视觉审美”从玄学转化成了 **物理可测（L1）$\to$ 证据可验（L2 Grounding + 冲突熔断）$\to$ 专家可裁（L3 盲审 + Dawid-Skene）** 的确定性工业资产。下一步，这些高质量结构化资产如何进入六阶段终态数据工厂、合成出“Target Real, Condition Synthetic”的四轨超净训练流，详见配套文档 [AGM_终态数据管线建设指导与脚本工程规范.md](AGM_终态数据管线建设指导与脚本工程规范.md)。
