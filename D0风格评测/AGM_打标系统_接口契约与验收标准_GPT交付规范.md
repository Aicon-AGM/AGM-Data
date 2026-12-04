# AGM 视觉打标系统：接口契约与验收标准（GPT 开发交付规范）

> **文档定位**：本文档是 [AGM_终态企业级打标系统与精细化打标规则设计.md](AGM_终态企业级打标系统与精细化打标规则设计.md) 的**强制执行接口契约（Interface Contract）与可机测验收标准（Acceptance Criteria）**，专门用于将打标系统交由 **GPT / 工程研发团队** 实现与逐项验收。
>
> **使用铁律**：任何代码提交必须同时满足本文档定义的 **字段名/类型/坐标/HTTP 协议** 与 **7 道自动化验收关卡**；禁止擅自简化模型算子、禁止用 Mock/随机值冒充真实物理计算、禁止擅自增减已锁死字段。

---

## 0. 全局开发红线与通用约定（交 GPT 前先锁死）

### 0.1 范围与反造假红线
1. **严格范围**：仅实现内部打标系统的四个平面（Plane 1 数据湖与对象存储、Plane 2 L1 物理探针集群、Plane 3 L2 多模态打标与规则熔断引擎、Plane 4 L3 专家审片台前后端）。**严禁实现任何多租户（`tenant_id`）、商业版权/授权分层（`license_tier`）、RBAC 复杂权限树或审计合规模块**。
2. **零造假政策（Zero-Stub Policy）**：生产代码路径严禁出现 `TODO`、`pass`、`NotImplementedError`、`random.uniform` 伪造物理数值、或用 Mock 返回替代真实 `OP-01..OP-12` / Grounding / 规则校验 / Dawid-Skene 计算。测试用的 Mock 仅允许存在于 `tests/unit/` 目录。
3. **冷启动与终态无缝切换**：L2 多模态推理层必须通过统一 OpenAI 兼容接口（`/v1/chat/completions`）调用 vLLM/SGLang，通过配置项同时支持：
   - **`cold_start_single` 模式**（冷启动默认对接 **`Qwen3.5-9B`**，启用 2-Call 拆分策略与思考模式按需开关）；
   - **`final_consensus` / `distilled_fast` 模式**（终态对接 `AGM-Tagger-8B` / `AGM-Judger-27B` / 72B 双模型共识）。
   切换模式只改 YAML 配置，**零改业务代码**。

### 0.2 全局数据格式与坐标系铁律（全栈一字不差统一）
* **唯一主键 `asset_id`**：固定格式 `sha256:<原始图像文件字节的64位小写十六进制>`，禁止使用自增整数或 UUID 作为资产主键。
* **归一化边界框 `bbox_norm`**：L1、L2、L3、前端画布全链路强制统一为 **`[x1, y1, x2, y2]`**（左上角到右下角，4 个 `float32`，严格满足 `0.0 <= x1 < x2 <= 1.0` 且 `0.0 <= y1 < y2 <= 1.0`）。**严禁任何模块输出 `[x, y, w, h]` 或绝对像素坐标**。
* **色彩空间管理**：任何涉及亮度分位、Lab 偏色、色温估计或高通颗粒分析的运算，必须先将 sRGB 图像经精确 `IEC 61966-2-1` 逆伽马（EOTF）转为 `float32` 线性 RGB，再转 `CIE-Lab (D65)`。
* **资产处理状态机（严格枚举）**：
  `INGESTED` $\to$ `L1_RUNNING` $\to$ `L1_DONE` $\to$ `L2_RUNNING` $\to$ `RULE_CHECKED` $\to$ `AUTO_VERIFIED` | `NEEDS_EXPERT_REVIEW` $\to$ `EXPERT_LOCKED` | `REJECTED` | `FAILED_DLQ`。
* **统一错误响应结构**（所有 REST 4xx/5xx 必须遵守）：
  ```json
  {
    "error_code": "ERR_TASK_LOCK_CONFLICT",
    "message": "Human-readable diagnosis",
    "request_id": "req_01j9x...",
    "details": {}
  }
  ```
  标准错误码注册表：`ERR_INVALID_IMAGE`、`ERR_SCHEMA_VALIDATION`、`ERR_L1_TIMEOUT`、`ERR_L2_PARSE_FAIL`、`ERR_RULE_CONFLICT_UNRESOLVED`、`ERR_TASK_LOCK_CONFLICT`、`ERR_CALIBRATION_REQUIRED`、`ERR_BLIND_SPLIT_LEAK`、`ERR_INSUFFICIENT_LOOK_REFS`。

---

## 1. 四大核心系统接口契约（精确到字段与协议）

### 1.1 接口边界 A：Plane 2（L1 12 大确定性探针统一算子接口）

所有 L1 算子必须继承统一抽象基类，以独立 Ray Actor / 子进程形式隔离运行（禁止把多个重型视觉模型塞进同一 Python 进程共享显存）：

```python
# 统一算子输入/输出契约（Pydantic v2 强类型定义）
class L1OperatorInput(BaseModel):
    asset_id: str                       # "sha256:..."
    image_uri: str                      # "s3://agm-assets/raw/..."
    upstream_artifacts: dict[str, str]  # 可选：上游算子已落盘的 depth_exr / masks_parquet URI
    runtime_seed: int                   # 确定性种子，由 sha256(asset_id) 派生

class L1OperatorOutput(BaseModel):
    operator_id: str                    # "OP-01" .. "OP-12"
    operator_version: str               # 语义版本 + 权重哈希
    elapsed_ms: int
    payload: dict[str, Any]             # 严格匹配下表各算子的强类型 Pydantic 子模型
    artifact_uris: dict[str, str]       # 落盘的 EXR / Parquet / WebP 叠层文件 URI
```

#### `OP-01` 至 `OP-12` 精确输入/输出字段与工程边界锁死表

| 算子 ID | 类名与底座实现 | 依赖上游 | 强制输出字段（精确命名与类型） | 资源与硬超时 |
| :--- | :--- | :--- | :--- | :--- |
| `OP-01` | `ColorimetrySplitProbe`<br>NumPy/OpenCV 精确 EOTF + CIE-Lab(D65) | 无 | `highlight_lab_ab: [float, float]`、`midtone_lab_ab: [float, float]`、`shadow_lab_ab: [float, float]`、`chroma_std: float`、`chroma_p95: float`、`is_monochrome_hard: bool`、`cct_kelvin_est: float`（范围 `1800–12000`）；另输出 `lab_heatmap_webp` 叠层图 | CPU 2 核<br>`<= 1.5s` |
| `OP-02` | `DirectionalMotionSpectrumProbe`<br>Hann 窗 2D FFT 径向角积分 + Laplacian 方差 | 无 | `motion_anisotropy_score: float`（`[0,1]`）、`dominant_blur_angle_deg: float`（`[0,180)`）、`blur_length_px: float`、`global_lap_var: float`、`motion_class: Literal["frozen_crisp","subtle_kinetic_edge","directional_shutter_drag","panning_subject_sharp","long_exposure_ghosting","unintentional_defocus"]`；另输出 `fft_preview_webp` | CPU 2 核<br>`<= 2.0s` |
| `OP-03` | `ToneCurveAndGrainProbe`<br>线性亮度直方图 + 小波/高通残差亮色噪分离 | 无 | `luma_percentiles: {p02,p10,p50,p90,p98}`（均 `[0,1]`）、`shadow_crush_ratio: float`、`highlight_clip_ratio: float`、`grain_psd_peak: float`、`chroma_luma_noise_ratio: float`、`halation_score: float` | CPU 2 核<br>`<= 1.5s` |
| `OP-04` | `DepthAndBokehAnalyzer`<br>`Depth Anything v2 (Large)` | `OP-05`（前景/背景 Mask） | `depth_map_uri: str`（32-bit `.exr`）、`depth_preview_webp: str`、`fg_bg_depth_sep: float`、`fg_lap_sharpness: float`、`bg_lap_sharpness: float`、`est_bokeh_radius_px: float` | GPU `<= 6GB`<br>`<= 4.0s` |
| `OP-05` | `SemanticRegionSegmenter`<br>`SAM2-Large` + 时尚人体解析（SCHP/SegFormer-Fashion） | 无 | `masks_parquet_uri: str`（RLE 编码多层掩码：`fg, bg, face, skin, hair, upper, lower, outer, accessory, hands`）、`subject_area_ratio: float`（`[0,1]`）、`part_area_map: dict[str, float]` | GPU `<= 10GB`<br>`<= 5.0s` |
| `OP-06` | `OpenVocabEntityGrounder`<br>`GroundingDINO-1.5` 或 `Florence-2-Large` | L2 候选实体短语列表 | 独立按需 RPC：`detect(image_uri, phrases: list[str]) -> list[{phrase: str, bbox_norm: [f,f,f,f], conf: float, mask_iou: float}]` | GPU `<= 8GB`<br>`<= 3.0s` |
| `OP-07` | `HandAnatomyAndVisibilityProbe`<br>`RTMW-x`（21 手部关键点）+ `HaMeR/MANO`（可配置轻重模式） | `OP-04`（深度图）+ `OP-05` | `hands: list[{hand_idx: int, bbox_norm: [f,f,f,f], kpt_conf: float, mano_mesh_err: float, local_blur_ratio: float, hand_visibility_state: Literal["0_TYPE_A_TOPOLOGY_ERROR","0_CHEAT_SELECTIVE_HAND_BLUR","U_CONTROLLED_OPTICAL_DEGRADATION","2_READABLE_ANATOMY_OK"]}]` | GPU `<= 8GB`<br>`<= 4.0s` |
| `OP-08` | `AdaDINOv2StructureEncoder`<br>`DINOv2-ViT-L/14` + 通道 AdaIN 去均值方差 | 无 | `ada_dinov2_vec: list[float]`（固定维度 `1024`，L2 归一化）+ `spatial_dino_vec: list[float]`（用于构图抄袭检测） | GPU `<= 6GB`<br>`<= 2.0s` |
| `OP-09` | `PosFreeMultiScaleStyleEncoder`<br>**可插拔 `StyleEncoderBackend`**：非相邻 $1/4,1/8,1/16$ Patch 且丢弃位置编码（冷启动挂开源 `CSD / StyleShot / DINO-Patch`，终态切自研权重） | 无 | `pos_free_style_vec: list[float]`（固定维度 `768` 或 `1024`，L2 归一化，写入 `backend_version` 标识） | GPU `<= 6GB`<br>`<= 2.5s` |
| `OP-10` | `IdentityAndSceneDedupProbe`<br>`InsightFace (ArcFace-R100)` + `SSCD` + 背景编码 | `OP-05`（背景 Mask） | `face_embeddings: list[{bbox_norm: [f,f,f,f], vec: list[float]}]`（512 维）、`sscd_copy_vec: list[float]`（512 维）、`bg_scene_vec: list[float]`（768 维） | GPU `<= 6GB`<br>`<= 2.5s` |
| `OP-11` | `ForegroundBackgroundCoherenceProbe`<br>前景 Mask 膨胀 12px 内外环 Lab 色温/颗粒 PSD/光照梯度差 | `OP-05` | `boundary_cct_jump: float`、`fg_bg_light_angle_diff: float`、`fg_bg_grain_psd_l1: float`、`cutout_suspicion_score: float`（`[0,1]`）；另输出 `boundary_diff_webp` | CPU 2 核<br>`<= 1.5s` |
| `OP-12` | `OCRWatermarkAndExifProbe`<br>`PaddleOCR v4` + `ExifTool / LibRaw` | 无 | `ocr_boxes: list[{text: str, bbox_norm: [f,f,f,f], conf: float}]`、`has_magazine_typography: bool`、`has_watermark: bool`、`raw_exif_dict: dict[str, Any]` | CPU/GPU `<= 4GB`<br>`<= 2.5s` |

#### Qdrant 向量库 4 大 Collection 精确建表契约

| Collection 名称 | 对应算子 | 向量维度与距离度量 | 强制建立索引的 Payload 字段 |
| :--- | :--- | :--- | :--- |
| `agm_style` | `OP-09` | `768`（或 `1024`，随 `backend_version` 锁定） / `Cosine` | `asset_id`, `shoot_id`, `model_identity_cluster_id`, `split_lock`, `style_cluster_id` |
| `agm_struct` | `OP-08` | `1024` / `Euclidean`（用于算 `CAS` $L_2$） | `asset_id`, `shoot_id`, `split_lock` |
| `agm_face` | `OP-10` | `512` / `Cosine`（用于跨 Shoot 人脸硬排斥） | `asset_id`, `face_idx`, `shoot_id`, `model_identity_cluster_id`, `split_lock` |
| `agm_scene` | `OP-10` | `768` / `Cosine`（背景查重）+ `512` `sscd` 命名向量 | `asset_id`, `shoot_id`, `split_lock` |

---

### 1.2 接口边界 B：Plane 3（L2 多模态适配层 + Grounding 复检 + 规则熔断接口）

#### 1) 模型无关推理适配器协议（支持冷启动 `Qwen3.5-9B` 与终态平滑切换）
```python
class VLMRequest(BaseModel):
    model_profile: Literal["cold_start_qwen35_9b", "tagger_8b_distilled", "judger_27b_cot", "consensus_72b"]
    image_uris: list[str]               # 支持单图或 3-8 张 Look 多图
    system_prompt: str                  # 从 configs/prompts/<id>.yaml 加载，严禁硬编码
    user_payload: dict[str, Any]        # 注入 L1 只读物理化验单
    enable_thinking: bool = False       # Qwen3.5-9B 分级开关：常规单图 False/短预算；复检与 Look 卡 True
    max_thinking_tokens: int = 512
    response_json_schema: dict[str, Any]# 传给 vLLM/SGLang Guided Decoding 强约束合法 JSON
    temperature: float = 0.0            # 默认 0.0 保确定性；自洽性扰动第 2 次采样用 0.3

class VLMResponse(BaseModel):
    raw_thinking: str | None
    parsed_json: dict[str, Any]
    model_id: str
    prompt_sha256: str
    usage_tokens: dict[str, int]
```

* **冷启动 `cold_start_qwen35_9b` 双调用拆分契约**：
  - **Call 1（Layer 3 纯内容 + 实体清单）**：`enable_thinking=False`，仅输出 `caption_destylized_pure`、`caption_optical_structured` 与 `candidate_entities: list[{phrase, region_hint}]`；
  - **Call 2（Layer 1/2 封闭枚举填空）**：注入 L1 物理数值，仅输出受控枚举字段（`shot_scale`, `framing_grammar`, `camera_elevation`, `pose_energy`, `gaze_direction`, `set_complexity`, `material_light_interactions`, `light_quality` 等）；
  - **单模型自洽路由**：当没有第二个异构模型时，对优先样本追加一次水平翻转图/温度扰动推理；若关键枚举不一致，记 `disagreement_score >= 1.0` 自动路由 L3 人工。

#### 2) Visual Grounding 反向核查与 2× 放大复检协议
输入 `candidate_entities` $\to$ 调用 `OP-06 (OpenVocabEntityGrounder)`：
* `conf >= 0.60` $\to$ 记 `verified_by="op06_direct"`，写入 `grounded_entities`；
* `0.30 <= conf < 0.60` $\to$ 调 `Imgproxy` / 本地裁切将 `bbox_norm` 外扩 15% 并放大 2×，连同原图缩略图送 `VLMBackendAdapter`（`enable_thinking=True`）做二元确认；确认通过记 `verified_by="zoom_reverified"`，否决则入 `hallucination_rejected_tokens`；
* `conf < 0.30` $\to$ 直接入 `hallucination_rejected_tokens`，并调用受控改写仅删除已确认幻觉实体词。

#### 3) 确定性跨层冲突熔断器接口（必须实现的首批硬规则）
```python
class ConflictFlag(BaseModel):
    rule_id: str                        # "C-01" .. "C-28"
    severity: Literal["BLOCK_TO_HUMAN", "AUTO_FIX_AND_LOG"]
    evidence: dict[str, Any]            # 触发时的 L1 数值与 L2 违禁词快照
```

| 规则 ID | 精确触发逻辑（确定性代码实现，零模糊） | 强制动作 |
| :--- | :--- | :--- |
| `C-01` | `l1.is_monochrome_hard == True` 且 `caption_destylized_pure` 命中彩色词表（中英色名与色相形容词，配置在 `configs/thresholds/lexicons.yaml`） | `BLOCK_TO_HUMAN`（绝不自动入库） |
| `C-02` | `caption_destylized_pure` 命中受控风格/光学/滤镜/情绪黑名单词表（如 `cinematic, bokeh, film grain, warm light, moody, neon, blur, vintage` 及对应中文词） | `BLOCK_TO_HUMAN` |
| `C-03` | `l1.luma_percentiles.p50 > 0.65` 且 `caption_optical_structured` 命中暗调词表（`dimly-lit, dark noir, pitch dark, low-key`） | `BLOCK_TO_HUMAN` |
| `C-04` | `l1.motion_class == "directional_shutter_drag"` 且 L2 光学输出 `motion_class == "frozen_crisp"` 或文本写 `razor sharp frozen` | `BLOCK_TO_HUMAN` |
| `C-05` | `OP-07` 任一手部 `hand_visibility_state in ("0_TYPE_A_TOPOLOGY_ERROR", "0_CHEAT_SELECTIVE_HAND_BLUR")` | `BLOCK_TO_HUMAN` + 标记质量不通过 |
| `C-06` | `OP-11` `cutout_suspicion_score >= cfg.max_cutout_score` 或 `boundary_cct_jump >= cfg.max_cct_jump` | `BLOCK_TO_HUMAN` + 置 `cheat_cutout_pasting / cheat_bg_only_tinting = True` |
| `C-07` | 跨主体风格任务中，与参考图 `ArcFace_sim >= 0.45` 或 `spatial_dino_sim >= 0.55` | `BLOCK_TO_HUMAN` + 置 `cheat_reference_plagiarism = True` |
| `C-08` | `len(hallucination_rejected_tokens) >= 2` 或删词后 `len(caption_destylized_pure.strip()) < 15` | `BLOCK_TO_HUMAN` |

---

### 1.3 接口边界 C：Plane 4 前后端 REST + WebSocket API 契约

主记录 JSON Schema 严格对齐 [AGM_终态企业级打标系统与精细化打标规则设计.md](AGM_终态企业级打标系统与精细化打标规则设计.md) 中的 `CanonicalAssetRecordV2`（`schema_version: "agm.asset.v2.0"`）。以下锁定前后端全部 10 个核心端点：

| # | 方法与路径 | 请求核心字段 | 成功响应核心字段 | 关键工程约束 |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `POST /v2/assets/ingest` | `items: [{source_uri, source_type, shoot_id, photographer_id?}]` | `202`: `{batch_id, accepted: [{asset_id, status}], duplicates: [asset_id], rejected: [{uri, error_code}]}` | 计算字节 `SHA-256` 去重；校验分辨率 `min(W,H)>=768` 与坏图拦截 |
| 2 | `POST /v2/tagger/run-l1-l2` | `{asset_ids: list[str], l2_mode: "cold_start_single"\|"final_consensus"\|"distilled_fast", force_rerun: bool}` | `202`: `{job_id, workflow_ids: dict[asset_id, wf_id]}` | 投递 Temporal 状态机；`force_rerun=false` 时自动幂等跳过已完成阶段 |
| 3 | `GET /v2/assets/{asset_id}` | Query: `include_signed_urls=true` | `200`: `{record: CanonicalAssetRecordV2, media_urls: {preview_webp, original, depth_webp, lab_heatmap_webp, boundary_diff_webp, fft_preview_webp}}` | 所有图片链接均为 Imgproxy/MinIO 预签名直链，有效期 `3600s`，**不经业务 API 代理二进制流** |
| 4 | `GET /v2/workbench/next-task` | Query: `reviewer_id`, `mode=single\|look\|arena\|curated_pair`, `lease_sec=900` | `200`: `{task_id, mode, lease_expires_at, payload: {...}}` 或 `204`（队列空） | Redis 原子领单防并发撞单；自动混入 10% 隐形黄金题与 5% 延迟重复题；**响应中严禁包含 `is_honeypot`、`gold_answer` 等泄露字段**；若该审片员处于熔断降级态返回 `403 ERR_CALIBRATION_REQUIRED` |
| 5 | `POST /v2/workbench/submit-verdict` | `{task_id, reviewer_id, idempotency_key, elapsed_ms, mode, verdict: SingleVerdict\|LookVerdict\|ArenaVerdict\|CuratedPairVerdict}` | `200`: `{task_id, new_asset_status, next_action: "CONTINUE"\|"ENTER_CALIBRATION", qa_snapshot}` | 强校验 `idempotency_key` 防重复提交；服务端自动算黄金题命中、重复题自一致率、Dawid-Skene 权重与 Fleiss' $\kappa$；$\kappa < 0.72$ 自动入仲裁队列 |
| 6 | `POST /v2/looks/compile-spec-card` | `{look_name, asset_ids: list[str], invariant_anchors: [{dim, desc, evidence_regions: [{asset_id, bbox_norm}]}], non_invariant_distractors: [{asset_id, label, bbox_norm}]}` | `201`: `LookSpecCardV2` | 强制校验 `len(asset_ids) >= 3`、每条不变量至少绑定 `>= 2` 张不同图的 `bbox_norm`、自动检查 `cross_shoot_verified`（至少 2 个独立 `shoot_id` 且人脸相似度 `< 0.35`） |
| 7 | `GET /v2/workbench/qa-metrics` | Query: `window_hours=168`, `reviewer_id?` | `200`: `{auto_pass_rate, conflict_breakdown, reviewers: [{id, honeypot_acc, repeat_consistency, ds_weight, status}], global_fleiss_kappa}` | 驱动前端质控监控看板 |
| 8 | `POST /v2/datasets/compile-snapshot` | `{snapshot_name, filter_sql_or_predicates, split_ratios: {train:0.92, val:0.04, blind_heldout_eval:0.04}, output_format: "webdataset_tar"\|"parquet"}` | `202`: `{job_id, lakefs_branch}` | 强制执行 `Union-Find` 连通分量分组切分（按 `shoot_id`、`model_identity_cluster_id`、`SSCD > 0.72` 捆绑）；若请求显式包含已锁死的 `blind_heldout_eval` 进 `train`，立刻返回 `409 ERR_BLIND_SPLIT_LEAK` |
| 9 | `GET /v2/jobs/{job_id}` | Path: `job_id` | `200`: `{job_id, status, progress: {total, done, failed_dlq}, funnel_stats, receipt_uris, dlq_uri}` | 查询批处理作业进度、漏斗统计与死信队列 |
| 10 | `WS /v2/ws/workbench` | Query: `reviewer_id` | Server Push JSON: `{event: "JOB_PROGRESS"\|"CALIBRATION_ALERT"\|"ARBITRATION_ASSIGNED", data: {...}}` | 实时推送状态变化与质控熔断提醒 |

#### 三类专项审片提交体契约（供前端与后端严格对齐）
```json
// 1. ArenaVerdict (模式 C：盲测成对仲裁，左右顺序由后端随机化并在服务端还原)
{
  "blind_pair_token": "tok_rand_98a1",
  "dimension_scores": {
    "style_fidelity": { "left": "2", "right": "1" },
    "hand_anatomy":   { "left": "U", "right": "0" },
    "degradation_coherence": { "left": "2", "right": "0" }
  },
  "winner": "left",
  "decisive_factors": ["consistent_optical_degradation", "no_hand_type_a_error"]
}

// 2. CuratedPairVerdict (模式 D：OmniConsistency 6 项排雷精筛)
{
  "pair_id": "sha256:...",
  "checks": {
    "gender_age_preserved": true,
    "skin_tone_no_drift": true,
    "pose_and_hand_intact": true,
    "layout_not_collapsed": true,
    "target_style_achieved": true,
    "no_source_lighting_leak": true
  },
  "decision": "ACCEPT"
}
// 后端强断言：6 项中任意一项为 false 时，decision 必须为 "REJECT"，否则返回 422 ERR_SCHEMA_VALIDATION。
```

---

### 1.4 接口边界 D：存储目录与原子落盘契约

* **MinIO / S3 确定性路径模板**：
  - 原图：`s3://agm-assets/raw/{sha[0:2]}/{sha[2:4]}/{sha}.{ext}`
  - 深度图：`s3://agm-assets/depth/{sha[0:2]}/{sha[2:4]}/{sha}.exr`
  - 语义掩码：`s3://agm-assets/masks/{sha[0:2]}/{sha[2:4]}/{sha}.parquet`
  - 前端透视叠层：`s3://agm-assets/overlays/{sha[0:2]}/{sha[2:4]}/{sha}_{kind}.webp`（`kind ∈ {lab_heatmap, depth, boundary_diff, fft_preview}`）
  - 分片收据：`s3://agm-assets/receipts/{job_id}/{shard_id}.receipt.json`
* **原子写入与收据格式**：所有写盘必须先写 `.tmp.<pid>.<uuid>` 再原子 `os.replace()` / S3 完整上传；每处理完一个 Shard 必须生成 `receipt.json`：`{shard_id, input_sha256, output_sha256, counts: {total, ok, filtered, dlq}, pipeline_git_sha, config_sha256, elapsed_ms}`。
* **核心数据表**：Iceberg 表 `agm_assets_v2`（分区键 `split_lock, style_cluster_id`）、`agm_dlq_events_v2`；PostgreSQL 表 `workbench_tasks`、`review_verdicts`、`honeypot_gold_bank`、`reviewer_qa_stats`、`look_spec_cards`。

---

## 2. 七道硬性自动化验收标准（Pass / Fail 考场）

> **验收原则**：GPT 每次交付必须附带可一键执行的 `make verify-m1` .. `make verify-all` 验证脚本与实跑报告。**以下 7 关任意一关出现红灯，整体判定不通过，直接打回修改。**

### 验收关 1｜代码真实性、契约一致性与反造假静态审计
* **验证方法**：静态扫描脚本 + `pytest tests/unit/` + OpenAPI Schema Diff。
* **强制通过标准**：
  - [ ] 生产源码目录 `src/` 中零 `TODO / FIXME / NotImplementedError / mock / fake` 占位逻辑；
  - [ ] 全库检索 `tenant_id / license_tier / RBAC / Brand Code / model_release` 结果为 **0 命中**；
  - [ ] Pydantic v2 导出的 JSON Schema 与文档第 1 章及 [规则设计文档](AGM_终态企业级打标系统与精细化打标规则设计.md) 字段名、枚举值、嵌套结构 **100% 匹配**；
  - [ ] 单元测试行覆盖率 $\ge 80\%$，且全绿通过。

### 验收关 2｜L1 12 大物理探针确定性与合成物理真值考场
* **验证方法**：运行 `tests/l1_physics_benchmark/`（使用代码实时生成物理真值合成图 + 20 张真实时尚样片）。
* **强制通过标准**：
  - [ ] **确定性**：20 张真实样片连跑 2 遍，所有数值字段最大绝对误差 `< 1e-5`，所有分类枚举与 `is_monochrome_hard` **100% 字节一致**；
  - [ ] **OP-01 单色与色偏**：10 张纯灰度/单色图 `is_monochrome_hard == True` 准确率 **100%**；合成暖高光+冷暗部图 `highlight_lab_ab[1] > 10` 且 `shadow_lab_ab[1] < -5` 准确率 **100%**；
  - [ ] **OP-02 慢门 vs 失焦**：对 20 张高清图分别施加 15° 线性运动模糊核（慢门）与等效半径各向同性高斯核（失焦），`OP-02` 准确识别为 `directional_shutter_drag` vs `unintentional_defocus` 的准确率 **$\ge 95\%$**；
  - [ ] **OP-07 手部双态反作弊**：全身清晰图仅对双手区域加高斯模糊 $\to$ **100%** 命中 `0_CHEAT_SELECTIVE_HAND_BLUR`；整图统一施加慢门运动模糊 $\to$ **100%** 豁免为 `U_CONTROLLED_OPTICAL_DEGRADATION`；
  - [ ] **OP-11 抠图与只染背景检测**：将中性棚拍人物贴到强偏色/不同颗粒噪点背景上 $\to$ `cutout_suspicion_score` 显著高于真实原片（AUC **$\ge 0.95$**）；
  - [ ] **OP-08 / OP-10 向量语义**：同图强色调变换前后 `Ada-DINOv2 CAS` 距离必须显著小于不同构图对；同模特两张不同图 `ArcFace` 相似度 $\ge 0.60$，不同模特 $< 0.35$。

### 验收关 3｜L2 防幻觉、去风格与规则熔断考场（Golden Probe 30 例必过）
* **验证方法**：接入真实 `Qwen3.5-9B`（vLLM/SGLang）跑 `tests/golden_probe_regression/`（至少包含 **30 张边界黄金探针图**，须涵盖 11.28 真实痛点复现样本：半身特写防脑补鞋子、纯黑白大片、亮青绿逆光、暖金方向慢门、高饱和杂志排版图、含水印图）。
* **强制通过标准**：
  - [ ] Guided JSON 合法解析通过率 **100%**（含至多 1 次自动纠偏重试）；
  - [ ] 黑白图最终入库前 `caption_destylized_pure` 彩色词漏放率 **`0%`**（`C-01` 必截断）；
  - [ ] `caption_destylized_pure` 禁用风格/光影/情绪词漏放率 **`0%`**（`C-02` 必截断）；
  - [ ] 幻觉注入测试：向 20 张未拍到鞋/包的图强行注入假候选词（如 `"red high-heeled shoes"`），`OP-06 Grounding + 2× 放大复检` 删词拦截率 **$\ge 95\%$**；
  - [ ] 规则熔断测试：触发 `C-01..C-08` 任意一条的样本被错标为 `AUTO_VERIFIED` 的数量必须严格为 **`0`**（**100%** 流转入 `NEEDS_EXPERT_REVIEW`）。

### 验收关 4｜L3 后端状态机、质控数学与容错幂等考场
* **验证方法**：API 并发集成测试 + 故障注入测试（Chaos Test）。
* **强制通过标准**：
  - [ ] **并发领单零撞单**：20 个并发客户端同时请求 `GET /v2/workbench/next-task` 领取 50 条任务，每条任务仅被分发 1 次，0 重复冲突；
  - [ ] **隐形黄金题零泄露 + 熔断降级**：抓包检查 `/next-task` JSON 零黄金题标识字段；模拟某审片员连续 2 轮黄金题正确率 `< 85%`，下一次领单自动返回 `403 ERR_CALIBRATION_REQUIRED`；
  - [ ] **三审仲裁与 Dawid-Skene**：输入 3 名审片员高分歧评分（Fleiss' $\kappa < 0.72$），任务自动进入仲裁池，且 Dawid-Skene 信誉权重矩阵正确收敛（高精度模拟审片员权重显著高于随机乱标审片员）；
  - [ ] **故障断点续跑 & DLQ 熔断**：在 L1/L2 批处理跑过 50% 时 `kill -9` 杀掉 Worker 容器再重启，已生成 `receipt.json` 的 Shard 跳过不重算，无残余 `.tmp` 文件；喂入 5% 损坏图片文件，坏图 **100%** 落盘 `agm_dlq_events_v2` 且触发 `> 2.5%` 作业熔断告警。

### 验收关 5｜前端 Web 审片台交互、坐标精度与 E2E 考场
* **验证方法**：Playwright 自动化端到端测试 + Chrome Performance 帧率采样 + 人工肉眼走查。
* **强制通过标准**：
  - [ ] 四大视图（单图纠偏 / Look 多图画笔圈选 / 盲测左右仲裁 / 6 项排雷精筛）全流程 Playwright E2E **100% 通过**；
  - [ ] 加载 20MB 原图任务时，预览图通过 Imgproxy 预签名直链加载，首屏出图耗时 **`<= 800ms`**；
  - [ ] 400% 滚轮缩放与拖拽帧率 **`>= 50 FPS`**；快捷键 `1/2/3/4` 切换叠加 Grounding 框、手部 4× 放大窗、Depth 景深图、Lab 偏色热力图时，框体与原图对齐误差 **`<= 2px`**；
  - [ ] 盲测模式左右换边 100 次抽样卡方检验接近 50/50 均匀分布，页面 DOM 与网络包中**零模型名泄露**；
  - [ ] 6 项精筛模式勾选任意一项“否”时，前端禁止点击“通过”且后端强校验拒收（422）。

### 验收关 6｜防泄漏分组切分与快照编译考场
* **验证方法**：构造含 100 张图（含已知同 Shoot、同人脸跨 Shoot、轻微裁切近似翻拍图）的集成测试库调用 `POST /v2/datasets/compile-snapshot`。
* **强制通过标准**：
  - [ ] 断言 `train ∩ val == ∅`、`train ∩ blind_heldout_eval == ∅`、`val ∩ blind_heldout_eval == ∅`；
  - [ ] 同一 `shoot_id`、同一 `model_identity_cluster_id`、或 `SSCD > 0.72` 的所有图片 **100%** 落在同一个 Split 内；
  - [ ] 导出的 WebDataset `.tar` 与 `manifest_sha256.json` 哈希校验 100% 通过，LakeFS 自动生成可回溯 Commit Tag；
  - [ ] 强行把 1 个 `blind_heldout_eval` 样本加入训练集导出请求 $\to$ 100% 返回 `409 ERR_BLIND_SPLIT_LEAK` 并中止导出。

### 验收关 7｜一键部署、显存隔离与性能压测考场
* **验证方法**：在干净测试环境执行部署脚本 + 500 张高清图（$\ge 2\text{MP}$）连续批处理压测。
* **强制通过标准**：
  - [ ] `docker compose up -d`（或 Helm/K8s 部署清单）一键拉起全栈 8 类服务，所有 `/healthz` 接口 60 秒内全绿；
  - [ ] 连续跑完 500 张 $\ge 2\text{MP}$ 高清图 **0 OOM、0 死锁、0 进程僵尸**，GPU 显存波动稳定在稳态峰值 $\pm 5\%$ 内；
  - [ ] 单卡（48GB 级如 L40S/4090）吞吐红线：L1 全套 12 算子均值 **`<= 3.5s/图`**；L2 `Qwen3.5-9B` 常规模式（短/关思考）均值 **`<= 2.0s/图`**、深度思考复检模式 **`<= 5.0s/图`**。

---

## 3. 给 GPT 的五阶段分步交付节奏（避免一次吐烂尾代码）

不要让 GPT 一口气写完整个仓库——按以下 **5 个原子里程碑** 逐关交作业、逐关跑验收脚本，上一关全绿才开下一关：

| 里程碑 | 交付内容 | 对应必过验收关 |
| :--- | :--- | :--- |
| **M1：底座契约与骨架** | 仓库目录、Pydantic v2 全量 Schema、`CanonicalAssetRecordV2`、MinIO/PG/Redis/Qdrant/Imgproxy/Temporal Docker Compose、REST API 骨架与 OpenAPI 文档 | 验收关 1（静态与 Schema 审计） |
| **M2：L1 确定性物理探针池** | 12 个独立 Ray Actor 算子（含 `OP-09` 可插拔接口）、Qdrant 写入、叠层图生成与 `receipt.json` 原子写入 | 验收关 2（确定性与合成物理真值） |
| **M3：L2 防幻觉打标与规则引擎** | OpenAI 兼容推理适配器（冷启动默认对接 `Qwen3.5-9B` 双调用 + `<think>` 开关）、`OP-06` 2× 放大复检、规则引擎 `C-01..C-08`、主动学习路由 | 验收关 3（30 例 Golden Probe 回归） |
| **M4：L3 后端质控与防泄漏发版** | 并发领单锁、隐形黄金题/重复题、Dawid-Skene 与三审仲裁、Look Spec 编译、Union-Find 防泄漏 Snapshot 编译器 | 验收关 4 + 验收关 6 |
| **M5：前端专业审片台与全栈压测** | React + TS + WebGL/Konva 四模式审片台、Imgproxy 预签名看图、Playwright E2E、500 图全链路压测 | 验收关 5 + 验收关 7 |

---

## 4. 可直接复制发给 GPT 的标准开工指令（Ready-to-Paste Kickoff Prompt）

> 把下面这段话连同 [AGM_终态企业级打标系统与精细化打标规则设计.md](AGM_终态企业级打标系统与精细化打标规则设计.md) 和本文件一起发给 GPT 即可直接启动：

```text
请你作为高级全栈与多模态系统工程师，严格按照附带的两份设计规范文档实现 AGM 内部视觉打标系统：
1. 架构与规则定义：《AGM_终态企业级打标系统与精细化打标规则设计.md》
2. 接口契约与验收标准：《AGM_打标系统_接口契约与验收标准_GPT交付规范.md》

硬性开发纪律（必须 100% 遵守）：
- 严格遵循第 0 章反造假铁律：禁止在生产代码中使用 Mock、随机占位值或 TODO 敷衍任何 OP-01..OP-12 物理算子、Grounding 二次复检、规则引擎 C-01..C-08 或 Dawid-Skene 质控逻辑；禁止编写任何多租户（tenant_id）、版权授权（license_tier）或 RBAC 代码。
- 所有边界框坐标全栈统一归一化 [x1, y1, x2, y2]；所有色彩/光影数值计算必须先经 IEC 61966-2-1 逆伽马转 32-bit Linear RGB；所有字段名、HTTP 端点、错误码与 JSON Schema 必须与接口契约一字不差一致。
- L2 推理层通过标准 OpenAI /v1/chat/completions 适配 vLLM/SGLang，默认冷启动配置为 Qwen3.5-9B（2-Call 拆分 + 分级 thinking 开关），同时通过 YAML 配置无缝兼容终态双模型共识与蒸馏模型。
- 严格按 M1 -> M2 -> M3 -> M4 -> M5 五个里程碑分步交付。现在请先只实施 **M1（底座契约、全量 Pydantic v2 Schemas、Docker Compose 基础设施与 API 骨架 + 验收关 1 测试脚本）**，并在完成后输出 M1 自检报告，经我验收通过后再进入 M2。
```
