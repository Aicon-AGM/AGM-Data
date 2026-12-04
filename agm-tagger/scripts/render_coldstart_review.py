"""从冷启动批次的汇总和原始图片生成可离线打开的逐图审阅页。"""

import argparse
import hashlib
import html
import math
import re
from pathlib import Path
from urllib.parse import quote
from PIL import Image, ImageOps
from agm_tagger.coldstart_io import read_json, validate_inputs

OPS = [
    "颜色与黑白",
    "运动与模糊",
    "明暗与颗粒",
    "前后景深度",
    "人物与服饰分区",
    "候选实体定位",
    "手部证据",
    "构图结构特征",
    "摄影风格特征",
    "人脸与近重复",
    "前景边界诊断",
    "文字与拍摄元数据",
]
FIELDS = dict(
    x.split("=", 1)
    for x in """
is_monochrome_hard=黑白硬判断 chroma_std=色度标准差 chroma_p95=色度P95 cct_kelvin_est=估计色温(K) highlight_lab_ab=高光Lab(a,b) midtone_lab_ab=中调Lab(a,b) shadow_lab_ab=暗部Lab(a,b)
motion_anisotropy_score=方向性 dominant_blur_angle_deg=主方向(°) blur_length_px=模糊长度(px) global_lap_var=全图拉普拉斯方差 motion_class=运动类型
luma_percentiles=亮度百分位 shadow_crush_ratio=暗部压黑比例 highlight_clip_ratio=高光截断比例 grain_psd_peak=颗粒功率谱峰 chroma_luma_noise_ratio=色度/亮度噪声比 halation_score=光晕响应
depth_map_uri=浮点深度图 depth_preview_webp=深度预览 fg_bg_depth_sep=前后景相对深度差 fg_lap_sharpness=前景清晰度 bg_lap_sharpness=背景清晰度 est_bokeh_radius_px=散景半径(px)
subject_area_ratio=主体面积占比 part_area_map=各区域占比 masks_parquet_uri=区域掩码文件 grounded_entities=检出候选 hands=手部候选 hand_idx=手编号 kpt_conf=关键点置信 mano_mesh_err=网格误差 local_blur_ratio=局部模糊比 hand_visibility_state=手部可见状态
ada_dinov2_vec=结构向量 spatial_dino_vec=空间向量 pos_free_style_vec=风格向量 backend_version=权重版本 face_embeddings=人脸候选 sscd_copy_vec=整图近拷贝向量 bg_scene_vec=背景向量
boundary_cct_jump=边界色温差(K) fg_bg_light_angle_diff=边带亮度方向差(°) fg_bg_grain_psd_l1=颗粒谱差 cutout_suspicion_score=抠贴疑似分 ocr_boxes=识别文本框 has_magazine_typography=杂志版式 has_watermark=水印 raw_exif_dict=EXIF元数据 bbox_norm=归一化框 conf=置信值 phrase=候选名词 mask_iou=掩码IoU
caption_destylized_pure=纯内容句 caption_optical_structured=光学描述句 caption_edit_delta=编辑差异句 candidate_entities=候选实体 region_hint=区域提示 shot_scale=景别 framing_grammar=构图 camera_elevation=机位 pose_energy=姿态 gaze_direction=视线 set_complexity=场景 material_light_interactions=材质与光 light_quality=光质
reason=原因 reasons=原因 status=状态 decision=判断 confidence=置信值 text=文字 rule_id=规则 action=处置 value=取值 field=字段 evidence=证据 code=规则编号 message=说明
""".split()
)
PRIMARY = [
    ["is_monochrome_hard", "cct_kelvin_est", "chroma_std"],
    ["motion_class", "dominant_blur_angle_deg", "blur_length_px"],
    ["luma_percentiles", "shadow_crush_ratio", "highlight_clip_ratio"],
    ["fg_bg_depth_sep", "fg_lap_sharpness", "bg_lap_sharpness", "est_bokeh_radius_px"],
    ["subject_area_ratio", "part_area_map"],
    ["grounded_entities"],
    ["hands"],
    ["ada_dinov2_vec", "spatial_dino_vec"],
    ["pos_free_style_vec", "backend_version"],
    ["face_embeddings", "sscd_copy_vec", "bg_scene_vec"],
    [
        "boundary_cct_jump",
        "fg_bg_light_angle_diff",
        "fg_bg_grain_psd_l1",
        "cutout_suspicion_score",
    ],
    ["ocr_boxes", "has_magazine_typography", "has_watermark", "raw_exif_dict"],
]
ENUMS = [
    "shot_scale",
    "framing_grammar",
    "camera_elevation",
    "pose_energy",
    "gaze_direction",
    "set_complexity",
    "material_light_interactions",
    "light_quality",
    "motion_class",
]
FIELDS.update(
    dict(
        x.split("=", 1)
        for x in """
number=原图编号 entities=候选实体 query_map=检测查询映射 original_candidates=初始候选 direct=直接通过候选 zoom=转局部复查 no_box=未检出框
box_id=框编号 detector_query=定位查询 matched_tokens=实际匹配词 accepted=暂获支持 rejected=未获支持 uncertain=证据不足 boxes=局部复核结果 proposed_caption=复核后内容稿
disagreements=两次判读分歧 model_id=模型版本 prompt_sha256=提示词指纹 usage_tokens=用量 rule_id=规则号
""".split()
    )
)
CAPTIONS = [
    "caption_destylized_pure",
    "caption_optical_structured",
    "caption_edit_delta",
]
MOTION = {
    "frozen_crisp": "清晰凝定",
    "subtle_kinetic_edge": "轻微动态边缘",
    "directional_shutter_drag": "方向性拖影",
    "panning_subject_sharp": "主体清晰的追随运动",
    "long_exposure_ghosting": "长曝光重影",
    "unintentional_defocus": "失焦候选",
}
ENUM_NAMES = dict(
    x.split("=", 1)
    for x in """
extreme_closeup=极近特写 closeup_portrait=近景肖像 medium_bust=半身中景 three_quarter_fashion=四分之三身 full_body_lookbook=全身造型 environmental_wide=环境广角
center_monumental=主体居中 rule_of_thirds_asymmetric=三分法偏置 cropped_head_editorial=切头构图 negative_space_dominant=大面积留白 dutch_angle_tension=倾斜构图 foreground_occlusion_frame=前景遮挡构框
worm_eye_low=低机位仰拍 waist_level_fashion=腰平机位 eye_level=平视 high_angle_overhead=高机位俯拍
static_sculptural=静态雕塑式 editorial_contraposto=重心偏置 mid_stride_kinetic=迈步中 candid_unposed=自然抓拍姿态 reclining_draped=倚卧
direct_piercing_lens=直视镜头 averted_off_frame=看向画外 downcast_introspective=向下看 eyes_closed_or_obscured=闭眼或眼部遮挡
seamless_studio_backdrop=无缝棚拍背景 architectural_minimal=简洁建筑 lived_in_interior=生活化室内 urban_street_night=城市夜街 natural_landscape_raw=自然景观
hard_direct_sun=直射硬阳光 hard_studio_spot=棚内硬聚光 hard_on_camera_flash=机上硬闪 soft_diffused_window=窗边漫射软光 soft_overcast_wrap=阴天包裹式柔光 rim_backlight_halo=逆光轮廓 mixed_practical_ambient=现场灯与环境混光
backlit_sheer_translucency=背光透纱 velvet_light_absorption=绒面吸光 patent_leather_specular=漆皮高光 metallic_anisotropic_sheen=金属方向性光泽 wet_skin_micro_specular=湿润皮肤细高光 matte_wool_micro_texture=哑光羊毛细纹
""".split()
)


def esc(v):
    return html.escape(str(v), quote=True)


def href(p, root):
    return quote(p.relative_to(root).as_posix())


def link(p, root, label):
    return f'<a href="{href(p, root)}">{esc(label)}</a>' if p.is_file() else ""


def scalar(v):
    if v is None:
        return "未判定"
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, float):
        return f"{v:.4g}"
    return MOTION.get(str(v), ENUM_NAMES.get(str(v), str(v)))


def raw_list(v):
    return (
        isinstance(v, list)
        and v
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
    )


def fmt(key, v):
    if v is None:
        return '<span class="unknown">未判定</span>'
    if key.endswith("_vec") or key == "vec":
        if raw_list(v):
            return (
                f"{len(v):,} 维 · L2 范数 {math.sqrt(math.fsum(x * x for x in v)):.4g}"
            )
    if key == "face_embeddings" and isinstance(v, list):
        if not v:
            return "0 个候选"
        return f"{len(v)} 个候选" + detail(
            "各候选的位置与人脸向量",
            '<ol class="compact">'
            + "".join(
                "<li>"
                + fmt("bbox_norm", x["bbox_norm"])
                + " · "
                + fmt("vec", x["vec"])
                + "</li>"
                for x in v
            )
            + "</ol>",
        )
    if key in (
        "grounded_entities",
        "ocr_boxes",
        "hands",
        "candidate_entities",
    ) and isinstance(v, list):
        if not v:
            return "0 项"

        def item(x):
            if not isinstance(x, dict):
                return esc(x)
            if key == "candidate_entities":
                return esc(x.get("phrase", "")) + " " + esc(x.get("region_hint", ""))
            if key == "hands":
                return (
                    "手候选 "
                    + esc(x.get("hand_idx", ""))
                    + "，定位框 "
                    + fmt("bbox_norm", x.get("bbox_norm"))
                    + " · "
                    + " · ".join(
                        esc(FIELDS[k]) + " " + fmt(k, x.get(k))
                        for k in (
                            "kpt_conf",
                            "local_blur_ratio",
                            "mano_mesh_err",
                            "hand_visibility_state",
                        )
                    )
                )
            return (
                esc(x.get("phrase", x.get("text", "")))
                + " · "
                + fmt("conf", x.get("conf"))
                + " · 框 "
                + fmt("bbox_norm", x.get("bbox_norm"))
            )

        return (
            '<ol class="compact">'
            + "".join("<li>" + item(x) + "</li>" for x in v)
            + "</ol>"
        )
    if key == "raw_exif_dict" and isinstance(v, dict):
        return f"{len(v)} 个可读条目" + (" · " + esc("、".join(v)) if v else "")
    if isinstance(v, dict):
        if not v:
            return "空记录"
        return (
            '<span class="kv">'
            + "　".join(
                "<span><b>" + esc(FIELDS.get(k, k)) + "</b> " + fmt(k, w) + "</span>"
                for k, w in v.items()
            )
            + "</span>"
        )
    if isinstance(v, list):
        if not v:
            return "0 项"
        return "、".join(fmt("", a) for a in v)
    return esc(scalar(v))


def pairs(v):
    if not isinstance(v, dict):
        return fmt("", v)
    return (
        "<dl>"
        + "".join(
            f"<dt>{esc(FIELDS.get(k, k))}</dt><dd>{fmt(k, w)}</dd>"
            for k, w in v.items()
        )
        + "</dl>"
    )


def pick_dict(v):
    if isinstance(v, dict):
        for key in ["parsed_json", "payload", "result", "output"]:
            if isinstance(v.get(key), dict):
                return pick_dict(v[key])
    return v if isinstance(v, dict) else {}


def detail(label, body):
    return (
        "<details><summary>"
        + esc(label)
        + "</summary><div>"
        + body
        + "</div></details>"
    )


def original_for(root, asset):
    filename = asset["filename"]
    for folder in ("input", "原图"):
        path = root / folder / filename
        if path.is_file():
            with path.open("rb") as original:
                digest = hashlib.file_digest(original, "sha256").hexdigest()
            if asset["asset_id"] != "sha256:" + digest:
                raise ValueError(f"原图字节与汇总哈希不同：{filename}")
            return path
    raise FileNotFoundError(f"缺少原始图片 {filename}，请放入 input/ 或 原图/。")


def make_preview(root, asset, original):
    folder = root / "审阅缩略图"
    folder.mkdir(exist_ok=True)
    preview = folder / (asset["asset_id"][7:] + ".jpg")
    with Image.open(original) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((1100, 1100), Image.Resampling.LANCZOS)
        image.save(preview, "JPEG", quality=87)
    return preview


def zoom_gallery(asset, number, root, original):
    boxes = (asset.get("zoom") or {}).get("boxes", [])
    if not boxes:
        return ""
    destination = root / "局部复判预览" / str(number)
    destination.mkdir(parents=True, exist_ok=True)
    cards = []
    ids = set()
    with Image.open(original) as source:
        source_rgb = ImageOps.exif_transpose(source).convert("RGB")
    for box in boxes:
        box_id = box["box_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", box_id) or box_id in ids:
            raise ValueError(f"{number} 含无效或重复的局部框编号 {box_id!r}")
        ids.add(box_id)
        bounds = box["expanded_crop_xyxy_px"]
        if len(bounds) != 4 or any(type(point) is not int for point in bounds):
            raise ValueError(f"{box_id} 的复判像素坐标无效")
        left, top, right, bottom = bounds
        if not (
            0 <= left < right <= source_rgb.width
            and 0 <= top < bottom <= source_rgb.height
        ):
            raise ValueError(f"{box_id} 的复判框越过原图边界")
        crop = source_rgb.crop((left, top, right, bottom))
        enlarged = crop.resize(
            (crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS
        )
        full = destination / f"{box_id}.jpg"
        thumb = destination / f"{box_id}-small.jpg"
        enlarged.save(full, "JPEG", quality=93)
        crop.thumbnail((300, 200), Image.Resampling.LANCZOS)
        crop.save(thumb, "JPEG", quality=85)
        visible = box["visible"]
        diagnosis = (
            "模型判断可见"
            if visible is True
            else "模型判断不可见"
            if visible is False
            else "模型无法判定"
        )
        class_name = (
            "yes" if visible is True else "no" if visible is False else "unknown"
        )
        label = str(box["phrase"])
        evidence = str(box.get("evidence_cn") or "未返回说明。")
        cards.append(
            f'<article class="zoomcard"><a href="{href(full, root)}"><img src="{href(thumb, root)}" loading="lazy" alt="{esc(label)} 局部框 {esc(box_id)}"></a><div><b>{esc(label)}</b> · <span class="{class_name}">{diagnosis}</span><p>{esc(evidence)}</p><small>{esc(box_id)} · 检测分 {esc(scalar(box["conf"]))}</small></div></article>'
        )
    return (
        '<h3>逐框局部复判</h3><p class="subtle">按复判记录中的像素坐标从原图重建。点击小图查看当时裁取区域的 2× 放大图。每个框保留模型当时的判断与说明。</p><div class="zoomcards">'
        + "".join(cards)
        + "</div>"
    )


def op_table(asset, n, root):
    rows = []
    for i, name in enumerate(OPS):
        key = f"OP-{i + 1:02}"
        report = asset.get("ops", {}).get(key)
        raw = root / "原始输出" / str(n) / (key + ".json")
        if isinstance(report, dict) and isinstance(report.get("payload"), dict):
            data = report["payload"]
        elif isinstance(report, dict) and any(k in report for k in PRIMARY[i]):
            data = report
        else:
            data = None
        if not data:
            reason = (
                report.get(
                    "message",
                    report.get("reason", report.get("status", "缺少有效报告")),
                )
                if isinstance(report, dict)
                else "缺少报告"
            )
            body = '<span class="warn">' + esc(reason) + "</span>"
        else:
            fields = {f: data[f] for f in PRIMARY[i] if f in data}
            extra = {f: v for f, v in data.items() if f not in fields}
            body = pairs(fields)
            if extra:
                body += detail("其余字段", pairs(extra))
        for filename, label in {
            "parsing.json": "分区明细",
            "queries.json": "查询词与定位结果",
            "hands.json": "手部关键点记录",
        }.items():
            evidence_file = raw.with_suffix("") / filename
            if evidence_file.is_file():
                body += "<div>" + link(evidence_file, root, label) + "</div>"
        rows.append(
            f"<tr><th><span>{key}</span>{esc(name)}</th><td>{body}</td><td>{link(raw, root, 'JSON')}</td></tr>"
        )
    return (
        '<table class="ops"><thead><tr><th>探针</th><th>本图实际测量</th><th>原始</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table>"
    )


def reading(a, n, root, p, original, numbers, prev_num, next_num):
    raw = root / "原始输出" / str(n)
    content = pick_dict(a.get("content"))
    enums = pick_dict(a.get("enums"))
    summary = []
    for f in CAPTIONS:
        value = content.get(f)
        if f == "caption_edit_delta" and value is None:
            value = a.get(f) or "不适用。本批只有原图，缺少编辑前后配对。"
        if value is None:
            value = "未提供"
        summary.append(f"<dt>{esc(FIELDS[f])}</dt><dd>{fmt(f, value)}</dd>")
    extra = {k: v for k, v in content.items() if k not in CAPTIONS}
    captions = '<dl class="captions">' + "".join(summary) + "</dl>"
    if extra:
        captions += detail("内容调用的其他字段", pairs(extra))
    e = (
        '<div class="enumgrid">'
        + "".join(
            f"<div><span>{esc(FIELDS[k])}</span><b>{fmt(k, enums[k]) if k in enums else '未提供'}</b></div>"
            for k in ENUMS
        )
        + "</div>"
    )
    holds = a.get("review_items")
    if not holds:
        review = "<p>当前汇总未列出具体复核项。</p>"
    elif isinstance(holds, list):
        review = (
            "<ul>" + "".join("<li>" + fmt("", v) + "</li>" for v in holds) + "</ul>"
        )
    else:
        review = pairs(holds)
    raw_links = []
    for f in sorted(raw.glob("vlm-*.json")):
        raw_links.append(link(f, root, f.stem))
    qc = "".join(
        detail(title, pairs(a.get(key)))
        for key, title in [
            ("rules", "规则结果"),
            ("routes", "实体处理路径"),
            ("zoom", "局部放大复查"),
            ("consistency", "一致性检查"),
        ]
        if a.get(key) is not None
    )
    final = a.get("final_caption")
    final_display = (
        ('<h4>回图核查后的内容</h4><div class="final">' + fmt("", final) + "</div>")
        if final is not None
        else ""
    )
    judgement = a.get("zoom")
    if isinstance(judgement, dict):
        route_labels = [
            ("accepted", "暂获支持"),
            ("rejected", "未获支持"),
            ("uncertain", "证据不足"),
        ]
        route_fields = {
            label: judgement[key] for key, label in route_labels if key in judgement
        }
        if route_fields:
            final_display += "<h4>实体核查结果</h4>" + pairs(route_fields)
    independent = (
        (f"<h4>独立读图笔记</h4><p>{esc(a['独立读图'])}</p>")
        if a.get("独立读图")
        else ""
    )
    neighbor = ""
    if a.get("批内近邻"):

        def neighbor_val(v):
            if isinstance(v, dict):
                idx = next(
                    (
                        v[k]
                        for k in (
                            "number",
                            "编号",
                            "neighbor_number",
                            "近邻编号",
                            "nearest",
                            "邻图",
                            "近邻",
                        )
                        if k in v
                    ),
                    None,
                )
                if str(idx).isdigit() and int(idx) in numbers:
                    return f'<a href="#img-{int(idx)}">查看 {int(idx)}</a>　' + fmt(
                        "", v
                    )
            return fmt("", v)

        ns = a["批内近邻"]
        nd = (
            (
                "<dl>"
                + "".join(
                    f"<dt>{esc(FIELDS.get(k, k))}</dt><dd>{neighbor_val(v)}</dd>"
                    for k, v in ns.items()
                )
                + "</dl>"
            )
            if isinstance(ns, dict)
            else neighbor_val(ns)
        )
        neighbor = (
            f'<h3>本批向量近邻</h3><p class="subtle">排序范围为本批 {len(numbers)} 张图。认定同一人物或重复照片需要独立证据。</p>'
            + nd
        )
    nav = []
    if prev_num is not None:
        nav.append(f'<a href="#img-{prev_num}">← 上一张</a>')
    if next_num is not None:
        nav.append(f'<a href="#img-{next_num}">下一张 →</a>')
    nav.append('<a href="#index">索引 ↑</a>')
    between = "　".join(nav)
    labels = {
        "OP-01": "偏色热图",
        "OP-02": "方向频谱",
        "OP-04": "相对深度",
        "OP-05": "人物前景",
        "OP-06": "实体候选框",
        "OP-07": "手部候选",
        "OP-11": "边界诊断",
    }
    images = []
    for op, title in labels.items():
        folder = raw / op
        candidates = [
            f
            for f in sorted(folder.glob("*"))
            if f.suffix.lower() in {".webp", ".png", ".jpg", ".jpeg"}
        ]
        if op == "OP-05":
            candidates = [f for f in candidates if f.name == "foreground.png"]
        for p_overlay in candidates:
            target = href(p_overlay, root)
            images.append(
                f'<a href="{target}"><img loading="lazy" src="{target}" alt="{esc(title)}"><b>{esc(op)} · {esc(title)}</b></a>'
            )
    ocr_overlay = root / "人工核对" / "OCR框" / f"{n}.jpg"
    if ocr_overlay.is_file():
        target = href(ocr_overlay, root)
        images.append(
            f'<a href="{target}"><img loading="lazy" src="{target}" alt="OCR 候选编号"><b>OP-12 · 文字候选框</b></a>'
        )
    evidence = (
        '<h3>证据图</h3><div class="evidence">' + "".join(images) + "</div>"
        if images
        else ""
    )
    return f"""<section id="img-{n}"><header class="sectionhead"><h2>{n}<small>{esc(a.get("filename", ""))}</small></h2><nav aria-label="逐图导航">{between}</nav></header><div class="twocol"><figure><a href="{href(original, root)}"><img loading="lazy" src="{href(p, root)}" alt="参考图 {n}"></a><figcaption>点击查看原始分辨率 · 编号 {n}</figcaption>{independent}</figure><div><h3>人工确认</h3><div class="review">{review}</div><h3>VLM 内容草稿</h3>{captions}{final_display}<h3>九项结构化判断</h3>{e}</div></div>{zoom_gallery(a, n, root, original)}{evidence}<h3>十二项图像测量</h3>{op_table(a, n, root)}{neighbor}<div class="audit">{qc}</div><div class="rawlinks">{" · ".join(raw_links)}</div></section>"""


CSS = """
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:16px}body{margin:0;color:#1d2c34;background:#f5f6f5;font:15px/1.6 'Source Sans 3','Microsoft YaHei UI','PingFang SC',sans-serif}main{max-width:1216px;margin:0 auto;padding:35px 26px 64px}a{color:#076c60;text-underline-offset:.18em}a:hover{color:#003e36}h1,h2,h3,h4,p,figure{margin:0}h1{font-size:clamp(26px,4vw,42px);line-height:1.22;letter-spacing:-.03em}header>p{margin-top:10px;color:#40505b}.toplinks{margin-top:14px}.index{display:grid;grid-template-columns:repeat(auto-fit,minmax(77px,1fr));gap:8px;margin:23px 0 28px}.index a{display:block;color:#24343d;background:white;text-decoration:none;border:1px solid #ced9d7;border-radius:6px;overflow:hidden}.index img{width:100%;height:95px;object-fit:contain;display:block;background:#e9edec}.index strong{display:block;text-align:center;padding:3px}.sectionhead{display:flex;justify-content:space-between;align-items:center;padding-bottom:10px;border-bottom:1px solid #dce3e0}.sectionhead h2{font-size:31px;line-height:1.3;color:#174e48}.sectionhead small{font-size:14px;font-weight:500;margin-left:12px;color:#677674}section{background:#fff;border:1px solid #d7dfdc;border-radius:10px;padding:20px 23px;margin-top:18px;scroll-margin:14px}h3{font-size:18px;margin:17px 0 7px}h4{font-size:15px;margin:10px 0 4px}.twocol{display:grid;grid-template-columns:minmax(230px,33%) minmax(0,1fr);gap:24px}.twocol figure{margin-top:20px}.twocol img{width:100%;height:auto;max-height:530px;object-fit:contain;display:block;background:#f3f5f4;border-radius:5px}figcaption{font-size:12px;color:#5c6867;margin-top:5px}.review,.final{background:#f9f3e7;border-left:3px solid #a98232;padding:9px 14px}.final{background:#eef5f1;border-color:#729186}ul,.compact{margin:0;padding-left:1.45em}.enumgrid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;background:#dae2df;border:1px solid #dae2df}.enumgrid div{background:#f7f9f8;padding:5px 9px;overflow-wrap:anywhere}.enumgrid span,.ops th span{display:block;color:#60756f;font-size:12px}.enumgrid b{font-weight:550;font-size:13px}.ops{border-collapse:collapse;width:100%;table-layout:fixed}.ops th,.ops td{padding:8px 9px;text-align:left;vertical-align:top;border-top:1px solid #dae2df}.ops th{width:18%;font-weight:600}.ops thead th{background:#edf3f0;color:#455853}.ops th:last-child,.ops td:last-child{width:61px}.ops tbody tr:nth-child(even){background:#fafcfb}dl{margin:0;display:grid;grid-template-columns:minmax(105px,auto) 1fr;gap:2px 12px}dt{color:#526863}dd{margin:0;overflow-wrap:anywhere}.kv b{font-weight:550;color:#4d615a}.kv span{display:inline}.unknown{color:#69776e}.warn{color:#905b1b}details{margin:3px 0}summary{cursor:pointer;color:#376658;font-size:13px}details>div{margin:6px 0 6px 9px}.audit,.rawlinks{margin-top:12px}.rawlinks{font-size:12px;overflow-wrap:anywhere}.captions{margin-top:6px}.compact{font-size:14px}@media(max-width:740px){main{padding:16px 8px}.twocol{grid-template-columns:1fr;gap:0}.twocol img{max-height:410px}section{padding:10px}.ops th,.ops td{padding:5px}.ops th{width:23%}dl{grid-template-columns:1fr;gap:0}dd{margin-bottom:4px}.index img{height:70px}}@media print{.index,.sectionhead>a,figcaption{display:none}body,section{background:white}section{break-before:page;border:none}main{padding:0}details{display:block}.twocol{grid-template-columns:30% 1fr}}
"""


def build(root):
    root = root.resolve()
    summary = root / "结果汇总.json"
    rows = sorted(
        validate_inputs(read_json(summary)["assets"]), key=lambda a: a["number"]
    )
    nums = [a["number"] for a in rows]
    manifest = root / "inputs.json"
    if manifest.is_file():
        expected = validate_inputs(read_json(manifest))

        def identity(row):
            return row["number"], row["filename"], row["asset_id"]

        if set(map(identity, expected)) != set(map(identity, rows)):
            raise ValueError("inputs.json 与结果汇总的原图清单不一致。")
    originals = [original_for(root, a) for a in rows]
    previews = [make_preview(root, a, p) for a, p in zip(rows, originals, strict=True)]
    index = "".join(
        f'<a href="#img-{n}"><img loading="lazy" src="{href(p, root)}" alt=""><strong>{n}</strong></a>'
        for n, p in zip(nums, previews, strict=True)
    )
    numbers = set(nums)
    sections = "".join(
        reading(
            a,
            n,
            root,
            p,
            originals[i],
            numbers,
            nums[i - 1] if i else None,
            nums[i + 1] if i + 1 < len(nums) else None,
        )
        for i, (a, n, p) in enumerate(zip(rows, nums, previews, strict=True))
    )
    intro = "点选编号查阅原图、模型草稿、回图证据与人工复核项。本批尚待审片人签核。测量值显示四位有效数字，原始 JSON 保留完整精度和长向量。"
    title = f"冷启动逐图审阅 · {len(rows)} 张原图"
    output = root / "逐图审阅.html"
    gallery_css = ".evidence{display:grid;grid-template-columns:repeat(auto-fit,minmax(108px,1fr));gap:7px}.evidence a{border:1px solid #dce3e0;border-radius:5px;overflow:hidden;color:#355b50;text-decoration:none;text-align:center}.evidence img{display:block;width:100%;height:103px;object-fit:contain;background:#edf0ee}.evidence b{font-size:12px;line-height:22px}"
    gallery_css += " .zoomcards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(225px,100%),1fr));gap:8px}.zoomcard{display:grid;grid-template-columns:95px 1fr;align-items:start;border:1px solid #d8e2dd;border-radius:5px;overflow:hidden}.zoomcard img{display:block;width:100%;height:100px;object-fit:contain;background:#edf0ee}.zoomcard div{min-width:0;padding:5px 7px;font-size:12px;overflow-wrap:anywhere}.zoomcard small,.subtle{color:#586963}.zoomcard .yes{color:#256048}.zoomcard .no{color:#815328}.subtle{font-size:13px;margin-bottom:6px}"
    toplinks = "　".join(
        filter(
            None,
            [
                link(summary, root, "完整结果 JSON"),
                link(manifest, root, "原图清单"),
                link(root / "本批结果与需人工确认.md", root, "本批结果与人工确认"),
                link(root / "人工核对" / "独立读图记录.md", root, "独立读图笔记"),
            ],
        )
    )
    output.write_text(
        f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{CSS}{gallery_css}</style><main><header id="index"><h1>{title}</h1><p>{intro}</p><div class="toplinks">{toplinks}</div></header><nav class="index" aria-label="{len(rows)} 张参考图索引">{index}</nav>{sections}</main></html>',
        "utf8",
    )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        required=True,
        help="包含结果汇总.json 和 input/ 原图的审阅目录",
    )
    print(build(p.parse_args().root.resolve()))
