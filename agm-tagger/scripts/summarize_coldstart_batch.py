"""Assemble review records from exported evidence. No signed human decisions are generated."""
import argparse
import math
import re
from pathlib import Path

from agm_tagger.coldstart_io import read_json as load, validate_inputs, write_json_once
from agm_tagger.models.probes import L1OperatorOutput
from agm_tagger.models.workflow import ContentCall, EnumCall


def terms(text, chinese, english):
    return [s for s in chinese.split() if s in text] + [
        s for s in english.split("|") if re.search(r"\b" + re.escape(s) + r"\b", text, re.I)]


def check_rules(ops, content, enums, review):
    cap = review["proposed_caption"]
    optical = content["caption_optical_structured"]
    mono = ops["OP-01"].get("payload", {}).get("is_monochrome_hard")
    colors = terms(cap, "红色 粉色 蓝色 黄色 紫色 青色 金色 棕色 橙色 绿色 银色 暖色 冷色 肤色 金发 红发 蓝眼 碧眼 红唇", "red|pink|blue|yellow|purple|green|cyan|gold|golden|brown|orange|blonde")
    style = terms(cap, "电影感 颗粒 暖光 冷光 滤镜 虚化 模糊 复古 散景 暗调 慢门 拖影 霓虹光 柔焦 浅景深 光影 明暗对比 黑白摄影 逆光", "cinematic|bokeh|film grain|warm light|moody|neon|blur|vintage")
    dark = terms(optical, "暗调 低调照明 极暗 漆黑", "dimly-lit|dark noir|pitch dark|low-key")
    luma = ops["OP-03"].get("payload", {}).get("luma_percentiles", {}).get("p50")
    motion = ops["OP-02"].get("payload", {}).get("motion_class")
    frozen = enums.get("motion_class") == "frozen_crisp" or bool(terms(optical, "锐利凝固 锐利冻结", "razor sharp frozen"))
    hands = ops["OP-07"]["payload"]["hands"]
    flagged = [h["hand_idx"] for h in hands if h["hand_visibility_state"] in (
        "0_TYPE_A_TOPOLOGY_ERROR", "0_CHEAT_SELECTIVE_HAND_BLUR")]
    def test(hit, evidence):
        return {"status": "BLOCK_TO_HUMAN" if hit else "未触发", "evidence": evidence}
    def measured(value, hit, op, evidence):
        if value is None:
            return {"status": "缺少测量", "evidence": {op: ops[op].get("message", "未取得测量值")}}
        return test(hit, evidence)
    r5 = test(flagged, {"命中手": flagged})
    if not flagged and (not hands or any(h["hand_visibility_state"] is None for h in hands)):
        r5 = {"status": "需人工判断", "evidence": "当前关键点路线未给出拓扑或选择性糊手的核准状态"}
    rewrite_check = review.get("rewrite_check", {})
    rewrite_needs_review = (rewrite_check.get("requires_human") is True
                            or rewrite_check.get("status", "").startswith("C-08_"))
    return {
        "C-01": measured(mono, mono and colors, "OP-01", {"黑白": mono, "颜色词表命中": colors}),
        "C-02": test(style, {"内容句禁词表命中": style}),
        "C-03": measured(luma, luma is not None and luma > .65 and dark, "OP-03", {"亮度中位数": luma, "暗调词": dark}),
        "C-04": measured(motion, motion == "directional_shutter_drag" and frozen, "OP-02",
                         {"探针": motion, "VLM": enums.get("motion_class")}),
        "C-05": r5,
        "C-06": {"status": "未校准", "evidence": ops["OP-11"]["payload"]},
        "C-07": {"status": "不适用", "evidence": "本批是独立原图，没有生成图与条件参考图的配对"},
        "C-08": test(len(review["rejected"]) >= 2 or len(cap.strip()) < 15 or rewrite_needs_review,
                     {"未通过回图的词": review["rejected"], "删词后字数": len(cap.strip()),
                      "改写检查": rewrite_check.get("status"), "改写需要人工": rewrite_needs_review}),
    }


def review_items(row, notes, extra, ops, ground, review, receipt, rules):
    items = ([notes["requires_review"]] if notes.get("requires_review") else []) + list(extra)
    if not ground["entities"]:
        items.append("模型没有提名可回图核查的实体，请确认内容句与原图相符。")
    missing = [op for op, report in ops.items() if report.get("status") == "unavailable"]
    if missing:
        items.append("以下测量不可用，请查看原始错误：" + "、".join(missing))
    if rules["C-08"]["evidence"]["改写需要人工"]:
        items.append("删词改写需核对整句，请并排检查初稿、未获支持的词和模型候选稿。")
    if receipt["disagreements"]:
        items.append("同一模型在翻转及温度扰动后改判的字段：" + "、".join(receipt["disagreements"]) + "。两次原始值见一致性检查。")
    if review["rejected"]:
        items.append("未获回图支持的词：" + "、".join(review["rejected"]) + "。对照原句与删词稿，确认是否删掉可见物件。")
    if review["uncertain"]:
        items.append("局部证据不足或复检未完成：" + "、".join(review["uncertain"]))
    flags = [k for k,v in rules.items() if v["status"] == "BLOCK_TO_HUMAN"]
    if flags:
        items.append("确定性规则要求拦截：" + "、".join(flags) + "。详见规则结果。")
    for e in ground["direct"] + ground["zoom"]:
        x1,y1,x2,y2=e["bbox_norm"]
        matched = e.get("matched_tokens", "").strip().lower()
        if matched and matched != e.get("detector_query", e["phrase"]).strip().lower():
            items.append(f"查询 {e['phrase']} 时检测器只匹配到 {matched}，应复核完整短语的限定词。")
        if (x2-x1)*(y2-y1) > .85 and e["phrase"] not in {"person","model","woman","man","background"}:
            items.append(f"{e['phrase']} 的候选框占全图超过 85%，请确认是否框到了所指物件。")
    if ops["OP-12"]["payload"]["ocr_boxes"]:
        items.append("有 OCR 候选，需核对是否为真实字形，以及与署名、水印、服装图案的关系。")
    return list(dict.fromkeys(items))


def nearby(rows):
    for op,field,metric in (("OP-08","ada_dinov2_vec","L2"),("OP-09","pos_free_style_vec","cosine"),
                            ("OP-10","sscd_copy_vec","cosine"),("OP-10","bg_scene_vec","cosine")):
        vectors = {r["number"]:r["ops"][op]["payload"][field] for r in rows}
        versions = {r["number"]:r["ops"][op]["payload"].get("backend_version") for r in rows}
        for r in rows:
            a = vectors[r["number"]]
            scores = []
            for n,b in vectors.items():
                if n == r["number"] or len(a) != len(b) or versions[n] != versions[r["number"]]:
                    continue
                if metric == "L2":
                    distance = math.dist(a, b)
                else:
                    norms = math.hypot(*a) * math.hypot(*b)
                    if not norms:
                        continue
                    distance = sum(i*j for i,j in zip(a,b,strict=True)) / norms
                scores.append((distance,n))
            if not scores:
                continue
            val,other = (min if metric == "L2" else max)(scores)
            r["批内近邻"][field] = {"编号":other, "度量":metric, "数值":val}


def validate_decisions(row, content, receipt, review, ground, zoom, enums, flipped):
    n = row["number"]
    if (ground["number"] != n or any(r["asset_id"] != row["asset_id"] for r in (receipt, review))
            or receipt["filename"] != row["filename"] or review["original_caption"] != content["caption_destylized_pure"]):
        raise ValueError(f"{n}: review does not belong to this input or draft")
    if (ground.get("original_candidates", content["candidate_entities"]) != content["candidate_entities"]
            or ground["no_box"] != review["no_box"] or ground["direct"] != review["direct"]):
        raise ValueError(f"{n}: entity routing changed since review")
    entities = {e["phrase"].strip().lower().rstrip(".") for e in content["candidate_entities"]}
    if set(ground["entities"]) != entities:
        raise ValueError(f"{n}: route differs from draft entity list")
    if review["boxes"] != zoom["boxes"] or len(review["boxes"]) != len(ground["zoom"]):
        raise ValueError(f"{n}: missing or mismatched zoom decisions")
    accepted = {d["phrase"] for d in ground["direct"]}
    uncertain = set()
    for result, expected in zip(review["boxes"], ground["zoom"], strict=True):
        if any(result.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{n}: zoom decision refers to a different box")
        visible = result["visible"]
        if visible is True:
            accepted.add(result["phrase"])
        elif visible is None:
            uncertain.add(result["phrase"])
        elif visible is not False:
            raise ValueError(f"{n}: invalid visibility judgment")
    for name, expected in (("accepted", accepted), ("uncertain", uncertain-accepted),
                           ("rejected", entities-accepted-uncertain)):
        if len(review[name]) != len(expected) or set(review[name]) != expected:
            raise ValueError(f"{n}: inconsistent {name} entities")
    def comparable(v):
        return sorted(v) if isinstance(v, list) else v
    changed = {k: {"original": v, "flip": flipped[k]} for k, v in enums.items()
               if comparable(v) != comparable(flipped[k])}
    if changed != receipt["disagreements"]:
        raise ValueError(f"{n}: inconsistent flip receipt")


def optional_index(path):
    if not path.is_file():
        return {}
    rows = load(path)
    indexed = {int(row["id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"duplicate image number in {path}")
    return indexed


def summarize(root):
    images = validate_inputs(load(root/"inputs.json"))
    sources_path = root/"人工核对/原图索引.json"
    sources = optional_index(sources_path)
    notes = optional_index(root/"人工核对/独立读图记录.json")
    extra = load(root/"实际输出复核.json") if (root/"实际输出复核.json").is_file() else {}
    failure_path = root/"原始输出/首次删词故障与回执.json"
    first_rewrites = load(failure_path) if failure_path.is_file() else {}
    routing = load(root/"routes.json")["assets"]
    if set(routing) != {row["asset_id"] for row in images}:
        raise ValueError("routes.json and inputs.json describe different batches")
    rows = []
    for row in images:
        n = row["number"]
        if sources_path.is_file() and row["asset_id"] != sources.get(n, {}).get("asset_id"):
            raise ValueError(f"{n}: local and cloud input mismatch")
        p = root/"原始输出"/str(n)
        ops = {f"OP-{i:02}":load(p/f"OP-{i:02}.json") for i in range(1,13)}
        for op, report in ops.items():
            if report.get("status") != "unavailable":
                L1OperatorOutput.model_validate(report)
                if report["operator_id"] != op:
                    raise ValueError(f"{n}: {op} data belongs to a different operator")
            elif op not in {"OP-01", "OP-02", "OP-03"} or not report.get("message"):
                raise ValueError(f"{n}: unsupported unavailable report for {op}")
        content = ContentCall.model_validate(load(p/"vlm-content.json")).model_dump()
        enums = EnumCall.model_validate(load(p/"vlm-enum.json")).model_dump()
        receipt, review = load(p/"vlm-receipt.json"), load(p/"vlm-review.json")
        ground = routing[row["asset_id"]]
        flipped = EnumCall.model_validate(load(p/"vlm-enum_flip.json")).model_dump()
        validate_decisions(row, content, receipt, review, ground, load(p/"vlm-zoom.json"), enums, flipped)
        rules = check_rules(ops,content,enums,review)
        note = notes.get(n, {})
        items = review_items(row,note,extra.get(str(n),[]),ops,ground,review,receipt,rules)
        first = first_rewrites.get(str(n))
        if first:
            items.append(f"曾经出现删词异常，首份候选为“{first['proposed_caption']}”。请对照回执签核本次候选。")
        rows.append({**row, "ops":ops, "content":content, "enums":enums,
                     "caption_edit_delta":None, "final_caption":review["proposed_caption"],
                     "routes":ground, "zoom":review, "consistency":receipt, "rules":rules,
                     "first_rewrite_failure":first, "review_items":items,
                     "独立读图":note.get("visible"), "批内近邻":{}, "status":"NEEDS_EXPERT_REVIEW"})
    nearby(rows)
    return {"assets": rows}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Directory containing the exported inputs.json and reports")
    cli.add_argument("--output", type=Path, help="A new JSON file; defaults to ROOT/结果汇总.json")
    args = cli.parse_args()
    target = args.output or args.root/"结果汇总.json"
    write_json_once(target, summarize(args.root))
    print(target)


if __name__ == "__main__":
    main()
