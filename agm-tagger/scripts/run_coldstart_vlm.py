"""Run the two cold-start calls and grounded visual review against a loopback OpenAI-compatible server."""
import argparse
import base64
import hashlib
import io
import json
import math
import re
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib import error, request
from urllib.parse import urlparse

from PIL import Image, ImageOps
import yaml
from pydantic import StrictBool, ValidationError

from agm_tagger.coldstart_io import validate_inputs
from agm_tagger.models import ContentCall, EnumCall
from agm_tagger.models.common import ContractModel, Text


class ZoomCall(ContractModel):
    visible: StrictBool | None
    evidence_cn: Text


class RewriteCall(ContractModel):
    caption_destylized_pure: Text


class CacheMismatch(ValueError):
    """Prior results must not be relabelled as a new inference."""


def blob(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode("utf8")
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(payload)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def jpeg(image, side=None):
    image = image.copy()
    if side:
        image.thumbnail((side, side), Image.Resampling.LANCZOS)
    result = io.BytesIO()
    image.save(result, "JPEG", quality=93)
    return result.getvalue()


def validated_answer(answer, output, local_json):
    if not local_json:
        return output.model_validate_json(answer).model_dump(mode="json")
    # Some reasoning-mode responses include a short preface or a code fence.
    # Accept exactly one valid decision. Never archive extra prose.
    decoder = json.JSONDecoder()
    objects = []
    for i, character in enumerate(answer):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(answer[i:])
            decision = output.model_validate(value).model_dump(mode="json")
        except (ValueError, TypeError):
            continue
        objects.append(decision)
    if len(objects) != 1:
        raise ValueError(f"expected one valid decision object, found {len(objects)}")
    return objects[0]


def validate_rewrite(value, original, rejected):
    if not re.search(r"[\u4e00-\u9fff]{2}", value) or len(value.strip()) < min(6, len(original.strip())):
        raise ValueError("C-08: rewrite is an incomplete Chinese caption")
    if value[-1] not in "。！？；.!?":
        raise ValueError("C-08: rewrite is missing sentence-final punctuation")
    if any(word in value for word in rejected if re.search(r"[\u4e00-\u9fff]", word) and word in original):
        raise ValueError("C-08: a rejected source term remains")
    if len(set(value) & set(original)) < min(4, len(set(original))):
        raise ValueError("C-08: rewrite has insufficient source wording")


def apply_source_spans(source, spans):
    positions = []
    for span in spans:
        if not isinstance(span, str) or not span or source.count(span) != 1:
            raise ValueError("C-08: supplied source span must occur exactly once")
        start = source.index(span)
        positions.append((start, start + len(span)))
    end = 0
    kept = []
    for start, stop in sorted(positions):
        if start < end:
            raise ValueError("C-08: supplied source spans overlap")
        kept.append(source[end:start])
        end = stop
    return "".join(kept) + source[end:]


def call(args, folder, name, system, data, images, output, *, thinking=False, temperature=0.0):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (name + ".json")
    receipt = folder / (name + ".receipt.json")
    schema = output.model_json_schema()
    item = {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(img).decode("ascii")}}
        for img in images
    ] + [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}]}
    req = {
        "model": args.model, "messages": [{"role":"system","content":system}, item],
        "temperature": temperature, "seed": args.seed, "max_tokens": 1152 if thinking else 900,
        "chat_template_kwargs":{"enable_thinking":thinking},
        "response_format":{"type":"json_schema","json_schema":{"name":output.__name__,"schema":schema,"strict":True}},
    }
    local_json = thinking or output is RewriteCall
    if thinking:
        req["thinking_token_budget"] = 512
        # Qwen's reasoning parser and schema-constrained decoding can loop on
        # whitespace after a valid field. Validate its ordinary answer locally.
        req.pop("response_format")
        req["repetition_penalty"] = 1.08
        req["temperature"] = 0.1
        req["messages"][0]["content"] += ' Return EXACTLY one compact JSON object with visible (true, false or null) and evidence_cn (one short Chinese sentence).'
    elif output is RewriteCall:
        req.pop("response_format")
        req["temperature"] = 0.1
        req["repetition_penalty"] = 1.04
        req["messages"][0]["content"] += ' Return exactly {"caption_destylized_pure":"..."} with a complete Chinese sentence ending in 。. Copy surviving source clauses verbatim. If the rejected concepts have no matching wording, copy the entire source caption unchanged.'
    key = sha(blob(req))
    if path.is_file() and receipt.is_file():
        old = read(receipt)
        if old.get("base_request_sha256",old.get("request_sha256")) != key or sha(path.read_bytes()) != old["output_sha256"]:
            raise CacheMismatch("preexisting inference differs; use a fresh --out directory: "+str(path))
        return output.model_validate(read(path)).model_dump(mode="json")
    start = time.monotonic()
    errors = []
    for i in range(3):
        try:
            effective = json.loads(blob(req))
            if i and thinking:
                effective["temperature"] = .18
            if i and output is RewriteCall:
                effective["temperature"] = .15 * i
                effective["messages"][0]["content"] += " A previous reply failed. Check the complete sentence, preserve the original facts and remove only unsupported source mentions."
            if i and output is EnumCall:
                # An unbounded enumeration list may repeat a value until the token limit.
                for field in ("framing_grammar","material_light_interactions"):
                    for variant in effective["response_format"]["json_schema"]["schema"]["properties"][field]["anyOf"]:
                        if variant.get("type") == "array":
                            variant["maxItems"] = len(variant["items"]["enum"])
                effective["messages"][0]["content"] += " Write compact JSON. Each distinct enum value may appear at most once. Stop after the closing brace."
                effective["repetition_penalty"] = 1.05
                effective["temperature"] = .15 if i==2 else temperature
                effective["max_tokens"] = 1250
            body = blob(effective)
            url = args.endpoint.rstrip("/") + "/chat/completions"
            with request.urlopen(request.Request(url, data=body, headers={"Content-Type":"application/json"}), timeout=330) as response:
                result = json.load(response)
            choice = result["choices"][0]
            if choice["finish_reason"] != "stop":
                # Only persist visible answer text. Never store provider reasoning traces.
                write(folder/(name+f".incomplete-{i+1}.json"), {"finish_reason":choice["finish_reason"],
                      "answer":None if thinking else choice["message"].get("content"), "request_sha256":sha(body)})
                raise ValueError("incomplete JSON, finish_reason="+str(choice["finish_reason"]))
            parsed = validated_answer(choice["message"].get("content") or "", output, local_json)
            if output is RewriteCall:
                try:
                    value=parsed["caption_destylized_pure"]
                    validate_rewrite(value, data["original_caption"], data["unsupported_entities"])
                    if "remove_exactly_these_source_spans" in data and value != apply_source_spans(data["original_caption"],data["remove_exactly_these_source_spans"]):
                        raise ValueError("C-08: output changes words outside the approved deletion spans")
                except ValueError as invalid:
                    write(folder/(name+f".gate-failure-{i+1}.json"), {"proposal":parsed,"gate":str(invalid),"request_sha256":sha(body)})
                    raise
            write(path, parsed)
            write(receipt, {"model":result["model"], "backend":args.backend, "prompt_version":args.prompts["version"],
                  "base_request_sha256":key, "request_sha256":sha(body), "prompt_sha256":sha(effective["messages"][0]["content"].encode("utf8")), "input_sha256":[sha(x) for x in images],
                  "schema_sha256":sha(blob(effective.get("response_format",{}).get("json_schema",{}).get("schema",schema))), "context_sha256":sha(blob(data)), "output_sha256":sha(path.read_bytes()),
                  "json_validation":"local_schema" if local_json else "guided_and_local_schema",
                  "usage":result.get("usage"), "elapsed_s":round(time.monotonic()-start,2), "thinking_enabled":thinking,
                  "temperature":effective["temperature"], "max_tokens":effective["max_tokens"], "seed":args.seed, "errors_before_success":errors})
            return parsed
        except (ValueError,KeyError,OSError) as exc:
            detail = (exc.read().decode(errors="replace")[:800] if isinstance(exc,error.HTTPError) else str(exc))
            if isinstance(exc, ValidationError):
                detail = json.dumps(exc.errors(include_input=False,include_url=False),ensure_ascii=False,default=str)
            errors.append(detail)
            if i==0: time.sleep(1)
    raise RuntimeError(f"{name}: {errors}")


def evidence_for(root, digest):
    cpu_path = root/"cpu"/"records"/digest[:2]/digest/"result.json"
    cpu = read(cpu_path)
    if cpu.get("asset_id") != "sha256:" + digest:
        raise ValueError(f"CPU evidence asset does not match {digest}")
    observed = {r["operator_id"]:r["payload"] for r in cpu["reports"]}
    observed["unavailable"] = cpu.get("unavailable", {})
    for op in ("OP-04","OP-05","OP-11"):
        rep = root/"l1"/digest/op/"report.json"
        if not rep.is_file():
            raise FileNotFoundError(rep)
        observed[op] = {k:v for k,v in read(rep)["payload"].items()
                        if not (k.endswith("uri") or k.endswith("webp"))}
    return observed


def draft(args, path, digest, folder, image):
    evidence = evidence_for(args.root, digest)
    evidence["image_size"] = list(image.size)
    img = jpeg(image, 1008)
    content = call(args,folder,"content",args.prompts["content"],{"measurements":evidence},[img],ContentCall)
    write(folder/"evidence.json",evidence)
    fields = call(args,folder,"enum",args.prompts["enum"],{"measurements":evidence},[img],EnumCall)
    flip = json.loads(json.dumps(evidence))
    for row in flip.values():
        if isinstance(row, dict) and row.get("dominant_blur_angle_deg") is not None:
            row["dominant_blur_angle_deg"] = (180 - row["dominant_blur_angle_deg"]) % 180
    alt = call(args,folder,"enum_flip",args.prompts["enum"],{"measurements":flip},
               [jpeg(ImageOps.mirror(image),1008)],EnumCall,temperature=.3)
    disagreements = {}
    for k,v in fields.items():
        other = alt[k]
        if (sorted(v) if isinstance(v,list) else v) != (sorted(other) if isinstance(other,list) else other):
            disagreements[k] = {"original":v,"flip":other}
    write(folder/"receipt.json",{"asset_id":"sha256:"+digest,"filename":path.name,
          "caption_edit_delta":None,"edit_delta_reason":"unpaired_reference",
          "disagreement_score":1.0 if disagreements else 0.0, "disagreements":disagreements})
    return list(dict.fromkeys(e["phrase"].strip().lower().rstrip(".") for e in content["candidate_entities"]))


def crop_zoom(image, box):
    x1,y1,x2,y2 = box
    dx=(x2-x1)*.075; dy=(y2-y1)*.075
    bounds=(max(0,math.floor((x1-dx)*image.width)),max(0,math.floor((y1-dy)*image.height)),
            min(image.width,math.ceil((x2+dx)*image.width)),min(image.height,math.ceil((y2+dy)*image.height)))
    region=image.crop(bounds)
    if region.width <= 0 or region.height <= 0:raise ValueError("empty detail crop")
    region=region.resize((2*region.width,2*region.height),Image.Resampling.LANCZOS)
    return jpeg(region),bounds


def checked_deletion(args, digest, folder, thumbnail, original, rejected):
    if not rejected:
        return original, {"status": "no_rejected_concepts", "requires_human": False}
    directive = getattr(args, "deletion_spans", {}).get("sha256:" + digest)
    if directive is None:
        return original, {"status": "needs_source_span_review", "requires_human": True,
                          "original_caption_sha256": sha(original.encode("utf8"))}
    if not isinstance(directive, dict) or directive.get("original_caption_sha256") != sha(original.encode("utf8")):
        raise ValueError("C-08: deletion directive must match the UTF-8 hash of this exact caption")
    terms = directive.get("rejected")
    spans = directive.get("remove_exactly")
    if not isinstance(terms, list) or sorted(terms) != rejected or not isinstance(spans, list):
        raise ValueError("C-08: deletion directive must specify current rejected terms and literal deletion spans")
    expected = apply_source_spans(original, spans)
    gate = {"original_caption_sha256": directive["original_caption_sha256"],
            "source_spans_selected_for_this_run": spans, "requires_human": True}
    if not spans:
        return original, {**gate, "status": "reviewer_requested_keep_original"}
    data = {"original_caption": original, "unsupported_entities": rejected,
            "remove_exactly_these_source_spans": spans,
            "instruction": "Copy the source sentence exactly, omitting only the literal spans listed. Preserve every other character."}
    # A revised approval has its own receipt. Earlier proposals remain auditable.
    name = "rewrite_source_spans_" + sha(blob(data))[:16]
    try:
        proposal = call(args, folder, name, args.prompts["rewrite"], data, [thumbnail], RewriteCall)["caption_destylized_pure"]
        validate_rewrite(proposal, original, rejected)
        if proposal != expected:
            raise ValueError("C-08: output changes words outside the approved deletion spans")
    except CacheMismatch:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        return original, {**gate, "status": "C-08_needs_whole_caption_review", "error": str(exc)}
    return proposal, {**gate, "status": "model_verified_exact_source_deletion", "model_proposal": proposal}


def review(args, path, digest, folder, image, route):
    boxes, thumbnail = [],jpeg(image,512)
    def norm(phrase):
        return phrase.strip().lower().rstrip(".")
    visible = {norm(e["phrase"]) for e in route["direct"]}
    uncertain = set()
    for i, entry in enumerate(route["zoom"]):
        img, bounds = crop_zoom(image, entry["bbox_norm"])
        try:
            decision = call(args, folder/"zoom", f"box-{i:03d}",args.prompts["zoom"],
                        {"phrase":entry["phrase"], "detector_query":entry.get("detector_query",entry["phrase"]),
                         "box_in_full_frame":entry["bbox_norm"]},[thumbnail,img],ZoomCall,thinking=True)
        except CacheMismatch:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            decision = {"visible":None, "evidence_cn":"推理未完成，保留待人工。", "error":str(exc)}
        boxes.append({**entry,**decision,"expanded_crop_xyxy_px":bounds})
        if decision["visible"] is True: visible.add(norm(entry["phrase"]))
        if decision["visible"] is None: uncertain.add(norm(entry["phrase"]))
    content=read(folder/"content.json")
    original=content["caption_destylized_pure"]
    candidates={norm(e["phrase"]) for e in content["candidate_entities"]}
    accounted = {norm(e["phrase"]) for e in [*route["direct"], *route["zoom"]]} | {norm(p) for p in route["no_box"]}
    if accounted != candidates:
        raise ValueError("detector routes do not cover the current draft's candidates")
    rejected=sorted(candidates-visible-uncertain)
    clean, rewrite_check = checked_deletion(args, digest, folder, thumbnail, original, rejected)
    report = {"asset_id":"sha256:"+digest,"boxes":boxes,"direct":route["direct"],
              "accepted":sorted(visible),"rejected":rejected,"uncertain":sorted(uncertain-visible),
              "no_box":route["no_box"],"original_caption":original,"proposed_caption":clean,
              "rewrite_check":rewrite_check,"caption_edit_delta":None}
    prior = folder/"review.json"
    if prior.is_file():
        previous = read(prior)
        if previous != report:
            write(folder/"review-history"/(sha(blob(previous))+".json"), previous)
    write(folder/"zoom.json", {"boxes":boxes})
    write(prior,report)
    failures = {b["box_id"]: b["error"] for b in boxes if b.get("error")}
    if "error" in rewrite_check:
        failures["rewrite"] = rewrite_check["error"]
    return failures


def batch_assets(root, numbers):
    rows = validate_inputs(read(root / "inputs.json"))
    by_number = {row["number"]: (root/"input"/row["filename"], row["asset_id"][7:]) for row in rows}
    if numbers is not None and (len(numbers) != len(set(numbers)) or set(numbers) - by_number.keys()):
        raise ValueError("requested numbers are duplicated or missing from inputs.json")
    selected = sorted(by_number if numbers is None else numbers)
    return by_number, selected


def verify_draft(folder, digest):
    if read(folder/"receipt.json")["asset_id"] != "sha256:" + digest:
        raise ValueError("completed draft belongs to a different image")
    for name in ("content", "enum", "enum_flip"):
        output = folder/(name+".json")
        if sha(output.read_bytes()) != read(folder/(name+".receipt.json"))["output_sha256"]:
            raise CacheMismatch(f"draft output differs from the model receipt: {output}")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("draft","review"))
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--prompts",type=Path,default=Path(__file__).resolve().parents[1]/"configs/prompts/qwen35-coldstart.yaml")
    ap.add_argument("--endpoint",default="http://127.0.0.1:18735/v1")
    ap.add_argument("--model",default="Qwen/Qwen3.5-9B")
    ap.add_argument("--backend",default="vllm")
    ap.add_argument("--numbers",nargs="+",type=int,help="Process only the listed numbers from inputs.json")
    ap.add_argument("--deletion-spans", type=Path, help="Review only: explicit literal deletion spans keyed by asset SHA-256")
    ap.add_argument("--seed", type=int, default=130140, help="Fixed inference seed recorded in every model receipt")
    args=ap.parse_args()
    if urlparse(args.endpoint).hostname not in {"127.0.0.1","localhost","::1"}:ap.error("internal reference photos require a local endpoint")
    args.prompts=yaml.safe_load(args.prompts.read_text("utf8"))
    out=args.out or args.root/"vlm"
    if args.mode != "review" and args.deletion_spans is not None:
        ap.error("--deletion-spans applies only to review")
    args.deletion_spans=read(args.deletion_spans) if args.deletion_spans is not None else {}
    try:
        manifest, selected = batch_assets(args.root, args.numbers)
        asset_ids = {"sha256:"+digest for _,digest in manifest.values()}
        if not isinstance(args.deletion_spans, dict) or args.deletion_spans.keys() - asset_ids:
            raise ValueError("deletion directive keys must be full asset IDs from inputs.json")
    except (ValueError, KeyError, OSError, TypeError) as exc:
        ap.error(str(exc))
    routes=read(args.root/"ground/routes.json")["assets"] if args.mode=="review" else {}
    failures={}
    for number in selected:
        path, digest = manifest[number]
        folder=out/digest
        try:
            if sha(path.read_bytes()) != digest:
                raise ValueError(f"input file hash differs from inputs.json: {path.name}")
            with Image.open(path) as im:image=ImageOps.exif_transpose(im).convert("RGB")
            if args.mode=="draft":
                draft(args,path,digest,folder,image)
            else:
                verify_draft(folder, digest)
                failed_boxes=review(args,path,digest,folder,image,routes["sha256:"+digest])
                if failed_boxes:
                    failures[path.name]=failed_boxes
                    print(path.name,args.mode,"unresolved decisions",len(failed_boxes),flush=True)
                    continue
            print(path.name,args.mode,"ok",flush=True)
        except Exception as exc:
            failures[path.name]=str(exc)
            print(path.name,args.mode,"error",str(exc),flush=True)
    if args.mode == "draft":
        # Rebuild across completed assets so a targeted retry does not erase the other queries.
        phrases = {}
        for path, digest in manifest.values():
            folder = out/digest
            if path.name in failures or not (folder/"receipt.json").is_file():
                continue
            content = read(folder/"content.json")
            phrases["sha256:"+digest] = list(dict.fromkeys(
                e["phrase"].strip().lower().rstrip(".") for e in content["candidate_entities"]))
        write(out/"phrases.json",phrases)
    write(out/(args.mode+"-status.json"),{"selected":len(selected),"numbers":selected,"failures":failures})
    return int(bool(failures))


if __name__=="__main__":
    sys.exit(main())
