from pathlib import Path
import importlib.util
import io
from types import SimpleNamespace
import sys

import pytest
from PIL import Image


path = Path(__file__).resolve().parents[2] / "scripts/run_coldstart_vlm.py"
spec=importlib.util.spec_from_file_location("run_coldstart_vlm",path)
vlm=importlib.util.module_from_spec(spec)
spec.loader.exec_module(vlm)


def test_zoom_accepts_one_valid_object_after_a_preface():
    answer = '{"visible":true,"evidence_cn":"裁图中有条纹织物。"}'
    expected = {"visible": True, "evidence_cn": "裁图中有条纹织物。"}
    assert vlm.validated_answer("判断如下。\n```json\n" + answer + "\n```", vlm.ZoomCall, True) == expected
    with pytest.raises(ValueError, match="found 2"):
        vlm.validated_answer(answer + "\n" + answer, vlm.ZoomCall, True)


def test_sentence_gate_catches_one_character_and_undeleted_source_term():
    source="一个人坐在沙发上举起双手。"
    for candidate in ("盘","A",source):
        with pytest.raises(ValueError, match="C-08"):
            vlm.validate_rewrite(candidate,source,["沙发"])
    vlm.validate_rewrite("一个人举起双手。",source,["沙发"])


def test_zoom_uses_display_pixels_and_keeps_bounds():
    im=Image.new("RGB",(200,100))
    content,bounds=vlm.crop_zoom(im,(.0,.2,.5,.8))
    assert bounds==(0,15,108,85)
    with Image.open(io.BytesIO(content)) as crop:
        assert crop.size==(216,140)


def test_review_keeps_positive_box_and_preserves_unknown(tmp_path,monkeypatch):
    im=Image.new("RGB",(160,200))
    vlm.write(tmp_path/"content.json",{"caption_destylized_pure":"人物旁有一个包","candidate_entities":[
        {"phrase":p,"region_hint":"中间"} for p in ("person","bag","jacket","earring")]})
    def pred(args,folder,name,system,data,images,output,**opts):
        if output is vlm.ZoomCall:
            assert opts["thinking"] and len(images)==2
            return {"visible":None if data["phrase"]=="earring" else False, "evidence_cn":"轮廓疑似被遮挡"}
        assert data["unsupported_entities"]==["bag","jacket"]
        return {"caption_destylized_pure":"人物"}
    monkeypatch.setattr(vlm,"call",pred)
    args=SimpleNamespace(prompts={"zoom":"","rewrite":""})
    def candidate(i,p):return {"box_id":i,"phrase":p,"bbox_norm":[.1,.1,.5,.6],"conf":.45}
    vlm.review(args,path,"d"*64,tmp_path,im,{"direct":[{"phrase":"person"}],
        "zoom":[candidate(1,"person"),candidate(2,"bag"),candidate(3,"earring")],"no_box":["jacket"]})
    result=vlm.read(tmp_path/"review.json")
    assert result["accepted"]==["person"] and result["uncertain"]==["earring"]
    assert result["rejected"]==["bag","jacket"] and result["caption_edit_delta"] is None
    assert result["proposed_caption"] == "人物旁有一个包"
    assert result["rewrite_check"]["requires_human"] is True
    assert len(vlm.read(tmp_path/"zoom.json")["boxes"])==3


def test_deletion_only_with_bound_source_spans(tmp_path, monkeypatch):
    digest = "a"*64
    sentence = "人物戴着冠饰，双手举起，面朝画面一侧。"
    expected = "人物双手举起，面朝画面一侧。"
    approval = {"original_caption_sha256": vlm.sha(sentence.encode("utf-8")),
                "rejected": ["发饰"], "remove_exactly": ["戴着冠饰，"]}
    args = SimpleNamespace(prompts={"rewrite": ""}, deletion_spans={"sha256:"+digest: approval})
    inputs = (args, digest, tmp_path, b"image", sentence, ["发饰"])
    monkeypatch.setattr(vlm,"call",lambda *a: {"caption_destylized_pure": expected})
    caption, gate = vlm.checked_deletion(*inputs)
    assert caption == expected and gate["status"] == "model_verified_exact_source_deletion"
    monkeypatch.setattr(vlm,"call",lambda *a: {"caption_destylized_pure": "人物双手放下，面朝画面一侧。"})
    caption, gate = vlm.checked_deletion(*inputs)
    assert caption == sentence and gate["requires_human"] and "error" in gate
    approval["original_caption_sha256"] = "b"*64
    with pytest.raises(ValueError,match="hash"):
        vlm.checked_deletion(*inputs)


def test_ambiguous_or_overlapping_source_span_fails():
    for spans in (["头发", "头发"], ["发", "头发"], ["衣领"]):
        with pytest.raises(ValueError,match="C-08"):
            vlm.apply_source_spans("头发遮住双手。",spans)


def test_batch_uses_manifest_numbers_and_filenames(tmp_path):
    vlm.write(tmp_path/"inputs.json",[
        {"number":3,"filename":"portrait.webp","asset_id":"sha256:"+"f"*64},
        {"number":2,"filename":"set-b.png","asset_id":"sha256:"+"a"*64}])
    manifest,numbers=vlm.batch_assets(tmp_path,None)
    assert numbers==[2,3] and manifest[3][0].name=="portrait.webp"
    assert vlm.batch_assets(tmp_path,[3])[1]==[3]
    for invalid in ([4],[3,3]):
        with pytest.raises(ValueError,match="numbers"):
            vlm.batch_assets(tmp_path,invalid)


def test_review_cli_uses_new_manifest_and_blocks_changed_draft(tmp_path,monkeypatch):
    img=tmp_path/"input"/"editorial.png"
    img.parent.mkdir()
    Image.new("RGB",(12,24)).save(img)
    digest=vlm.sha(img.read_bytes())
    asset="sha256:"+digest
    folder=tmp_path/"vlm"/digest
    source="一名人物提着一个手提包，另一只手抬起。"
    vlm.write(tmp_path/"inputs.json",[{"number":6,"filename":img.name,"asset_id":asset}])
    vlm.write(folder/"receipt.json",{"asset_id":asset})
    vlm.write(folder/"content.json",{"caption_destylized_pure":source,
              "candidate_entities":[{"phrase":"手提包","region_hint":"左手"}]})
    for name in ("content","enum","enum_flip"):
        output=folder/(name+".json")
        if name!="content":
            vlm.write(output,{})
        vlm.write(folder/(name+".receipt.json"),{"output_sha256":vlm.sha(output.read_bytes())})
    vlm.write(tmp_path/"ground"/"routes.json",{"assets":{asset:{"direct":[],"zoom":[],"no_box":["手提包"]}}})
    monkeypatch.setattr(sys,"argv",["run_coldstart_vlm.py","review","--root",str(tmp_path)])
    assert vlm.main()==0
    result=vlm.read(folder/"review.json")
    assert result["proposed_caption"]==source and result["rewrite_check"]["requires_human"]
    vlm.write(folder/"content.json",{})
    assert vlm.main()==1
    failure=vlm.read(tmp_path/"vlm"/"review-status.json")["failures"][img.name]
    assert "differs from the model receipt" in failure and vlm.read(folder/"review.json")==result
