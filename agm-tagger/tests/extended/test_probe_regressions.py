"""Adapter contract checks with explicit upstream responses, no downloaded weights."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from agm_tagger import probe_features as features
from agm_tagger import probe_regions as regions


def test_ocr_uses_local_models_and_preserves_empty_pages(monkeypatch, tmp_path):
    image = Image.new("RGB", (80, 40), (10, 20, 30))
    contents = {"rec_texts": [], "rec_scores": [], "rec_polys": []}
    class Paddle:
        def __init__(self, **options):
            assert options["text_detection_model_dir"] == str(tmp_path)
            assert options["text_recognition_model_dir"] == str(tmp_path)
            assert options["device"] == "gpu:1" and not options["use_doc_unwarping"]
        def predict(self, pixels):
            np.testing.assert_array_equal(pixels[0, 0], [30, 20, 10])
            return [contents]
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCR=Paddle))
    config = {"detection_dir": tmp_path, "recognition_dir": tmp_path, "device": "cuda:1"}
    assert features._ocr_boxes(image, config) == []
    contents.update(rec_texts=[" A ", "  "], rec_scores=[.95,.5],
                    rec_polys=[[[8,4],[64,36]], [[0,0],[1,1]]])
    assert features._ocr_boxes(image, config) == [{"text":" A ", "conf":.95, "bbox_norm":(.1,.1,.8,.9)}]
    contents["rec_scores"].clear()
    with pytest.raises(ValueError, match="shorter|longer"):
        features._ocr_boxes(image, config)
    monkeypatch.setattr(Paddle, "predict", lambda self, pixels: [])
    with pytest.raises(ValueError, match="expected one OCR result"):
        features._ocr_boxes(image, config)


def test_face_pack_cannot_download_or_silently_downgrade(monkeypatch, tmp_path):
    image = Image.new("RGB", (80, 40), (10, 20, 30))
    config = {"insightface_root": tmp_path, "device":"cuda:2"}
    with pytest.raises(FileNotFoundError, match="pack missing"):
        features._faces(image, config)
    pack = tmp_path/"models/buffalo_l"
    pack.mkdir(parents=True)
    (pack/"local.onnx").touch()
    providers = ["CPUExecutionProvider"]
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=lambda:providers))
    detections = []
    models = {"detection","recognition"}
    class LocalPack:
        def __init__(self, **options):
            self.models=models
            assert options["providers"][0]==("CUDAExecutionProvider",{"device_id":2})
            assert options["name"]=="buffalo_l" and options["root"]==str(tmp_path)
        def prepare(self, ctx_id, det_size):
            assert ctx_id==2 and det_size==(640,640)
        def get(self, pixels):
            np.testing.assert_array_equal(pixels[0,0],[30,20,10])
            return detections
    monkeypatch.setitem(sys.modules, "insightface.app", SimpleNamespace(FaceAnalysis=LocalPack))
    with pytest.raises(RuntimeError, match="CUDA provider unavailable"):
        features._faces(image, config)
    providers.append("CUDAExecutionProvider")
    assert features._faces(image, config)==[]
    detections.append(SimpleNamespace(bbox=[-2,8,40,48],normed_embedding=np.ones(512)))
    face,=features._faces(image, config)
    assert face["bbox_norm"]==(0,.2,.5,1) and np.linalg.norm(face["vec"])==pytest.approx(1)
    detections[0].normed_embedding=np.zeros(512)
    with pytest.raises(ValueError, match="zero"):
        features._faces(image, config)
    models.remove("recognition")
    with pytest.raises(ValueError, match="lacks detection or recognition"):
        features._faces(image, config)


def test_scene_encoder_uses_only_visible_background(monkeypatch,tmp_path):
    image=Image.new("RGB",(80,40),(10,20,30))
    mask=np.zeros((40,80),np.uint8)
    mask[:,:40]=255
    path=tmp_path/"mask.png"
    Image.fromarray(mask).save(path)
    def inspect_background(bg, config, key, width, *, full_frame):
        assert key=="scene_model_dir" and full_frame and width==768
        assert bg.getpixel((0,0))==(124,116,104) and bg.getpixel((60,0))==(10,20,30)
        return np.ones(768),None
    monkeypatch.setattr(features,"_dinov2",inspect_background)
    monkeypatch.setattr(features,"_copy_vec",lambda im,_: [1.]+[0.]*511)
    monkeypatch.setattr(features,"_faces",lambda im,_: [])
    data,_=features.run("OP-10",image,tmp_path,{},{"foreground":path})
    assert data["face_embeddings"]==[] and np.linalg.norm(data["bg_scene_vec"])==pytest.approx(1)
    mask[:,:79]=255
    Image.fromarray(mask).save(path)
    with pytest.raises(ValueError,match="less than 2%"):
        features.run("OP-10",image,tmp_path,{},{"foreground":path})


def test_onnx_provider_must_actually_be_active(monkeypatch):
    providers=["CPUExecutionProvider"]
    monkeypatch.setitem(sys.modules,"onnxruntime",SimpleNamespace(get_available_providers=lambda:providers))
    seen=[]
    def construct(weights,**settings):
        seen.append((weights,settings))
        return SimpleNamespace(session=SimpleNamespace(get_providers=lambda:["CPUExecutionProvider"]))
    with pytest.raises(ValueError,match="unavailable"):
        regions._onnx_backend(construct,"pose.onnx",(288,384),"cuda")
    assert not seen
    providers.append("CUDAExecutionProvider")
    with pytest.raises(RuntimeError,match="did not activate"):
        regions._onnx_backend(construct,"pose.onnx",(288,384),"cuda")
    regions._onnx_backend(construct,"pose.onnx",(288,384),"cpu")
    assert seen[-1]==("pose.onnx",{"backend":"onnxruntime","device":"cpu","model_input_size":(288,384)})
