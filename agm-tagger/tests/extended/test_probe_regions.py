import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from agm_tagger import probe_regions as p
from agm_tagger.models.probes import DepthAndBokeh, GroundingDetection, HandAnatomy, SemanticRegions


@pytest.mark.parametrize("mask", [np.zeros((3, 4), bool), np.ones((3, 4), bool),
                                  np.array([[1, 1, 0], [0, 1, 0]], dtype=bool)])
def test_rle_roundtrip(mask):
    counts = p._rle(mask)
    restored = np.repeat(np.arange(len(counts)) % 2, counts).reshape(mask.shape)
    assert np.array_equal(mask, restored)


def test_parsing_distinguishes_missing_part_from_empty(tmp_path, monkeypatch):
    parquet = pytest.importorskip("pyarrow.parquet")
    categories = dict(enumerate(["Background", "Hair", "Left-arm", "Right-arm", "Left-leg", "Right-leg", "Face"]))
    label_map = np.array([[0, 0, 1], [0, 6, 6]], dtype=np.int32)
    monkeypatch.setattr(p, "_segformer", lambda *_: (label_map, categories))
    image = Image.new("RGB", (3, 2))
    payload, artifacts = p.run("OP-05", image, tmp_path, {}, {})
    SemanticRegions.model_validate(payload)
    assert payload["subject_area_ratio"] == .5
    assert payload["part_area_map"]["arms"] == 0
    assert "skin" not in payload["part_area_map"]
    assert "hands" in json.loads((tmp_path / "parsing.json").read_text())["unsupported"]
    rows = parquet.read_table(tmp_path / artifacts["masks"]).to_pylist()
    assert next(r for r in rows if r["name"] == "fg")["counts"] == [2, 1, 1, 2]
    assert np.array_equal(p._mask(tmp_path / artifacts["foreground_mask"], image.size), label_map > 0)


def test_depth_is_float32_full_size_and_region_metrics_require_mask(monkeypatch, tmp_path):
    exr = pytest.importorskip("OpenEXR")
    depth = np.arange(120).reshape(10, 12).astype(np.float32) / 3
    image = Image.new("RGB", (12, 10))
    monkeypatch.setattr(p, "_relative_depth", lambda *_: depth)
    payload, _ = p.run("OP-04", image, tmp_path, {}, {})
    DepthAndBokeh.model_validate(payload)
    assert payload["est_bokeh_radius_px"] is None
    assert payload["fg_bg_depth_sep"] is None
    assert np.array_equal(exr.File(str(tmp_path / "depth.exr")).channels()["Z"].pixels, depth)
    path = tmp_path / "fg.png"
    mask = np.zeros(depth.shape, bool)
    mask[:, 6:] = True
    Image.fromarray(mask).save(path)
    payload, _ = p.run("OP-04", image, tmp_path, {}, {"foreground_mask": path})
    assert payload["fg_bg_depth_sep"] == pytest.approx(2)
    assert payload["fg_lap_sharpness"] == 0


def test_hand_scores_and_missing_mesh_are_not_verdicts(tmp_path, monkeypatch):
    xy = np.zeros((133, 2))
    vals = np.zeros(133)
    xy[91:112] = np.arange(21).reshape(-1, 1) + [10, 20]
    vals[91:112] = 2.4
    monkeypatch.setattr(p, "_pose_predictions", lambda *_: [(xy, vals)])
    payload, artifacts = p.run("OP-07", Image.new("RGB", (64, 64)), tmp_path, {},
                               {"person_boxes": [[0, 0, 1, 1]]})
    assert len(HandAnatomy.model_validate(payload).hands) == 1
    hand, = payload["hands"]
    assert hand["kpt_conf"] is hand["hand_visibility_state"] is hand["mano_mesh_err"] is None
    evidence = json.loads((tmp_path / artifacts["keypoints"]).read_text())
    assert evidence["hands"][0]["scores"] == [2.4] * 21
    assert evidence["unlocalized"][0]["side"] == "right"


def test_reject_misaligned_masks_and_degenerate_boxes(tmp_path):
    mask = tmp_path / "bad.png"
    Image.new("L", (12, 9), 127).save(mask)
    with pytest.raises(ValueError, match="size"):
        p._mask(mask, (9, 12))
    with pytest.raises(ValueError, match="binary"):
        p._mask(mask, (12, 9))
    assert p._norm_box([-1, 0, 12, 10], (10, 10)) == [0, 0, 1, 1]
    assert p._norm_box([10, 4, 12, 8], (10, 10)) is None
    assert GroundingDetection(phrase="bag", bbox_norm=(0, 0, 1, 1), conf=.73, mask_iou=None).mask_iou is None


class Tensor(np.ndarray):
    def cpu(self):
        return self

    def detach(self):
        return self

    def float(self):
        return self.astype(np.float32)

    def numpy(self):
        return np.asarray(self)


class Batch(dict):
    def to(self, device):
        return self


class Factory:
    def __init__(self, value):
        self.value = value

    def from_pretrained(self, path, **options):
        assert options["local_files_only"] and Path(path).is_dir()
        return self.value


class Net:
    config = SimpleNamespace(id2label={"0": "Background"})

    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, **options):
        return "model_output"


@pytest.fixture
def hf_backends(monkeypatch, tmp_path):
    class Processor:
        def __call__(self, images, text=None, **options):
            self.text = text
            return Batch(input_ids=1)

        def post_process_grounded_object_detection(self, result, **options):
            assert result == "model_output" and options["target_sizes"] == [(10, 20)]
            boxes = [[-10, 2, 18, 9], [0, 0, 2, 3], [20, 0, 20, 4]] if self.text.startswith("red") else []
            return [dict(boxes=np.array(boxes).view(Tensor), scores=np.array([.8] * len(boxes)).view(Tensor),
                         text_labels=["glove", "", "red"] if boxes else [])]

        def post_process_depth_estimation(self, prediction, target_sizes):
            assert target_sizes == [(10, 20)]
            return [{"predicted_depth": np.ones(target_sizes[0]).view(Tensor)}]

        def post_process_semantic_segmentation(self, prediction, target_sizes):
            return [np.zeros(target_sizes[0], dtype=int).view(Tensor)]

    processor = Factory(Processor())
    model = Factory(Net())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoProcessor=processor,
                        AutoImageProcessor=processor, AutoModelForDepthEstimation=model,
                        AutoModelForSemanticSegmentation=model, AutoModelForZeroShotObjectDetection=model))
    monkeypatch.setattr(p, "_device", lambda c: "cpu")
    return Image.new("RGB", (20, 10)), {"weights": str(tmp_path), "device": "cpu"}


def test_hf_processors_use_source_resolution(hf_backends):
    image, config = hf_backends
    assert p._relative_depth(image, config).shape == (10, 20)
    labels, source_names = p._segformer(image, config)
    assert labels.shape == (10, 20) and source_names == {0: "Background"}


def test_open_vocab_keeps_unmatched_queries_and_partial_text(hf_backends, tmp_path):
    image, config = hf_backends
    payload, files = p.run("OP-06", image, tmp_path, config, {"phrases": ["red glove", "bag", "red glove"]})
    item, = payload["grounded_entities"]
    assert item["phrase"] == "red glove" and item["mask_iou"] is None
    assert item["bbox_norm"] == [0, .2, .9, .9]
    queries = json.loads((tmp_path / files["queries"]).read_text())["queries"]
    assert [q["count"] for q in queries] == [1, 0]
    assert queries[0]["hits"][0]["matched_tokens"] == "glove"
    assert (tmp_path / files["boxes"]).is_file()
    with pytest.raises(ValueError, match="phrases"):
        p.run("OP-06", image, tmp_path, config, {"phrases": []})
    with pytest.raises(ValueError, match="threshold"):
        p.run("OP-06", image, tmp_path, {**config, "threshold": float("nan")}, {"phrases": ["hand"]})


def test_unavailable_checkpoints_and_invalid_inputs(tmp_path):
    with pytest.raises(ValueError, match="local path"):
        p._weight({})
    with pytest.raises(FileNotFoundError):
        p._weight({"weights": tmp_path / "missing"})
    with pytest.raises(ValueError, match="orientation"):
        p.run("OP-07", Image.new("L", (3, 4)), tmp_path, {}, {})
    with pytest.raises(ValueError, match="xyxy"):
        p._norm_box([1, 2, np.nan, 3], (9, 9))
    with pytest.raises(ValueError, match="person_boxes"):
        p._person_boxes(Image.new("RGB", (32, 32)), None, None, {}, {"person_boxes": [[.1, 0, .05, 1]]})
    with pytest.raises(ValueError, match="YOLOX"):
        p._person_boxes(Image.new("RGB", (32, 32)), None, None, {}, {})
    with pytest.raises(ValueError, match="unsupported"):
        p._pose_predictions(None, [], {"weights": str(tmp_path), "backend": "bogus"})


def test_flat_hand_crop_insufficient_support_and_sharpness():
    size = (60, 70)
    lap = np.indices(size).sum(axis=0) % 2
    fg, depth = np.ones(size, bool), np.ones(size)
    bb = [.2, .2, .7, .7]
    assert p._hand_sharpness(bb, None, depth, lap) == (None, {})
    blur, counts = p._hand_sharpness(bb, fg, depth, lap)
    assert .9 < blur < 1.1 and counts["same_depth_reference_pixels"] > 16
    assert p._hand_sharpness(bb, fg, depth, lap * 0)[0] is None
    assert p._hand_sharpness([0, 0, .01, .01], fg, depth, lap)[0] is None
    assert p._hand_sharpness([0, 0, 1, 1], fg, depth, lap)[0] is None


def test_onnx_and_mmpose_backends_use_supplied_boxes(monkeypatch, tmp_path):
    box = [[0, 0, 17, 19]]
    kp, scores = np.zeros((1, 133, 2)), np.zeros((1, 133))
    arr = np.zeros((19, 17, 3), dtype=np.uint8)

    class Pose:
        def __init__(self, path, **options):
            assert options["to_openpose"] is False
            self.session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

        def __call__(self, bgr, bboxes):
            assert bboxes == box
            return kp, scores

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"]))
    monkeypatch.setitem(sys.modules, "rtmlib", SimpleNamespace(RTMPose=Pose))
    cfg = dict(weights=str(tmp_path), device="cpu")
    assert p._pose_predictions(arr, [], cfg) == []
    assert np.array_equal(p._pose_predictions(arr, box, cfg)[0][0], kp[0])
    with pytest.raises(ValueError, match="provider unavailable"):
        p._pose_predictions(arr, box, {**cfg, "device": "cuda"})
    monkeypatch.setattr(p, "_device", lambda c: "cpu")
    inst = SimpleNamespace(keypoints=kp, keypoint_scores=scores)
    monkeypatch.setitem(sys.modules, "mmpose.apis", SimpleNamespace(init_model=lambda *a, **k: None,
                        inference_topdown=lambda *a, **k: [SimpleNamespace(pred_instances=inst)]))
    cfg.update(backend="rtmw_mmpose", pose_config=str(tmp_path))
    assert p._pose_predictions(arr, [], cfg) == []
    assert np.array_equal(p._pose_predictions(arr, box, cfg)[0][1], scores[0])


def test_schp_reads_indexed_mask_and_uses_lip(monkeypatch, tmp_path):
    image = Image.new("RGB", (9, 7))
    def invoke(args, cwd, check):
        assert args[args.index("--dataset")+1] == "lip" and check
        assert Path(args[args.index("--input-dir")+1], "frame.png").is_file()
        Image.new("P", (9, 7), 2).save(Path(args[args.index("--output-dir")+1], "frame.png"))
    cfg = dict(repo=str(tmp_path), weights=str(tmp_path))
    monkeypatch.setattr(p, "_device", lambda c: SimpleNamespace(type="cuda", index=0))
    monkeypatch.setattr(p.subprocess, "run", invoke)
    labels, names = p._schp(image, cfg)
    assert labels.shape == (7, 9) and names[2] == "Hair"
    monkeypatch.setattr(p, "_device", lambda c: SimpleNamespace(type="cpu"))
    with pytest.raises(ValueError, match="CUDA"):
        p._schp(image, cfg)


def test_sam_component_choice_rejects_disagreement(tmp_path, monkeypatch):
    image = Image.new("RGB", (20, 20))
    first, second = np.zeros((20, 20), bool), np.zeros((20, 20), bool)
    first[:10, :10] = True
    second[10:, 10:] = True
    ids = first.astype(int) + 2 * second.astype(int)
    def components(mask, minimum):
        yield (0, 0, 10, 10), 1, ids
        yield (10, 10, 20, 20), 2, ids
    class Predictor:
        def __init__(self, model):
            pass
        def set_image(self, pixels):
            assert pixels.shape == (20, 20, 3)
        def predict(self, box, multimask_output):
            candidate = first.copy()
            candidate[0] = False
            return np.stack([candidate, np.zeros_like(first)]), None, None
    monkeypatch.setitem(sys.modules, "sam2.build_sam", SimpleNamespace(build_sam2=lambda *a, **k: None))
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor", SimpleNamespace(SAM2ImagePredictor=Predictor))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setattr(p, "_device", lambda c: "cpu")
    monkeypatch.setattr(p, "_components", components)
    fg, log = p._sam_foreground(image, first | second, {"sam2":{"weights":str(tmp_path)}})
    assert not fg[0, 0] and fg[15, 15]
    assert [r["refined"] for r in log] == [True, False]


def test_hamer_keeps_vertex_units_and_handedness(monkeypatch, tmp_path):
    vertices = np.array([[[1., 2., 3.], [4., 5., 6.]]]).view(Tensor)
    class Hamer(Net):
        def __call__(self, batch):
            return {"pred_vertices": vertices}
    class Dataset:
        def __init__(self, cfg, image, boxes, right, **options):
            assert boxes.tolist() == [[0, 0, 10, 10], [1, 1, 9, 9]]
            assert right.tolist() == [0, 1]
        def __iter__(self):
            return iter([{}, {}])
    torch = SimpleNamespace(inference_mode=nullcontext, utils=SimpleNamespace(data=SimpleNamespace(
                            DataLoader=lambda ds, **options: ds)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "hamer.datasets.vitdet_dataset", SimpleNamespace(ViTDetDataset=Dataset))
    monkeypatch.setitem(sys.modules, "hamer.models", SimpleNamespace(load_hamer=lambda _: (Hamer(), {})))
    monkeypatch.setitem(sys.modules, "hamer.utils", SimpleNamespace(recursive_to=lambda batch, device: batch))
    monkeypatch.setattr(p, "_device", lambda c: "cpu")
    details = [{"side":"left"}, {"side":"right"}]
    hands = [{"bbox_norm":[0,0,1,1]}, {"bbox_norm":[.1,.1,.9,.9]}]
    files = p._meshes(tmp_path, np.zeros((10,10,3)), hands, details, {"hamer_checkpoint":str(tmp_path)})
    with np.load(tmp_path / files["mesh_0"]) as left, np.load(tmp_path / files["mesh_1"]) as right:
        assert np.array_equal(left["vertices"][:,0], -right["vertices"][:,0])
        assert np.array_equal(left["vertices"][:,1:], right["vertices"][:,1:])
        assert left["right"] == 0 and right["right"] == 1


def test_pose_outputs_check_shape_count_and_finiteness(monkeypatch, tmp_path):
    im = Image.new("RGB", (64,64))
    options = {"person_boxes":[[0,0,1,1]]}
    for outputs, reason in (([], "count"), ([(np.zeros((21,2)), np.zeros(21))], "133")):
        monkeypatch.setattr(p, "_pose_predictions", lambda *args: outputs)
        with pytest.raises(ValueError, match=reason):
            p._hands(im, tmp_path, {}, options)
    xy, score = np.zeros((133,2)), np.ones(133)
    monkeypatch.setattr(p, "_pose_predictions", lambda *args: [(xy, score)])
    with pytest.raises(ValueError, match="threshold"):
        p._hands(im, tmp_path, {"keypoint_threshold":np.inf}, options)
    payload, _ = p._hands(im, tmp_path, {}, options)
    assert payload == {"hands":[]}
    assert len(json.loads((tmp_path / "hands.json").read_text())["unlocalized"]) == 2


def test_runtime_device_check_and_detector_proposals(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(device=lambda label: SimpleNamespace(type=label),
                        cuda=SimpleNamespace(is_available=lambda:False)))
    assert p._device({"device":"cpu"}).type == "cpu"
    with pytest.raises(RuntimeError, match="unavailable"):
        p._device({"device":"cuda"})
    monkeypatch.setitem(sys.modules, "rtmlib", SimpleNamespace(YOLOX=object))
    monkeypatch.setattr(p, "_onnx_backend", lambda *a: lambda _: np.array([[2,3,8,9]], dtype=float))
    image = Image.new("RGB",(16,16))
    boxes, source = p._person_boxes(image, np.zeros((16,16,3)), None, {"detector_weights":str(tmp_path)}, {})
    assert boxes == [[2,3,8,9]] and source == "yolox"
    monkeypatch.setattr(p, "_components", lambda m, minimum: [((1,2,10,8), 1, None)])
    assert p._person_boxes(image, None, np.ones((16,16)), {}, {})[0] == [(1,2,10,8)]
