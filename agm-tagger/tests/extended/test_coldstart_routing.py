import importlib.util
from pathlib import Path

import pytest

from agm_tagger.models.probes import Op06
from agm_tagger.models.workflow import ContentCall

spec = importlib.util.spec_from_file_location(
    "route_probe_entities", Path(__file__).resolve().parents[2] / "scripts/route_probe_entities.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_route_preserves_thresholds_and_absence_of_box():
    phrases = ["Hand.", "veil", "hat"]
    content = ContentCall(caption_destylized_pure="人举手", caption_optical_structured="浅色光线",
                          candidate_entities=[{"phrase": p, "region_hint": "center"} for p in phrases])
    def det(phrase, score):
        return {"phrase": phrase, "bbox_norm": [0., 0., .5, .5], "conf": score, "mask_iou": None}
    report = Op06(operator_id="OP-06", operator_version="test", elapsed_ms=0,
                  payload={"grounded_entities": [det("hand", .6), det("hand", .31), det("veil", .30)]},
                  artifact_uris={})
    logs = {"queries": [{"phrase":p, "count":n} for p,n in (("hand",2),("veil",1),("hat",0))]}
    result = module.route({"number":130}, content, report, logs)
    assert [d["phrase"] for d in result["direct"]] == ["hand"]
    assert [d["phrase"] for d in result["zoom"]] == ["hand", "veil"]
    assert result["no_box"] == ["hat"]
    assert len({d["box_id"] for d in result["zoom"] + result["direct"]}) == 3
    with pytest.raises(ValueError, match="executed phrases differ"):
        module.route({"number":130}, content, report, {"queries":logs["queries"][:-1]})
