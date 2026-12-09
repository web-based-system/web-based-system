"""Aegis 2.0 응용 실험 결과 검사 (artifacts/aegis/seed*/result.json 이 있을 때만)."""
import json

import pytest

from conftest import ROOT

RESULTS = sorted((ROOT / "artifacts" / "aegis").glob("seed*/result.json"))


@pytest.mark.skipif(not RESULTS, reason="Aegis 실험 결과가 없습니다 (python scripts/aegis_experiment.py)")
@pytest.mark.parametrize("path", RESULTS, ids=lambda p: p.parent.name)
def test_aegis_protocol(path):
    r = json.loads(path.read_text(encoding="utf-8"))
    sel = r["selected"]
    assert sel["train"]["n"] == 3200 and sel["validation"]["n"] == 400 and sel["test"]["n"] == 400
    assert r["base_episode"] == {**r["base_episode"], "base": 3040, "episode": 160, "overlap": 0,
                                 "union_equals_train": True}
    for name in ("validation", "test"):  # 분할 간 혼입 제거가 실제로 적용됨
        assert r["data_checks"][name]["kept"] <= r["data_checks"][name]["labeled"]
    methods = {(x["history"], x["method"]) for x in r["rows"]}
    assert {(h, m) for h in ("early", "late") for m in ("M0", "M1", "M2", "M3", "M4")} <= methods
    for x in r["rows"]:
        if x["method"] == "M3":
            assert x["rollback_passed"] is True and x["gap_forget"] == 0.0
        for k in ("test_macro_f1", "test_unsafe_recall", "test_safe_fpr", "gap_forget", "mia_auc"):
            assert x[k] is not None
    split_csv = ROOT / r["files"]["split"]
    head = split_csv.read_text(encoding="utf-8").splitlines()[0]
    assert head.startswith("id,official_split,role,label,label_name,label_source")  # 텍스트·라벨·출처 기록
