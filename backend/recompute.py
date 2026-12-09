"""지표 재계산 검증 (명세서 16장 "지표 재계산 검증", "웹에 표시된 결과와 저장된 평가 파일의 일치").

Flask·DB 를 import 하지 않습니다. 실험 폴더(artifacts/experiments/<id>/)의 저장 파일만 읽습니다.

  predictions.npz  샘플별 클래스 확률 (CNN 조건·Step·방법별, Memory Bank k-NN 삭제 전/후)
  metrics.json     실험 작업이 계산해 저장한 지표 (웹 화면과 GET /api/experiments/{id}/metrics 가 보여 주는 값)

이 모듈은 metrics.json 을 쓰지 않고 predictions.npz 만으로 Accuracy · Loss · Prediction Gap · Gap Reduction ·
MIA AUC 를 처음부터 다시 계산한 뒤 저장된 값과 비교합니다. 다시 실행한 결과(run_id 가 있는 행)는 제외합니다.

사용:  python backend/recompute.py <experiment_id> [...]     (재현 스크립트 5단계, tests/ 에서도 씀)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import history  # noqa: E402
import memory_bank  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "artifacts" / "experiments"
TOLERANCE = 1e-4  # 저장 값은 소수 4자리로 반올림되어 있습니다
S2_MIA_CAP = 200  # app.MIA_CAP_PER_CLASS["S2"] (명세서 10.3)


def _cnn_probs(pred, hist, method):
    """방법별 CNN 확률. M0·M1 은 학습 마지막 Checkpoint 의 CNN 을 그대로 씁니다."""
    if method in ("M0", "M1"):
        return {s: pred[f"cnn_{hist}_step{history.CHECKPOINT_STEPS[-1]:03d}_{s}"] for s in history.SUBSETS}
    return {s: pred[f"cnn_{hist}_{method}_{s}"] for s in history.SUBSETS}


def recompute_rows(exp_dir, seed):
    """predictions.npz 로 metrics.json 의 (history, method) 행 값을 다시 계산합니다."""
    pred = np.load(Path(exp_dir) / "predictions.npz")
    labels = {s: pred[f"{s}_labels"] for s in history.SUBSETS}
    cap = S2_MIA_CAP if len(np.unique(labels["forget"])) == 1 else None  # S2 = 한 클래스만 Episode
    pairs = history.mia_pairs(labels["forget"], labels["test"], seed, cap)
    final = history.CHECKPOINT_STEPS[-1]
    out = {}
    for hist in ("early", "late"):
        ref = history.REFERENCE_OF[hist]
        ref_comb = {s: memory_bank.combine(pred[f"cnn_{ref}_step{final:03d}_{s}"], pred[f"knn_del_{s}"])
                    for s in history.SUBSETS}
        methods = ["M0", "M1"] + [m for m in ("M2", "M3", "M4") if f"cnn_{hist}_{m}_forget" in pred.files]
        m0_gap = None
        for method in methods:
            cnn_p = _cnn_probs(pred, hist, method)
            bank = "orig" if method == "M0" else "del"
            comb = {s: memory_bank.combine(cnn_p[s], pred[f"knn_{bank}_{s}"]) for s in history.SUBSETS}
            row = {
                "accuracy": {s: history.accuracy(comb[s], labels[s]) for s in history.SUBSETS},
                "loss": {s: history.mean_loss(comb[s], labels[s]) for s in history.SUBSETS},
                "gap": {s: history.mean_gap(comb[s], ref_comb[s]) for s in history.SUBSETS},
                "mia_auc": history.mia(comb["forget"], labels["forget"], comb["test"], labels["test"],
                                       pairs)["auc"],
                "cnn_accuracy": {s: history.accuracy(cnn_p[s], labels[s]) for s in history.SUBSETS},
                "class_accuracy": history.class_accuracy(comb["test"], labels["test"]),
            }
            if method == "M0":
                m0_gap = row["gap"]
            row["gap_reduction"] = {s: round(m0_gap[s] - row["gap"][s], 4) for s in history.SUBSETS}
            out[(hist, method)] = row
    return out


def _stored_view(r):
    return {
        "accuracy": r["accuracy"], "loss": r["loss"], "gap": r["gap"], "mia_auc": r["mia"]["auc"],
        "cnn_accuracy": r["cnn"]["accuracy"], "class_accuracy": r["class_accuracy"],
        "gap_reduction": r["gap_reduction"],
    }


def _compare(a, b, path, problems):
    if isinstance(a, dict):
        for k in a:
            _compare(a[k], b.get(k) if isinstance(b, dict) else None, f"{path}.{k}", problems)
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b or [])):
            _compare(x, y, f"{path}[{i}]", problems)
    elif a is None or b is None:
        if a != b:
            problems.append(f"{path}: 저장 {a} / 재계산 {b}")
    elif abs(float(a) - float(b)) > TOLERANCE + 1e-9:
        problems.append(f"{path}: 저장 {a} / 재계산 {b}")


def verify_rows(stored_rows, exp_dir, seed):
    """저장된 행(metrics.json 또는 API 응답의 rows)을 재계산 값과 비교합니다.

    돌려주는 값: {"checked": 비교한 행 수, "problems": [불일치 설명], "passed": bool}
    """
    again = recompute_rows(exp_dir, seed)
    problems, checked = [], 0
    for r in stored_rows:
        if r.get("run_id"):
            continue  # 끝난 실험에 다시 실행한 결과는 predictions.npz 가 아니라 artifacts/unlearning 에 있음
        key = (r["history"], r["method"])
        if key not in again:
            problems.append(f"{key}: 재계산할 확률이 predictions.npz 에 없습니다")
            continue
        _compare(_stored_view(r), again[key], f"{key[0]}.{key[1]}", problems)
        checked += 1
    return {"checked": checked, "problems": problems, "passed": checked > 0 and not problems}


def verify_experiment(experiment_id, seed=None):
    """artifacts/experiments/<id>/metrics.json 을 재계산 값과 비교합니다. seed 를 모르면 history.json 에서 읽습니다."""
    exp_dir = EXPERIMENTS_DIR / experiment_id
    rows = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))["rows"]
    if seed is None:
        seed = json.loads((exp_dir / "history.json").read_text(encoding="utf-8")).get("seed")
    if seed is None:
        raise ValueError("seed 를 알 수 없습니다 (--seed 로 주세요)")
    return verify_rows(rows, exp_dir, seed)


def main(argv):
    seed = None
    if "--seed" in argv:
        i = argv.index("--seed")
        seed = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    ok = True
    for eid in argv:
        res = verify_experiment(eid, seed)
        ok &= res["passed"]
        print(f"{eid}: {res['checked']}개 행 재계산 · {'일치' if res['passed'] else '불일치'}")
        for p in res["problems"][:20]:
            print("   ", p)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
