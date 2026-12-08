"""Holdout 추가 평가 API — Holdout 기준 MIA (명세서 §3.3·§14 V6, V3 의 MIA 를 Holdout 으로 확장).

app.py 의 기존 코드와 holdout_api.py 의 평가 계산은 고치지 않고, 맨 아래에서
    import holdout_extra_api
    holdout_extra_api.register(sys.modules[__name__])
로 붙입니다 (holdout_api.py 와 같은 `holdout` 이름공간).

  POST /api/holdout/evaluations/{evaluation_id}/mia   끝난 최종 평가에 Holdout 기준 MIA 를 계산해 저장
  GET  /api/holdout/evaluations/{evaluation_id}/mia   저장된 결과

Loss 기반 MIA (V3 와 같은 history.mia): Member = 삭제 요청의 Episode(지운 이미지), Non-member = 정답이 가려져 있던 Holdout.
클래스 분포가 같게 맞춰 뽑고, loss 가 작을수록 Member 로 봅니다. ROC-AUC 0.5 에 가까울수록 "지운 이미지가
처음 보는 이미지와 구분되지 않음" (= 삭제가 잘 됨). 모델은 CNN 확률만 씁니다 (Memory Bank k-NN 은 제외).
  final       고른 방법을 적용한 최종 모델 (Episode 확률은 저장된 실험 결과, Holdout 확률은 정답 없이 낸 예측 파일)
  M0          같은 학습 시점의 삭제 전 모델
  reference   지울 데이터를 처음부터 안 본 기준 모델
정답은 최종 평가를 이미 마친 뒤에만 (예측 파일 해시를 다시 확인하고) 엽니다.
"""
import csv
import json

import numpy as np
from flask_restx import Resource, fields
from sqlalchemy import text

import history

NAMES = ("final", "M0", "reference")


def register(A):
    api, db = A.api, A.db
    V = A.SCHEMA_VERSION
    ns = api.namespace("holdout", description="V6 최종 평가: 모델 확정 → 정답 없이 Holdout 예측 → 정답 대조")
    final_step = A.FINAL_STEP

    def mia_path(fin_id, eval_id):
        return A.ARTIFACTS_DIR / "holdout" / fin_id / f"evaluation_{eval_id}_mia.json"

    def load_eval(eval_id):
        rows = db.session.execute(text(
            "SELECT e.evaluation_id, e.finalization_id, e.predictions_id, e.result, p.path AS pred_path, "
            "p.sha256 AS pred_sha, f.experiment_id, f.run_id, f.history, f.method "
            "FROM holdout_evaluation e JOIN holdout_prediction p ON p.predictions_id = e.predictions_id "
            "JOIN holdout_finalization f ON f.finalization_id = e.finalization_id "
            "WHERE e.evaluation_id = :i"), {"i": eval_id}).mappings().all()
        if not rows:
            ns.abort(404, f"{eval_id} 최종 평가가 없습니다")
        r = dict(rows[0])
        if isinstance(r["result"], str):
            r["result"] = json.loads(r["result"])
        return r

    def forget_side(r):
        """모델별 (Episode 확률, Episode 정답). 저장된 실험 결과를 그대로 읽습니다 — 다시 계산하지 않음."""
        exp_dir = A.experiment_dir(r["experiment_id"])
        pred = np.load(exp_dir / "predictions.npz")
        hist, method = r["history"], r["method"]
        ref = history.REFERENCE_OF[hist]
        if r["run_id"]:
            final = np.load(A.ARTIFACTS_DIR / "unlearning" / r["run_id"] / "predictions.npz")["cnn_forget"]
        elif method in ("M2", "M3", "M4"):
            final = pred[f"cnn_{hist}_{method}_forget"]
        else:
            final = pred[f"cnn_{hist}_step{final_step:03d}_forget"]
        probs = {"final": final,
                 "M0": pred[f"cnn_{hist}_step{final_step:03d}_forget"],
                 "reference": pred[f"cnn_{ref}_step{final_step:03d}_forget"]}
        return probs, np.asarray(pred["forget_labels"]).astype(int)

    def holdout_side(r):
        """모델별 (Holdout 확률, Holdout 정답, ID 순서)."""
        p_path = A.PROJECT_ROOT / r["pred_path"]
        if holdout_sha(p_path) != r["pred_sha"]:
            ns.abort(409, "예측 파일이 저장한 뒤 바뀌었습니다")
        by = {}
        with open(p_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["prediction_type"] != "model":
                    continue
                name = row["model_id"].split(":", 1)[1]
                by.setdefault(name, {})[row["sample_id"]] = json.loads(row["probabilities_json"])
        t = r["result"]["target"]
        split = db.session.get(A.Split, t["split_id"])
        lab_path = A.PROJECT_ROOT / split.data_dir / "holdout" / "holdout_labels.csv"
        if not lab_path.is_file():
            ns.abort(409, "Holdout 정답 파일이 없습니다")
        labels = {x["sample_id"]: int(x["label"]) for x in A.read_csv(lab_path)
                  if x["sample_id"].startswith(f"{t['dataset_id']}_")}
        ids = sorted(labels)
        if "M0" not in by:  # 고른 방법이 M0 면 final 이 곧 M0
            by["M0"] = by["final"]
        out = {}
        for name in NAMES:
            if name not in by or sorted(by[name]) != ids:
                ns.abort(409, f"예측 파일의 sample_id 가 정답 목록과 다릅니다 ({name})")
            out[name] = np.array([by[name][s] for s in ids])
        return out, np.array([labels[s] for s in ids]), ids

    def holdout_sha(path):
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    mia_model = api.model("HoldoutMia", {
        "schema_version": fields.String(example=V),
        "evaluation_id": fields.String(), "finalization_id": fields.String(),
        "basis": fields.String(description="CNN 확률 기준 Loss MIA"),
        "members": fields.Integer(description="Episode 에서 뽑은 Member 수"),
        "nonmembers": fields.Integer(description="Holdout 에서 뽑은 Non-member 수"),
        "auc": fields.Raw(description="{final, M0, reference} 별 ROC-AUC"),
        "roc": fields.Raw(description="{final, M0, reference} 별 {fpr[], tpr[]}"),
        "experiment_auc": fields.Raw(description="실험 화면(Public Test 기준)의 MIA AUC — 비교용"),
        "notes": fields.List(fields.String),
        "created_at": fields.String(),
    })

    @ns.route("/evaluations/<string:evaluation_id>/mia")
    @ns.param("evaluation_id", "최종 평가 ID (heval_...)")
    @ns.response(404, "그 ID 의 최종 평가가 없습니다")
    class HoldoutMia(Resource):
        @ns.doc("Holdout 기준 MIA 계산")
        @ns.marshal_with(mia_model)
        @ns.response(409, "예측 파일이 바뀌었거나 ID 가 맞지 않습니다")
        def post(self, evaluation_id):
            """Episode(Member) 와 Holdout(Non-member) 의 Loss 로 MIA ROC-AUC 를 구해 저장한다 (final·M0·reference)"""
            r = load_eval(evaluation_id)
            f_probs, f_labels = forget_side(r)
            h_probs, h_labels, _ = holdout_side(r)
            seed = int((A.db.session.get(A.Experiment, r["experiment_id"]).config or {}).get("seed", 0))
            pairs = history.mia_pairs(f_labels, h_labels, seed)
            auc, roc, members, nonmembers = {}, {}, 0, 0
            for name in NAMES:
                m = history.mia(f_probs[name], f_labels, h_probs[name], h_labels, pairs)
                auc[name] = m["auc"]
                roc[name] = {"fpr": m["fpr"], "tpr": m["tpr"]}
                members, nonmembers = m["members"], m["nonmembers"]
            row = (r["result"].get("experiment_row") or {})
            notes = ["Member = 삭제 요청의 Episode, Non-member = 정답이 가려져 있던 Holdout (클래스 분포를 맞춰 뽑음)",
                     "AUC 0.5 에 가까울수록 지운 이미지가 처음 보는 이미지와 구분되지 않습니다 (삭제가 잘 됨)"]
            if r["result"]["target"].get("run_mode") == "mock":
                notes.append("빠른 미리보기로 만든 실험이라 정식 결과로 쓰면 안 됩니다")
            out = {"schema_version": V, "evaluation_id": evaluation_id, "finalization_id": r["finalization_id"],
                   "basis": "cnn_loss", "members": members, "nonmembers": nonmembers, "auc": auc, "roc": roc,
                   "experiment_auc": {"final": (row.get("cnn") or {}).get("mia_auc"), "combined": row.get("mia_auc")},
                   "notes": notes, "created_at": A.utc_now().isoformat()}
            mia_path(r["finalization_id"], evaluation_id).write_text(json.dumps(out, ensure_ascii=False))
            return out

        @ns.doc("저장된 Holdout MIA")
        @ns.marshal_with(mia_model)
        @ns.response(404, "아직 계산하지 않았습니다")
        def get(self, evaluation_id):
            """POST 로 저장해 둔 Holdout 기준 MIA 결과"""
            r = load_eval(evaluation_id)
            p = mia_path(r["finalization_id"], evaluation_id)
            if not p.is_file():
                ns.abort(404, "이 최종 평가의 Holdout MIA 를 아직 계산하지 않았습니다")
            return json.loads(p.read_text())
