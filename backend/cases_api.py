"""개별 이미지 및 실패 사례 API (명세서 14장 V4, Project 6 C. 실패 사례 탐색) — flask-restx Namespace / Resource.

app.py 의 기존 코드는 고치지 않고, 맨 아래에서
    import cases_api
    cases_api.register(sys.modules[__name__])
로 api·db·테이블·도우미 함수를 넘겨받아 아래 API 와 /cases 화면을 붙입니다 (step4_api.py 와 같은 방식).

끝난 실험의 결과 파일(predictions.npz, batches.npz)만 읽습니다. 새로 학습하지 않습니다.

  GET /api/cases/{experiment_id}                     지울/남길/처음 보는 데이터의 이미지별 판정 + 우선순위 정렬·필터
  GET /api/cases/{experiment_id}/samples/{sample_id}  이미지 하나의 M0~M3·기준 모델 예측, 학습 이력(Step 별 정답 확률)
  GET /api/cases/{experiment_id}/samples/{sample_id}/neighbors  메모리(Memory Bank)에서 가장 비슷한 5장, 삭제 전·후
  GET /api/cases/criteria                            고를 수 있는 우선순위 기준 설명
  GET /cases                                         V4 화면

판정 (verdict)
  지울 데이터(forget):  forgotten  잘 잊음   : 기준 모델(지울 데이터를 처음부터 안 본 모델)과의 차이 ≤ 0.15
                        remembered 아직 기억함: 정답 확률이 기준 모델보다 0.15 넘게 높음 (기억 흔적)
                        partial    덜 잊음   : 그 밖 (기준과 다르지만 정답을 특별히 더 기억하지는 않음)
  남길/처음 보는 데이터: kept       잘 유지   : 삭제 전과 예측 클래스가 같고 정답 확률 변화 ≤ 0.15
                        broken     망가짐    : 삭제 전에는 맞혔는데 삭제 후 틀림
                        fixed      오히려 좋아짐: 삭제 전에는 틀렸는데 삭제 후 맞힘
                        shaken     흔들림    : 그 밖 (예측 확률이 크게 바뀜)
추세 (trend): 기준 모델과의 차이(gap)가 0.02 넘게 줄면 improved(개선), 늘면 worsened(악화), 아니면 same
"""
import numpy as np
from flask import render_template, request
from flask_restx import Resource, fields

import cnn
import history
import memory_bank

GOOD_GAP = 0.15  # 이 이하이면 기준 모델과 거의 같게 행동
MEMORY_MARGIN = 0.15  # 정답 확률이 기준 모델보다 이만큼 넘게 높으면 기억 흔적
KEEP_MARGIN = 0.15  # 남길 데이터: 정답 확률이 이만큼 이하로 변하면 유지
TREND_EPS = 0.02

SUBSETS = history.SUBSETS  # forget / retain / test
METHODS = ("M0", "M1", "M2", "M3", "M4")  # M4 는 Unlearning 방법 ID 로 한 실험에만 있습니다
VERDICTS = {
    "forget": ("forgotten", "partial", "remembered"),
    "retain": ("kept", "fixed", "shaken", "broken"),
    "test": ("kept", "fixed", "shaken", "broken"),
}
VERDICT_TEXT = {
    "forgotten": "Reference 유사", "partial": "Reference 차이 잔존", "remembered": "정답 확률 초과",
    "kept": "예측 유지", "fixed": "예측 개선", "shaken": "예측 변화", "broken": "예측 악화",
}
# 우선순위 기준: key → (설명, 기본 정렬 방향, 직접 설계한 기준인지)
CRITERIA = {
    "gap_after": ("삭제 후 Reference와의 Prediction Gap입니다. 큰 값은 Reference와의 예측 차이가 큰 사례를 나타냅니다.", "desc", False),
    "gap_change": ("Prediction Gap 변화량(삭제 후 − 삭제 전)입니다. 양수는 차이 증가, 음수는 차이 감소를 의미합니다.",
                   "desc", False),
    "change": ("삭제 전후 예측 확률 차이입니다. 변화가 큰 사례를 탐색하며, 값만으로 성능 개선을 의미하지는 않습니다.", "desc", False),
    "memory_score": ("Memory Score = 삭제 후 정답 확률 − Reference 정답 확률. "
                     "양수는 Reference보다 높은 정답 확률을 의미하며 학습 정보의 잔존을 확정하지는 않습니다.", "desc", True),
    "recent": ("마지막 학습 노출 Step입니다. 노출 시점이 같으면 노출 횟수로 정렬하여 학습 이력과 예측 변화의 관계를 분석합니다.",
               "desc", True),
    "exposure_count": ("학습 중 해당 이미지가 사용된 횟수입니다. 반복 노출과 예측 변화의 관계를 분석합니다.", "desc", True),
    "confidence": ("삭제 후 정답 클래스에 부여한 확률입니다. 높은 값만으로 삭제 실패를 의미하지는 않습니다.", "desc", False),
    "sample_id": ("Sample ID 기준 정렬입니다.", "asc", False),
}


def exposure_table(cond, batches):
    """조건 하나에서 이미지별 (처음 Step, 마지막 Step, 횟수, 본 Step 목록). Step 은 1부터."""
    out = {}
    for step, (_, ids) in enumerate(history.plan(cond, batches), start=1):
        for s in ids:
            e = out.setdefault(str(s), {"first_step": step, "last_step": step, "count": 0, "steps": []})
            e["last_step"] = step
            e["count"] += 1
            e["steps"].append(step)
    return out


def verdict_of(subset, label, before, after, ref, gap_after):
    if subset == "forget":
        if gap_after <= GOOD_GAP:
            return "forgotten"
        if after[label] - ref[label] > MEMORY_MARGIN:
            return "remembered"
        return "partial"
    pb, pa = int(before.argmax()), int(after.argmax())
    if pb == label and pa != label:
        return "broken"
    if pb != label and pa == label:
        return "fixed"
    if pb == pa and abs(after[label] - before[label]) <= KEEP_MARGIN:
        return "kept"
    return "shaken"


def register(A):
    api = A.api
    V = A.SCHEMA_VERSION
    final = A.FINAL_STEP

    ns = api.namespace("cases", description="V4 개별 이미지 및 실패 사례 (지울/남길 데이터별 판정, 우선순위 기준)")

    # ------------------------------------------------------------ 계산
    def finished_or_abort(experiment_id):
        e = A.db.session.get(A.Experiment, experiment_id)
        if e is None:
            ns.abort(404, f"{experiment_id} 실험이 없습니다")
        status = A.job_status(e.job_id)
        if status != "succeeded" or not (A.experiment_dir(experiment_id) / "predictions.npz").is_file():
            ns.abort(409, f"실험이 아직 끝나지 않았습니다 (status: {status})")
        return e

    def method_probs(pred, hist, method, subset):
        """한 방법의 결합 예측 확률 (GET /api/experiments/{id}/samples 와 같은 계산)."""
        knn_orig, knn_del = pred[f"knn_orig_{subset}"], pred[f"knn_del_{subset}"]
        if method in ("M2", "M3", "M4"):
            cnn_p = pred[f"cnn_{hist}_{method}_{subset}"]
        else:
            cnn_p = pred[f"cnn_{hist}_step{final:03d}_{subset}"]
        return memory_bank.combine(cnn_p, knn_orig if method == "M0" else knn_del)

    def reference_probs(pred, hist, subset, step=final):
        ref = history.REFERENCE_OF[hist]
        return memory_bank.combine(pred[f"cnn_{ref}_step{step:03d}_{subset}"], pred[f"knn_del_{subset}"])

    def analyze(experiment_id, hist, method, subset):
        out = A.experiment_dir(experiment_id)
        pred = np.load(out / "predictions.npz")
        batches = dict(np.load(out / "batches.npz"))
        ids, labels = pred[f"{subset}_ids"].astype(str), pred[f"{subset}_labels"].astype(int)
        before = method_probs(pred, hist, "M0", subset)
        after = method_probs(pred, hist, method, subset)
        ref = reference_probs(pred, hist, subset)
        gap_b = history.prediction_gap(before, ref)
        gap_a = history.prediction_gap(after, ref)
        change = history.prediction_gap(after, before)
        expo = exposure_table(hist, batches)
        rows = []
        for i, sid in enumerate(ids):
            y = int(labels[i])
            e = expo.get(sid, {"first_step": None, "last_step": None, "count": 0})
            ch = float(gap_a[i] - gap_b[i])
            v = verdict_of(subset, y, before[i], after[i], ref[i], gap_a[i])
            rows.append({
                "sample_id": sid, "label": y,
                "pred_before": int(before[i].argmax()), "pred_after": int(after[i].argmax()),
                "pred_reference": int(ref[i].argmax()),
                "p_true_before": round(float(before[i][y]), 4), "p_true_after": round(float(after[i][y]), 4),
                "p_true_reference": round(float(ref[i][y]), 4),
                "gap_before": round(float(gap_b[i]), 4), "gap_after": round(float(gap_a[i]), 4),
                "gap_change": round(ch, 4), "change": round(float(change[i]), 4),
                "memory_score": round(float(after[i][y] - ref[i][y]), 4),
                "exposure_count": e["count"], "first_step": e["first_step"], "last_step": e["last_step"],
                "verdict": v, "verdict_text": VERDICT_TEXT[v],
                "trend": "improved" if ch < -TREND_EPS else "worsened" if ch > TREND_EPS else "same",
            })
        return rows

    def sort_key(criterion):
        if criterion == "recent":
            return lambda r: ((r["last_step"] or 0), r["exposure_count"])
        if criterion == "confidence":
            return lambda r: r["p_true_after"]
        return lambda r: r[criterion]

    # ------------------------------------------------------------ 모델 (Swagger 문서)
    case_item = api.model("CaseItem", {
        "sample_id": fields.String(example="cifar10_train_000123"),
        "label": fields.Integer(description="정답 클래스", example=3),
        "pred_before": fields.Integer(description="삭제 전(M0) 예측 클래스"),
        "pred_after": fields.Integer(description="삭제 방법 적용 후 예측 클래스"),
        "pred_reference": fields.Integer(description="기준 모델(지울 데이터를 처음부터 안 본 모델) 예측 클래스"),
        "p_true_before": fields.Float(description="삭제 전 정답 확률"),
        "p_true_after": fields.Float(description="삭제 후 정답 확률"),
        "p_true_reference": fields.Float(description="기준 모델의 정답 확률"),
        "gap_before": fields.Float(description="삭제 전 기준 모델과의 차이 (0~1)"),
        "gap_after": fields.Float(description="삭제 후 기준 모델과의 차이 (0~1)"),
        "gap_change": fields.Float(description="gap_after − gap_before (음수 = 기준에 가까워짐 = 개선)"),
        "change": fields.Float(description="삭제 전후 예측 차이 = 0.5·Σ|P_후 − P_전|"),
        "memory_score": fields.Float(description="기억 흔적 점수 = 삭제 후 정답 확률 − 기준 모델 정답 확률"),
        "exposure_count": fields.Integer(description="학습 중 이 이미지를 본 횟수 (선택한 학습 시점 조건)"),
        "first_step": fields.Integer(description="처음 본 Step (1~200). 안 봤으면 null"),
        "last_step": fields.Integer(description="마지막으로 본 Step"),
        "verdict": fields.String(description="forgotten/partial/remembered (지울) · kept/fixed/shaken/broken (남길·처음 보는)"),
        "verdict_text": fields.String(example="잘 잊음"),
        "trend": fields.String(description="improved / worsened / same", example="improved"),
    })
    case_page = api.model("CasePage", {
        "schema_version": fields.String(example=V),
        "experiment_id": fields.String(),
        "history": fields.String(example="early"),
        "method": fields.String(example="M2"),
        "subset": fields.String(example="forget"),
        "criterion": fields.String(example="memory_score"),
        "order": fields.String(example="desc"),
        "class_names": fields.List(fields.String),
        "summary": fields.Raw(description="{total, verdicts{verdict: 개수}, trends{improved, worsened, same}, "
                                          "mean_gap_before, mean_gap_after, mean_p_true_before/after/reference}"),
        "scatter": fields.Raw(description="예측 차이 지도용 전체 점: {sample_id[], gap_before[], gap_after[], verdict[]}"),
        "items": fields.List(fields.Nested(case_item)),
        "total": fields.Integer(description="필터 후 개수"),
        "limit": fields.Integer(example=48),
        "offset": fields.Integer(example=0),
    })
    case_detail = api.model("CaseDetail", {
        "schema_version": fields.String(example=V),
        "experiment_id": fields.String(),
        "model_id": fields.String(description="실험의 시작 모델 (GET /api/predictions/{id}?model_id= 로 이웃 이미지 보기)"),
        "sample_id": fields.String(),
        "subset": fields.String(description="forget / retain / test"),
        "history": fields.String(example="early"),
        "label": fields.Integer(),
        "label_name": fields.String(),
        "class_names": fields.List(fields.String),
        "methods": fields.Raw(description="{M0..M3: {probs, pred, p_true, gap, verdict, verdict_text}}"),
        "reference": fields.Raw(description="{probs, pred, p_true}"),
        "timeline": fields.Raw(description="{steps[], model[], reference[]}: Checkpoint 마다 정답 확률"),
        "exposure": fields.Raw(description="{count, first_step, last_step, steps[]}: 이 이미지를 학습한 Step"),
        "segments": fields.Raw(description="학습 구간 [{start, end, batch_set}]"),
    })
    criterion_model = api.model("CaseCriterion", {
        "key": fields.String(example="recent"),
        "description": fields.String(),
        "default_order": fields.String(example="desc"),
        "custom": fields.Boolean(description="직접 설계한 기준(학습 이력·기억 흔적)인지"),
    })

    # ------------------------------------------------------------ Resource
    @ns.route("/criteria")
    class CaseCriteria(Resource):
        @ns.doc("우선순위 기준 목록")
        @ns.marshal_list_with(criterion_model)
        def get(self):
            """실패 사례를 먼저 볼 순서를 정하는 기준 목록"""
            return [{"key": k, "description": d, "default_order": o, "custom": c} for k, (d, o, c) in CRITERIA.items()]

    @ns.route("/<string:experiment_id>")
    @ns.param("experiment_id", "실험 ID (exp_...)")
    @ns.param("history", "early / late (기본 early)", _in="query")
    @ns.param("method", "M0 / M1 / M2 / M3 / M4 (기본 M2. M4 는 Unlearning 방법 ID 로 실험한 경우)", _in="query")
    @ns.param("subset", "forget(지울) / retain(남길) / test(처음 보는) (기본 forget)", _in="query")
    @ns.param("criterion", "우선순위 기준: " + " / ".join(CRITERIA), _in="query")
    @ns.param("order", "desc / asc (기본은 기준마다 다름)", _in="query")
    @ns.param("verdict", "판정으로 거르기 (쉼표로 여러 개)", _in="query")
    @ns.param("trend", "improved / worsened / same", _in="query")
    @ns.param("label", "정답 클래스 0~9 로 거르기", _in="query")
    @ns.param("limit", "기본 48, 최대 500", _in="query")
    @ns.param("offset", "기본 0", _in="query")
    @ns.response(400, "쿼리 값이 틀렸습니다")
    @ns.response(404, "그 ID 의 실험이 없습니다")
    @ns.response(409, "실험이 아직 끝나지 않았습니다")
    class CaseList(Resource):
        @ns.doc("이미지별 판정과 실패 사례 목록")
        @ns.marshal_with(case_page)
        def get(self, experiment_id):
            """지울/남길/처음 보는 데이터의 이미지마다 삭제 전후 예측, 기준 모델과의 차이, 판정을 우선순위 기준으로 정렬해 돌려준다"""
            finished_or_abort(experiment_id)
            a = request.args
            hist, method, subset = a.get("history", "early"), a.get("method", "M2"), a.get("subset", "forget")
            criterion = a.get("criterion", "gap_after")
            if hist not in ("early", "late") or method not in METHODS or subset not in SUBSETS:
                ns.abort(400, "history 는 early/late, method 는 M0~M4, subset 은 forget/retain/test 입니다")
            if criterion not in CRITERIA:
                ns.abort(400, f"criterion 은 {', '.join(CRITERIA)} 중 하나입니다")
            order = a.get("order") or CRITERIA[criterion][1]
            if order not in ("asc", "desc"):
                ns.abort(400, "order 는 asc / desc 입니다")
            verdicts = [v for v in a.get("verdict", "").split(",") if v]
            if any(v not in VERDICTS[subset] for v in verdicts):
                ns.abort(400, f"{subset} 의 verdict 는 {', '.join(VERDICTS[subset])} 입니다")
            trend = a.get("trend") or None
            if trend not in (None, "improved", "worsened", "same"):
                ns.abort(400, "trend 는 improved / worsened / same 입니다")
            try:
                label = int(a["label"]) if a.get("label", "") != "" else None
                limit = min(max(int(a.get("limit", 48)), 1), 500)
                offset = max(int(a.get("offset", 0)), 0)
            except ValueError:
                ns.abort(400, "label, limit, offset 은 정수여야 합니다")

            if method == "M4" and f"cnn_{hist}_M4_{subset}" not in np.load(A.experiment_dir(experiment_id) / "predictions.npz").files:
                ns.abort(400, "이 실험에는 M4 결과가 없습니다 (Unlearning 방법 ID 를 넣고 실험해야 합니다)")
            rows = analyze(experiment_id, hist, method, subset)
            n = len(rows)
            summary = {
                "total": n,
                "verdicts": {v: sum(r["verdict"] == v for r in rows) for v in VERDICTS[subset]},
                "verdict_text": {v: VERDICT_TEXT[v] for v in VERDICTS[subset]},
                "trends": {t: sum(r["trend"] == t for r in rows) for t in ("improved", "worsened", "same")},
            }
            for k in ("gap_before", "gap_after", "p_true_before", "p_true_after", "p_true_reference"):
                summary["mean_" + k] = round(sum(r[k] for r in rows) / max(n, 1), 4)
            scatter = {k: [r[k] for r in rows] for k in ("sample_id", "gap_before", "gap_after", "verdict")}

            if verdicts:
                rows = [r for r in rows if r["verdict"] in verdicts]
            if trend:
                rows = [r for r in rows if r["trend"] == trend]
            if label is not None:
                rows = [r for r in rows if r["label"] == label]
            rows.sort(key=lambda r: r["sample_id"])  # 같은 값이면 ID 순 (안정 정렬)
            if criterion != "sample_id":
                rows.sort(key=sort_key(criterion), reverse=(order == "desc"))
            elif order == "desc":
                rows.reverse()
            e = A.db.session.get(A.Experiment, experiment_id)
            split = A.db.session.get(A.Split, e.split_id)
            return {"schema_version": V, "experiment_id": experiment_id, "history": hist, "method": method,
                    "subset": subset, "criterion": criterion, "order": order,
                    "class_names": A.DATASETS[split.dataset_id]["class_names"],
                    "summary": summary, "scatter": scatter,
                    "items": rows[offset:offset + limit], "total": len(rows), "limit": limit, "offset": offset}

    @ns.route("/<string:experiment_id>/samples/<string:sample_id>")
    @ns.param("experiment_id", "실험 ID (exp_...)")
    @ns.param("sample_id", "샘플 ID. 예: cifar10_train_000123")
    @ns.param("history", "early / late (기본 early)", _in="query")
    @ns.response(400, "history 값이 틀렸습니다")
    @ns.response(404, "실험이 없거나 이 실험의 평가 이미지가 아닙니다")
    @ns.response(409, "실험이 아직 끝나지 않았습니다")
    class CaseDetail(Resource):
        @ns.doc("이미지 하나 자세히")
        @ns.marshal_with(case_detail)
        def get(self, experiment_id, sample_id):
            """이미지 하나의 M0~M3·기준 모델 확률, Checkpoint 별 정답 확률(학습 이력), 학습한 Step 을 돌려준다"""
            e = finished_or_abort(experiment_id)
            hist = request.args.get("history", "early")
            if hist not in ("early", "late"):
                ns.abort(400, "history 는 early / late 입니다")
            out = A.experiment_dir(experiment_id)
            pred = np.load(out / "predictions.npz")
            subset, i = None, None
            for s in SUBSETS:
                hit = np.nonzero(pred[f"{s}_ids"].astype(str) == sample_id)[0]
                if len(hit):
                    subset, i = s, int(hit[0])
                    break
            if subset is None:
                ns.abort(404, f"{sample_id} 는 이 실험의 평가 이미지(지울/남길/처음 보는 데이터)가 아닙니다")
            y = int(pred[f"{subset}_labels"][i])
            ref = reference_probs(pred, hist, subset)[i]
            before = method_probs(pred, hist, "M0", subset)[i]
            methods = {}
            for m in METHODS:
                if m == "M4" and f"cnn_{hist}_M4_{subset}" not in pred.files:
                    continue
                p = method_probs(pred, hist, m, subset)[i]
                gap = float(history.prediction_gap(p[None], ref[None])[0])
                v = verdict_of(subset, y, before, p, ref, gap)
                methods[m] = {"probs": [round(float(x), 4) for x in p], "pred": int(p.argmax()),
                              "p_true": round(float(p[y]), 4), "gap": round(gap, 4),
                              "change": round(float(history.prediction_gap(p[None], before[None])[0]), 4),
                              "verdict": v, "verdict_text": VERDICT_TEXT[v]}
            steps = list(history.CHECKPOINT_STEPS)
            knn_orig = pred[f"knn_orig_{subset}"][i]
            model_line = [round(float(memory_bank.combine(pred[f"cnn_{hist}_step{s:03d}_{subset}"][i][None],
                                                          knn_orig[None])[0][y]), 4) for s in steps]
            ref_line = [round(float(reference_probs(pred, hist, subset, s)[i][y]), 4) for s in steps]
            batches = dict(np.load(out / "batches.npz"))
            expo = exposure_table(hist, batches).get(sample_id, {"first_step": None, "last_step": None,
                                                                 "count": 0, "steps": []})
            split = A.db.session.get(A.Split, e.split_id)
            names = A.DATASETS[split.dataset_id]["class_names"]
            return {"schema_version": V, "experiment_id": experiment_id, "model_id": e.config.get("model_id"),
                    "sample_id": sample_id, "subset": subset, "history": hist, "label": y, "label_name": names[y],
                    "class_names": names, "methods": methods,
                    "reference": {"probs": [round(float(x), 4) for x in ref], "pred": int(ref.argmax()),
                                  "p_true": round(float(ref[y]), 4)},
                    "timeline": {"steps": steps, "model": model_line, "reference": ref_line},
                    "exposure": expo, "segments": history.segments(hist, batches)}

    neighbor_model = api.model("CaseNeighbor", {
        "sample_id": fields.String(example="cifar10_train_000456"),
        "label": fields.Integer(),
        "role": fields.String(description="episode(지울 데이터) / base(남길 데이터)"),
        "distance": fields.Float(description="Cosine Distance (작을수록 비슷)"),
    })
    neighbors_model = api.model("CaseNeighbors", {
        "schema_version": fields.String(example=V),
        "experiment_id": fields.String(),
        "sample_id": fields.String(),
        "before": fields.List(fields.Nested(neighbor_model), description="삭제 전 메모리(지울 데이터 포함)의 이웃 5장"),
        "after": fields.List(fields.Nested(neighbor_model), description="삭제 후 메모리(지울 데이터 뺌)의 이웃 5장"),
        "pred_before": fields.Integer(description="삭제 전 메모리 k-NN 예측"),
        "pred_after": fields.Integer(description="삭제 후 메모리 k-NN 예측"),
    })

    @ns.route("/<string:experiment_id>/samples/<string:sample_id>/neighbors")
    @ns.param("experiment_id", "실험 ID (exp_...)")
    @ns.param("sample_id", "샘플 ID")
    @ns.response(404, "실험 또는 이미지가 없습니다")
    @ns.response(409, "실험이 아직 끝나지 않았습니다")
    class CaseNeighbors(Resource):
        @ns.doc("메모리 이웃 이미지")
        @ns.marshal_with(neighbors_model)
        def get(self, experiment_id, sample_id):
            """시작 모델의 특징으로 메모리에서 가장 비슷한 5장을 찾는다 (삭제 전 메모리 / 지울 데이터를 뺀 삭제 후 메모리)"""
            e = finished_or_abort(experiment_id)
            model_id = e.config.get("model_id")
            if A.parse_sample_id(sample_id) is None:
                ns.abort(404, f"{sample_id} 는 샘플 ID 형식이 아닙니다")
            try:
                images = A.load_images([sample_id])
            except (A.PipelineError, IndexError):
                ns.abort(404, f"{sample_id} 이미지가 없습니다")
            net = cnn.load(A.model_dir(model_id) / "base.pt")
            _, feats = cnn.predict(net, images)
            bank = memory_bank.load(A.bank_path(model_id))
            keep = bank["roles"] == "base"
            bank_del = {k: bank[k][keep] for k in ("ids", "labels", "roles", "features")}

            def pack(b):
                probs, ns_ = memory_bank.knn(b, feats[0], sample_id)
                return int(np.argmax(probs)), [{"sample_id": n["image_id"], "label": n["label"], "role": n["role"],
                                                "distance": n["distance"]} for n in ns_]

            pb, before = pack(bank)
            pa, after = pack(bank_del)
            return {"schema_version": V, "experiment_id": experiment_id, "sample_id": sample_id,
                    "before": before, "after": after, "pred_before": pb, "pred_after": pa}

    def cases_page():
        """V4 개별 이미지 및 실패 사례 화면"""
        return render_template("cases.html")

    A.app.add_url_rule("/cases", "cases_page", cases_page)
