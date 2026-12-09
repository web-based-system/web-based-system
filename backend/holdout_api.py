"""최종 평가(Holdout) API — 명세서 14장 V6 평가 관리, 팀 규격 v1.1 13장 (finalize → holdout/predict → holdout/evaluate).

app.py 의 기존 코드는 고치지 않고, 맨 아래에서
    import holdout_api
    holdout_api.register(sys.modules[__name__])
로 api·db·테이블·도우미 함수를 넘겨받아 아래 API 와 /holdout 화면을 붙입니다 (cases_api.py 와 같은 방식).

삭제 실험 화면과 따로, "이미 끝낸 실험의 CNN 모델(B1/B2) + 삭제 방법(M0~M3, 개선 Fine-tuning B3)" 하나를 골라
정답을 가려 둔 Holdout 500장으로 마지막 결과를 냅니다. 세 단계는 서로 분리되어 있습니다.

  1) POST /api/holdout/finalize       고른 모델·방법을 확정. 끝난 실험과 같은 설정·시드로 최종 CNN 을 다시 만들고
                                      (M2·M3 는 다시 학습), 저장된 실험 결과와 같은지 확인한 뒤 가중치·해시를 기록 (작업)
  2) POST /api/holdout/predict        확정한 모델로 Holdout 이미지(holdout_inputs.csv 의 PNG)만 읽어 예측.
                                      정답 파일은 열지 않습니다. holdout_predictions.csv 를 만들고 해시를 기록
  3) POST /api/holdout/evaluate       예측 파일·모델 해시가 확정 때와 같은지 확인한 뒤에만 holdout_labels.csv 를 열어 채점

  GET  /api/holdout/options                       고를 수 있는 모델(끝난 실험)과 방법, 이전 최종 평가 횟수
  GET  /api/holdout/files/{split_id}              분할의 Holdout 입력·정답 파일 상태 (정답 값은 보여 주지 않음)
  GET  /api/holdout/finalizations/{id}            확정 기록
  GET  /api/holdout/predictions/{id}/file         holdout_predictions.csv 내려받기
  GET  /api/holdout/evaluations                   지금까지의 최종 평가 기록
  GET  /api/holdout/evaluations/{id}              최종 평가 결과 하나
  GET  /holdout                                   V6 화면

Holdout 에서 함께 예측하는 모델 (Gap 계산용, B-STEP5-results 의 step5/final_eval/score.py 와 같은 방식)
  final        고른 방법을 적용한 최종 모델
  M0           같은 학습 시점의 삭제 전 모델 (Gap 감소량 기준). 고른 방법이 M0 이면 생략
  reference    지울 데이터를 처음부터 안 본 기준 모델 (R_early / R_late)
  reference_ft M2(B3 포함)일 때만: 기준 모델에도 같은 추가 학습을 한 것 (paired_finetuned)
prediction_type: model (CNN 만) / knn (Memory Bank k-NN, Base 특징) / combined (0.8·CNN + 0.2·k-NN)
"""
import csv
import hashlib
import json
import time
import io

import numpy as np
import torch
from flask import Response, render_template, request
from flask_restx import Resource, fields
from PIL import Image
from sklearn.metrics import f1_score

import cnn
import history
import improve
import m4
import memory_bank

METHODS = ("M0", "M1", "M2", "M3", "M4")
KINDS = ("model", "knn", "combined")
REPRO_TOLERANCE = 1e-3  # 다시 만든 최종 모델의 지울 데이터 확률이 저장된 실험 결과와 이 이내로 같아야 함


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_reproduction(info, abort):
    check = info.get("reproduction_check") if isinstance(info, dict) else None
    if not isinstance(check, dict) or check.get("passed") is not True:
        abort(409, "모델 재현에 실패했거나 검증 정보가 없습니다. 다시 확정해 주세요 (MIA 차단)")


def prediction_consistency(root, path, sha, abort):
    """예측별 증거를 검증합니다. 과거 예측에는 증거를 소급 생성하지 않습니다."""
    try:
        p = root / path
        proof = json.loads(p.with_suffix(".models.json").read_text())
        require_reproduction(proof, abort)
        states = proof["model_states"]
        if (proof["predictions_sha256"] != sha or file_sha256(p) != sha
                or file_sha256(p.with_suffix(".forget.npz")) != proof["forget_sha256"]):
            raise ValueError("prediction hash mismatch")
        for name in ("final", "M0", "reference"):
            pair = states[name]
            if (not isinstance(pair, dict) or not isinstance(pair.get("forget"), str)
                    or not pair["forget"] or pair["forget"] != pair.get("holdout")):
                raise ValueError("model state mismatch")
        if states["final"]["holdout"] != proof["model_state_sha256"]:
            raise ValueError("final model mismatch")
        return proof
    except (OSError, ValueError, KeyError, TypeError):
        abort(409, "Forget/Holdout 모델 상태가 불일치하거나 검증 정보가 없습니다. Holdout 예측·평가를 다시 생성해 주세요")


def register(A):
    api, db = A.api, A.db
    V = A.SCHEMA_VERSION
    final_step = A.FINAL_STEP

    # ------------------------------------------------------------ 기록 테이블 (새 테이블만)
    class HoldoutFinalizationTable(db.Model):
        __tablename__ = "holdout_finalization"
        finalization_id = db.Column(db.String(40), primary_key=True)  # fin_ + UUID
        job_id = db.Column(db.String(40), nullable=False, unique=True)
        experiment_id = db.Column(db.String(40), nullable=False)
        run_id = db.Column(db.String(40))  # 다시 실행한 결과(B3 등)를 고른 경우
        history = db.Column(db.String(10), nullable=False)
        method = db.Column(db.String(4), nullable=False)
        model_tag = db.Column(db.String(4))
        run_mode = db.Column(db.String(10))
        created_at = db.Column(db.DateTime(timezone=True), default=A.utc_now)

    class HoldoutPredictionTable(db.Model):
        __tablename__ = "holdout_prediction"
        predictions_id = db.Column(db.String(40), primary_key=True)  # hpred_ + UUID
        finalization_id = db.Column(db.String(40), nullable=False)
        path = db.Column(db.String(300), nullable=False)
        sha256 = db.Column(db.String(64), nullable=False)
        n_samples = db.Column(db.Integer, nullable=False)
        created_at = db.Column(db.DateTime(timezone=True), default=A.utc_now)

    class HoldoutEvaluationTable(db.Model):
        __tablename__ = "holdout_evaluation"
        evaluation_id = db.Column(db.String(40), primary_key=True)  # heval_ + UUID
        finalization_id = db.Column(db.String(40), nullable=False)
        predictions_id = db.Column(db.String(40), nullable=False)
        result = db.Column(db.JSON, nullable=False)
        created_at = db.Column(db.DateTime(timezone=True), default=A.utc_now)

    Fin, Pred, Eval = HoldoutFinalizationTable, HoldoutPredictionTable, HoldoutEvaluationTable
    with A.app.app_context():
        db.create_all()  # 새 테이블만 만듭니다

    ns = api.namespace("holdout", description="V6 최종 평가: 모델 확정 → 정답 없이 Holdout 예측 → 정답 대조")

    # ------------------------------------------------------------ 도우미
    def holdout_dir(fin_id):
        return A.ARTIFACTS_DIR / "holdout" / fin_id

    def target_key(experiment_id, run_id, hist, method):
        return f"{experiment_id}|{run_id or ''}|{hist}|{method}"

    def finished_experiment(experiment_id):
        e = db.session.get(A.Experiment, experiment_id)
        if e is None:
            ns.abort(404, f"{experiment_id} 실험이 없습니다")
        status = A.job_status(e.job_id)
        if status != "succeeded" or not (A.experiment_dir(experiment_id) / "metrics.json").is_file():
            ns.abort(409, f"실험이 아직 끝나지 않았습니다 (status: {status})")
        return e

    def base_config(e):
        m = db.session.get(A.TrainedModel, (e.config or {}).get("model_id"))
        return m.config if m else {}

    def run_tag(run, e):
        """다시 실행한 결과의 구분 (개선 Fine-tuning M2 이면 B3)."""
        return improve.tag_rows([{"run_id": run.run_id, "method": run.method, "config": run.config}],
                                base_config(e))[0]["model_tag"]

    def experiment_row(e, run, hist, method):
        """삭제 실험 화면에서 보던 그 행 (GET /api/experiments/{id}/metrics 와 같은 값)."""
        if run is not None:
            row = json.loads((A.ARTIFACTS_DIR / "unlearning" / run.run_id / "row.json").read_text())
        else:
            rows = json.loads((A.experiment_dir(e.experiment_id) / "metrics.json").read_text())["rows"]
            row = next((r for r in rows if r["history"] == hist and r["method"] == method and not r.get("run_id")),
                       None)
        if row is None:
            return None
        keep = ("history", "method", "reference", "accuracy", "loss", "gap", "gap_reduction", "cost",
                "rollback_check", "gap_vs_reference_ft")
        out = {k: row.get(k) for k in keep}
        out["mia_auc"] = (row.get("mia") or {}).get("auc")
        out["cnn"] = {k: (row.get("cnn") or {}).get(k) for k in ("accuracy", "gap", "mia_auc")}
        return out

    def stored_forget_probs(e, run, hist, method):
        if run is not None:
            return np.load(A.ARTIFACTS_DIR / "unlearning" / run.run_id / "predictions.npz")["cnn_forget"]
        pred = np.load(A.experiment_dir(e.experiment_id) / "predictions.npz")
        if method in ("M2", "M3", "M4"):
            return pred[f"cnn_{hist}_{method}_forget"]
        return pred[f"cnn_{hist}_step{final_step:03d}_forget"]

    def holdout_inputs(data_dir, dataset_id):
        """holdout_inputs.csv (sample_id, input_path) 중 이 데이터셋의 행. 정답 파일은 읽지 않습니다."""
        path = A.PROJECT_ROOT / data_dir / "holdout" / "holdout_inputs.csv"
        if not path.is_file():
            return None, path
        rows = [r for r in A.read_csv(path) if r["sample_id"].startswith(f"{dataset_id}_")]
        return sorted(rows, key=lambda r: r["sample_id"]), path

    def holdout_labels(data_dir, dataset_id):
        """정답 대조 단계에서만 부릅니다 (명세서 3.3 정답 가림, 팀 규격 13장)."""
        path = A.PROJECT_ROOT / data_dir / "holdout" / "holdout_labels.csv"
        if not path.is_file():
            ns.abort(409, "Holdout 정답 파일(holdout_labels.csv)이 없습니다")
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        labels = {
            r["sample_id"]: int(r["label"])
            for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
            if r["sample_id"].startswith(f"{dataset_id}_")
        }
        return labels, sha

    def fin_info(fin_id):
        path = holdout_dir(fin_id) / "finalization.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def get_fin_or_abort(fin_id, need_done=True):
        f = db.session.get(Fin, fin_id)
        if f is None:
            ns.abort(404, f"{fin_id} 확정 기록이 없습니다")
        if need_done:
            status = A.job_status(f.job_id)
            if status != "succeeded":
                ns.abort(409, f"모델 확정 작업이 끝나지 않았습니다 (status: {status})")
        return f

    def check_fin_files(info):
        """확정 때 기록한 해시와 지금 파일이 같은지."""
        bad = [name for name, (path, sha) in info["files"].items()
               if not (A.PROJECT_ROOT / path).is_file() or file_sha256(A.PROJECT_ROOT / path) != sha]
        if bad:
            ns.abort(409, f"확정한 뒤 파일이 바뀌었습니다: {', '.join(bad)}. 다시 확정해 주세요")

    def eval_count(key):
        return sum(1 for ev in Eval.query.all() if ev.result.get("target_key") == key)

    # ------------------------------------------------------------ 1) 확정 작업
    def finalize_work(fin_id, v, e_id, run_id, hist, method, config):
        def work(report):
            e = db.session.get(A.Experiment, e_id)
            run = db.session.get(A.ExperimentRun, run_id) if run_id else None
            out = holdout_dir(fin_id)
            out.mkdir(parents=True, exist_ok=True)
            exp_dir = A.experiment_dir(e_id)
            ckpt_dir = exp_dir / "checkpoints"
            ref = history.REFERENCE_OF[hist]
            final_ckpt = ckpt_dir / f"{hist}_step{final_step:03d}.pt"
            ref_ckpt = ckpt_dir / f"{ref}_step{final_step:03d}.pt"
            base_path = A.model_dir(v["model_id"]) / "base.pt"
            bank_file = A.bank_path(v["model_id"])
            seed = config["seed"]
            started = time.perf_counter()

            files = {"base_model": base_path, "memory_bank": bank_file, "m0_checkpoint": final_ckpt,
                     "reference_checkpoint": ref_ckpt}
            if method in ("M0", "M1"):  # CNN 은 학습 시점의 마지막 Checkpoint 그대로
                report("finalize", 0.3, "마지막 중간 저장 지점 불러오기")
                model = history.load_model(final_ckpt)
                ref_ft = None
            else:  # M2 / M3 는 실험 때와 같은 설정·시드로 다시 만듭니다 (run_method 와 같은 함수)
                report("loading_data", 0.1, "학습 이미지 불러오기")
                data_dir = A.PROJECT_ROOT / v["data_dir"]
                train_ids, train_labels = A.split_samples(data_dir, v["dataset_id"], "train")
                store = history.ImageStore(train_ids, A.load_images(train_ids), train_labels)
                val_ids, val_labels = A.split_samples(data_dir, v["dataset_id"], "validation")
                validation = (val_ids, val_labels, A.load_images(val_ids))
                batches = dict(np.load(exp_dir / "batches.npz"))
                report("finalize", 0.4, f"{method} 최종 모델 다시 만들기")
                ref_ft = None
                if method == "M2":
                    model, _ = improve.fine_tune(final_ckpt, batches, store, config, seed, validation)
                    report("finalize", 0.7, "기준 모델에도 같은 추가 학습")
                    ref_ft, _ = improve.fine_tune(ref_ckpt, batches, store, config, seed, validation)
                elif method == "M4":  # Unlearning 개선(M4): 실험 때 복사해 둔 config.m4 설정 그대로 다시 만듭니다
                    model, ref_ft, _, _ = m4.run(hist, ckpt_dir, batches, store, config, seed,
                                                 config["m4"]["params"], validation, final_step)
                else:
                    model, _ = history.rollback_replay(hist, ckpt_dir, base_path, batches, store, config, seed)

            report("verify", 0.85, "저장된 실험 결과와 같은지 확인")
            torch.save(model.state_dict(), out / "final.pt")
            files["final_model"] = out / "final.pt"
            if ref_ft is not None:
                torch.save(ref_ft.state_dict(), out / "reference_ft.pt")
                files["reference_ft_model"] = out / "reference_ft.pt"

            pred = np.load(exp_dir / "predictions.npz")
            forget_ids = [str(s) for s in pred["forget_ids"]]
            now = cnn.predict(model, A.load_images(forget_ids))[0]
            stored = stored_forget_probs(e, run, hist, method)
            diff = float(np.abs(now - stored).max())

            info = {
                "schema_version": V,
                "finalization_id": fin_id,
                "experiment_id": e_id, "run_id": run_id, "history": hist, "method": method,
                "reference": ref,
                "model_id": v["model_id"], "dataset_id": v["dataset_id"], "scenario": v["scenario"],
                "data_dir": v["data_dir"], "split_id": e.split_id, "deletion_request_id": e.deletion_request_id,
                "run_mode": e.run_mode,
                "model_tag": run_tag(run, e) if run else improve.model_tag(base_config(e)),
                "base_model_tag": improve.model_tag(base_config(e)),
                "config": config,
                "config_sha256": A.sha256_json(config),
                "model_state_sha256": history.state_hash(model),
                "feature_pipeline": "Base 모델 특징(128차원) + Memory Bank k-NN 5개, 결합 0.8·CNN + 0.2·k-NN",
                "files": {k: [A.rel_path(p), file_sha256(p)] for k, p in files.items()},
                "reproduction_check": {"subset": "forget", "max_abs_diff": diff, "tolerance": REPRO_TOLERANCE,
                                       "passed": diff <= REPRO_TOLERANCE},
                "experiment_row": experiment_row(e, run, hist, method),
                "seconds": round(time.perf_counter() - started, 3),
                "finalized_at": A.utc_now().isoformat(),
            }
            (out / "finalization.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
            return {"finalization_id": fin_id, "reproduction_check": info["reproduction_check"],
                    "file": A.rel_path(out / "finalization.json")}

        return work

    # ------------------------------------------------------------ 2) 정답 없이 예측
    def load_png(path):
        img = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        return img

    def predict_holdout(f, info):
        require_reproduction(info, ns.abort)
        rows, inputs_path = holdout_inputs(info["data_dir"], info["dataset_id"])
        if not rows:
            ns.abort(409, f"Holdout 입력 파일이 없거나 비어 있습니다: {A.rel_path(inputs_path)}")
        root = A.PROJECT_ROOT / info["data_dir"]
        missing = [r["input_path"] for r in rows if not (root / r["input_path"]).is_file()]
        if missing:
            ns.abort(409, f"Holdout 이미지 {len(missing)}장이 없습니다 (예: {missing[0]})")
        ids = [r["sample_id"] for r in rows]
        images = np.stack([load_png(root / r["input_path"]) for r in rows])

        P = A.PROJECT_ROOT
        files = {k: P / p for k, (p, _) in info["files"].items()}
        _, feats = cnn.predict(cnn.load(files["base_model"]), images)
        bank = memory_bank.load(files["memory_bank"])
        keep = bank["roles"] == "base"
        bank_del = {k: bank[k][keep] for k in ("ids", "labels", "roles", "features")}
        knn_orig = np.stack([memory_bank.knn(bank, x)[0] for x in feats])
        knn_del = np.stack([memory_bank.knn(bank_del, x)[0] for x in feats])

        targets = {"final": (files["final_model"], knn_orig if info["method"] == "M0" else knn_del)}
        if info["method"] != "M0":
            targets["M0"] = (files["m0_checkpoint"], knn_orig)
        targets["reference"] = (files["reference_checkpoint"], knn_del)
        if "reference_ft_model" in files:
            targets["reference_ft"] = (files["reference_ft_model"], knn_del)

        with np.load(A.experiment_dir(f.experiment_id) / "predictions.npz") as stored:
            forget_images = A.load_images([str(s) for s in stored["forget_ids"]])
            forget_probs = {"forget_labels": stored["forget_labels"].copy()}
        states = {}
        out_rows = []
        for name, (path, knn_p) in targets.items():
            model = history.load_model(path)
            before = history.state_hash(model)
            cnn_p = cnn.predict(model, images)[0]
            forget_probs[name] = cnn.predict(model, forget_images)[0]
            after = history.state_hash(model)
            if before != after or (name == "final" and before != info.get("model_state_sha256")):
                ns.abort(409, "예측 과정에서 모델 상태가 변경되었습니다 (MIA 차단)")
            states[name] = {"forget": after, "holdout": before}
            probs = {"model": cnn_p, "knn": knn_p, "combined": memory_bank.combine(cnn_p, knn_p)}
            for kind in KINDS:
                for sid, p in zip(ids, probs[kind]):
                    p = [round(float(x), 6) for x in p]
                    out_rows.append({"sample_id": sid, "model_id": f"{f.finalization_id}:{name}",
                                     "prediction_type": kind, "predicted_label": int(np.argmax(p)),
                                     "probabilities_json": json.dumps(p)})
        pred_id = A.new_id("hpred")
        path = holdout_dir(f.finalization_id) / f"holdout_predictions_{pred_id}.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["sample_id", "model_id", "prediction_type", "predicted_label",
                                               "probabilities_json"])
            w.writeheader()
            w.writerows(out_rows)
        if "M0" not in states:
            # M0 선택 시 final CNN과 M0 CNN은 동일합니다.
            states["M0"] = dict(states["final"])
            forget_probs["M0"] = forget_probs["final"]
        np.savez(path.with_suffix(".forget.npz"), **forget_probs)
        proof = {"reproduction_check": info["reproduction_check"],
                 "model_state_sha256": info["model_state_sha256"], "model_states": states,
                 "predictions_sha256": file_sha256(path),
                 "forget_sha256": file_sha256(path.with_suffix(".forget.npz"))}
        path.with_suffix(".models.json").write_text(json.dumps(proof))
        p = Pred(predictions_id=pred_id, finalization_id=f.finalization_id, path=A.rel_path(path),
                 sha256=file_sha256(path), n_samples=len(ids))
        db.session.add(p)
        db.session.commit()
        return p, list(targets)

    # ------------------------------------------------------------ 3) 정답 대조
    def score(info, pred, labels):
        by = {}
        with open(A.PROJECT_ROOT / pred.path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if set(r) != {"sample_id", "model_id", "prediction_type", "predicted_label", "probabilities_json"}:
                    ns.abort(409, "예측 파일 열이 규격과 다릅니다 (정답 열이 있으면 안 됨)")
                name = r["model_id"].split(":", 1)[1]
                by.setdefault((name, r["prediction_type"]), {})[r["sample_id"]] = json.loads(r["probabilities_json"])
        ids = sorted(labels)
        for key, block in by.items():
            if sorted(block) != ids:
                ns.abort(409, f"예측 파일의 sample_id 가 Holdout 정답 목록과 다릅니다 ({key[0]}·{key[1]})")
        y = np.array([labels[s] for s in ids])
        arrays = {key: np.array([block[s] for s in ids]) for key, block in by.items()}
        names = sorted({k[0] for k in arrays}, key=["final", "M0", "reference", "reference_ft"].index)

        models = {}
        for name in names:
            models[name] = {}
            for kind in KINDS:
                p = arrays[(name, kind)]
                models[name][kind] = {
                    "accuracy": history.accuracy(p, y),
                    "cross_entropy": history.mean_loss(p, y),
                    "macro_f1": round(float(f1_score(y, p.argmax(1), average="macro", labels=list(range(10)),
                                                     zero_division=0)), 4),
                    "class_accuracy": history.class_accuracy(p, y),
                    "correct": int((p.argmax(1) == y).sum()),
                }

        def gap(a, b, kind):
            return history.mean_gap(arrays[(a, kind)], arrays[(b, kind)])

        gaps = {}
        for kind in KINDS:
            g = {"final_vs_reference": gap("final", "reference", kind)}
            if "M0" in names:
                g["m0_vs_reference"] = gap("M0", "reference", kind)
                g["gap_reduction"] = round(g["m0_vs_reference"] - g["final_vs_reference"], 4)
                g["final_vs_m0"] = gap("final", "M0", kind)
            if "reference_ft" in names:
                g["final_vs_reference_ft"] = gap("final", "reference_ft", kind)
            gaps[kind] = g
        return {"n_samples": len(ids), "class_counts": np.bincount(y, minlength=10).tolist(),
                "models": models, "gap": gaps}

    # ------------------------------------------------------------ 응답 모델
    fin_input = api.model("HoldoutFinalizeInput", {
        "experiment_id": fields.String(required=True, description="끝난 실험 (B1/B2 CNN 모델이 정해짐)",
                                       example="exp_3f2a..."),
        "history": fields.String(description="early / late (run_id 를 주면 그 실행의 값)", example="early"),
        "method": fields.String(description="M0 / M1 / M2 / M3 (run_id 를 주면 그 실행의 값)", example="M2"),
        "run_id": fields.String(description="POST /api/unlearning 로 다시 실행한 결과 (예: 개선 Fine-tuning B3)"),
    })
    fin_model = api.model("HoldoutFinalization", {
        "schema_version": fields.String(example=V),
        "finalization_id": fields.String(example="fin_3f2a..."),
        "job_id": fields.String(example="job_3f2a..."),
        "status": fields.String(example="queued"),
        "experiment_id": fields.String(), "run_id": fields.String(), "history": fields.String(),
        "method": fields.String(), "model_tag": fields.String(example="B2"), "run_mode": fields.String(),
        "previous_evaluations": fields.Integer(description="같은 모델·방법으로 이미 한 최종 평가 횟수"),
        "info": fields.Raw(description="확정 기록 (해시, 재현 확인, 삭제 실험 결과 행). 작업이 끝나야 채워짐"),
        "created_at": fields.DateTime(),
    })
    pred_input = api.model("HoldoutPredictInput", {
        "finalization_id": fields.String(required=True, example="fin_3f2a..."),
    })
    pred_model = api.model("HoldoutPredictions", {
        "schema_version": fields.String(example=V),
        "predictions_id": fields.String(example="hpred_3f2a..."),
        "finalization_id": fields.String(),
        "path": fields.String(description="holdout_predictions.csv 위치 (정답 열 없음)"),
        "sha256": fields.String(),
        "n_samples": fields.Integer(example=500),
        "models": fields.List(fields.String, description="함께 예측한 모델 (final / M0 / reference / reference_ft)"),
        "created_at": fields.DateTime(),
    })
    eval_input = api.model("HoldoutEvaluateInput", {
        "finalization_id": fields.String(required=True),
        "predictions_id": fields.String(required=True),
    })
    eval_model = api.model("HoldoutEvaluation", {
        "schema_version": fields.String(example=V),
        "evaluation_id": fields.String(example="heval_3f2a..."),
        "finalization_id": fields.String(), "predictions_id": fields.String(),
        "result": fields.Raw(description="{target, holdout{models{final|M0|reference|reference_ft}{model|knn|combined}"
                                         "{accuracy, cross_entropy, macro_f1, class_accuracy}}, gap{...}}, "
                                         "experiment_row, checks, warnings}"),
        "created_at": fields.DateTime(),
    })
    eval_list_model = api.model("HoldoutEvaluationList", {
        "schema_version": fields.String(example=V),
        "items": fields.Raw(description="최근 순 [{evaluation_id, created_at, target, summary}]"),
    })
    options_model = api.model("HoldoutOptions", {
        "schema_version": fields.String(example=V),
        "experiments": fields.Raw(description="[{experiment_id, dataset_id, scenario, run_mode, model_tag, "
                                              "split_id, created_at, runs[...], evaluations{target_key: 횟수}}]"),
        "methods": fields.Raw(description="방법 설명"),
    })
    files_model = api.model("HoldoutFiles", {
        "schema_version": fields.String(example=V),
        "split_id": fields.String(), "dataset_id": fields.String(),
        "inputs_file": fields.Raw(description="{path, exists, rows, images_present, sha256}"),
        "labels_file": fields.Raw(description="{path, exists, rows, ids_match} — 정답 값은 보여 주지 않음"),
    })

    def fin_view(f):
        info = fin_info(f.finalization_id) if A.job_status(f.job_id) == "succeeded" else None
        return {"schema_version": V, "finalization_id": f.finalization_id, "job_id": f.job_id,
                "status": A.job_status(f.job_id), "experiment_id": f.experiment_id, "run_id": f.run_id,
                "history": f.history, "method": f.method, "model_tag": f.model_tag, "run_mode": f.run_mode,
                "previous_evaluations": eval_count(target_key(f.experiment_id, f.run_id, f.history, f.method)),
                "info": info, "created_at": f.created_at}

    # ------------------------------------------------------------ API
    @ns.route("/options")
    class HoldoutOptions(Resource):
        @ns.doc("고를 수 있는 모델과 방법")
        @ns.marshal_with(options_model)
        def get(self):
            """끝난 실험(= B1/B2 CNN 모델)과, 그 실험에서 고를 수 있는 삭제 방법·다시 실행한 결과를 돌려준다"""
            counts = {}
            for ev in Eval.query.all():
                k = ev.result.get("target_key")
                counts[k] = counts.get(k, 0) + 1
            items = []
            for e in A.Experiment.query.order_by(A.Experiment.created_at.desc()):
                if A.job_status(e.job_id) != "succeeded":
                    continue
                split = db.session.get(A.Split, e.split_id)
                req = db.session.get(A.DeletionRequest, e.deletion_request_id)
                runs = []
                for r in A.ExperimentRun.query.filter_by(experiment_id=e.experiment_id).order_by(
                        A.ExperimentRun.created_at):
                    if A.job_status(r.job_id) == "succeeded":
                        runs.append({"run_id": r.run_id, "history": r.history, "method": r.method,
                                     "model_tag": run_tag(r, e), "created_at": r.created_at.isoformat(),
                                     "config": {k: r.config.get(k) for k in
                                                ("ft_steps", "ft_lr", "ft_layers", "ft_retain",
                                                 "ft_early_stopping") if k in r.config}})
                items.append({
                    "experiment_id": e.experiment_id, "model_id": e.config.get("model_id"),
                    "dataset_id": split.dataset_id if split else None,
                    "scenario": req.scenario if req else None, "seed": e.config.get("seed"),
                    "split_id": e.split_id, "run_mode": e.run_mode,
                    "model_tag": improve.model_tag(base_config(e)),
                    "created_at": e.created_at.isoformat(), "runs": runs,
                    "evaluations": {k: n for k, n in counts.items() if k.startswith(e.experiment_id + "|")},
                })
            return {"schema_version": V, "experiments": items, "methods": {
                "M0": "원래 모델 (삭제 전) — 비교용", "M1": "메모리에서만 삭제",
                "M2": "남길 데이터로 재학습", "M3": "되돌린 뒤 다시 학습",
                "M4": "Unlearning 개선 방법 (웹에서 만든 M4 설정. 오프라인 공식 M4 v2 체크포인트는 불러올 수 없음)",
                "B3": "M2 를 개선한 설정으로 다시 실행한 결과 (모델 개선 화면에서 만든 것)"}}

    @ns.route("/files/<string:split_id>")
    @ns.param("split_id", "분할 ID")
    @ns.response(404, "그 ID 의 분할이 없습니다")
    class HoldoutFiles(Resource):
        @ns.doc("Holdout 입력·정답 파일 상태")
        @ns.marshal_with(files_model)
        def get(self, split_id):
            """분할의 Holdout 입력 파일(이미지 경로)과 정답 파일이 있는지, 개수와 ID 가 맞는지 (정답 값은 숨김)"""
            split = db.session.get(A.Split, split_id)
            if split is None:
                ns.abort(404, f"{split_id} 분할이 없습니다")
            rows, inputs_path = holdout_inputs(split.data_dir, split.dataset_id)
            root = A.PROJECT_ROOT / split.data_dir
            labels_path = root / "holdout" / "holdout_labels.csv"
            label_ids = None
            if labels_path.is_file():  # ID 만 비교합니다
                label_ids = {r["sample_id"] for r in A.read_csv(labels_path)
                             if r["sample_id"].startswith(f"{split.dataset_id}_")}
            return {
                "schema_version": V, "split_id": split_id, "dataset_id": split.dataset_id,
                "inputs_file": {"path": A.rel_path(inputs_path), "exists": rows is not None,
                                "rows": len(rows or []),
                                "images_present": sum((root / r["input_path"]).is_file() for r in rows or []),
                                "sha256": file_sha256(inputs_path) if rows is not None else None},
                "labels_file": {"path": A.rel_path(labels_path), "exists": label_ids is not None,
                                "rows": len(label_ids or ()),
                                "ids_match": label_ids is not None and rows is not None
                                and label_ids == {r["sample_id"] for r in rows}},
            }

    @ns.route("/finalize")
    class HoldoutFinalize(Resource):
        @ns.doc("최종 모델 확정")
        @ns.expect(fin_input, validate=True)
        @ns.marshal_with(fin_model, code=202)
        @ns.response(400, "입력이 틀렸습니다")
        @ns.response(404, "그 ID 의 실험이 없습니다")
        @ns.response(409, "실험이 아직 끝나지 않았습니다")
        def post(self):
            """고른 CNN 모델·삭제 방법을 확정한다. 최종 모델을 다시 만들고 해시를 기록하는 작업을 시작한다 (202)"""
            payload = request.get_json()
            e = finished_experiment(payload["experiment_id"])
            run = None
            if payload.get("run_id"):
                run = db.session.get(A.ExperimentRun, payload["run_id"])
                if run is None or run.experiment_id != e.experiment_id:
                    ns.abort(400, f"{payload['run_id']} 는 이 실험에서 다시 실행한 결과가 아닙니다")
                if A.job_status(run.job_id) != "succeeded":
                    ns.abort(409, "다시 실행한 결과가 아직 끝나지 않았습니다")
                hist, method, config = run.history, run.method, run.config
            else:
                hist, method, config = payload.get("history"), payload.get("method"), e.config
                if hist not in ("early", "late"):
                    ns.abort(400, "history 에 early 또는 late 를 넣어 주세요")
                if method not in METHODS:
                    ns.abort(400, "method 에 M0 / M1 / M2 / M3 / M4 중 하나를 넣어 주세요")
            if method == "M4" and not (config or {}).get("m4"):
                ns.abort(400, "이 실험에는 M4 설정(Unlearning 개선 방법)이 없습니다. Unlearning 개선 화면에서 M4 를 먼저 실행하세요")
            v = A.experiment_context_values(e)
            f = Fin(finalization_id=A.new_id("fin"), job_id=A.new_id("job"), experiment_id=e.experiment_id,
                    run_id=run.run_id if run else None, history=hist, method=method,
                    model_tag=run_tag(run, e) if run else improve.model_tag(base_config(e)), run_mode=e.run_mode)
            db.session.add(f)
            db.session.add(A.Job(job_id=f.job_id, operation="holdout_finalize", target_id=f.finalization_id))
            db.session.commit()
            A.start_job(f.job_id, finalize_work(f.finalization_id, v, e.experiment_id, f.run_id, hist, method,
                                                config))
            return fin_view(f), 202

    @ns.route("/finalizations/<string:finalization_id>")
    @ns.param("finalization_id", "확정 ID (fin_...)")
    @ns.response(404, "그 ID 의 확정 기록이 없습니다")
    class HoldoutFinalizationItem(Resource):
        @ns.doc("확정 기록 보기")
        @ns.marshal_with(fin_model)
        def get(self, finalization_id):
            """확정 기록 하나 (작업이 끝나면 info 에 해시·재현 확인·삭제 실험 결과)"""
            return fin_view(get_fin_or_abort(finalization_id, need_done=False))

    @ns.route("/predict")
    class HoldoutPredict(Resource):
        @ns.doc("정답 없이 Holdout 예측")
        @ns.expect(pred_input, validate=True)
        @ns.marshal_with(pred_model, code=201)
        @ns.response(404, "그 ID 의 확정 기록이 없습니다")
        @ns.response(409, "확정이 끝나지 않았거나 파일이 바뀌었습니다")
        def post(self):
            """확정한 모델로 Holdout 이미지만 읽어 예측하고 holdout_predictions.csv 를 저장한다 (정답 파일은 열지 않음)"""
            f = get_fin_or_abort(request.get_json()["finalization_id"])
            info = fin_info(f.finalization_id)
            check_fin_files(info)
            p, names = predict_holdout(f, info)
            return {"schema_version": V, "predictions_id": p.predictions_id, "finalization_id": f.finalization_id,
                    "path": p.path, "sha256": p.sha256, "n_samples": p.n_samples, "models": names,
                    "created_at": p.created_at}, 201

    @ns.route("/predictions/<string:predictions_id>/file")
    @ns.param("predictions_id", "예측 ID (hpred_...)")
    @ns.response(404, "그 ID 의 예측이 없습니다")
    class HoldoutPredictionFile(Resource):
        @ns.doc("holdout_predictions.csv 내려받기")
        @ns.produces(["text/csv"])
        def get(self, predictions_id):
            """저장된 Holdout 예측 파일 (sample_id, model_id, prediction_type, predicted_label, probabilities_json)"""
            p = db.session.get(Pred, predictions_id)
            if p is None:
                ns.abort(404, f"{predictions_id} 예측이 없습니다")
            body = (A.PROJECT_ROOT / p.path).read_bytes()
            return Response(body, mimetype="text/csv", headers={
                "Content-Disposition": f"attachment; filename=holdout_predictions_{predictions_id}.csv"})

    @ns.route("/evaluate")
    class HoldoutEvaluate(Resource):
        @ns.doc("정답과 대조해 최종 결과 내기")
        @ns.expect(eval_input, validate=True)
        @ns.marshal_with(eval_model, code=201)
        @ns.response(400, "예측이 이 확정 기록의 것이 아닙니다")
        @ns.response(404, "그 ID 가 없습니다")
        @ns.response(409, "파일이 바뀌었거나 ID 가 맞지 않습니다")
        def post(self):
            """예측 파일·모델 해시를 확인한 뒤 Holdout 정답을 열어 정확도·Gap 등을 계산하고 기록한다"""
            payload = request.get_json()
            f = get_fin_or_abort(payload["finalization_id"])
            p = db.session.get(Pred, payload["predictions_id"])
            if p is None:
                ns.abort(404, f"{payload['predictions_id']} 예측이 없습니다")
            if p.finalization_id != f.finalization_id:
                ns.abort(400, "이 예측은 다른 확정 기록으로 만든 것입니다")
            info = fin_info(f.finalization_id)
            check_fin_files(info)
            if file_sha256(A.PROJECT_ROOT / p.path) != p.sha256:
                ns.abort(409, "예측 파일이 저장한 뒤 바뀌었습니다")
            require_reproduction(info, ns.abort)
            proof = prediction_consistency(A.PROJECT_ROOT, p.path, p.sha256, ns.abort)
            if proof["model_state_sha256"] != info.get("model_state_sha256"):
                ns.abort(409, "예측 모델이 확정한 모델 상태와 다릅니다")
            labels, labels_sha = holdout_labels(info["data_dir"], info["dataset_id"])
            key = target_key(f.experiment_id, f.run_id, f.history, f.method)
            before = eval_count(key)
            warnings = []
            if info["run_mode"] == "mock":
                warnings.append("빠른 미리보기로 만든 실험이라 정식 최종 결과로 쓰면 안 됩니다")
            if not info["reproduction_check"]["passed"]:
                warnings.append("다시 만든 최종 모델이 저장된 실험 결과와 조금 다릅니다 (재현 확인 실패)")
            if before:
                warnings.append(f"같은 모델·방법으로 이미 {before}번 최종 평가를 했습니다. "
                                "결과를 보고 다시 고르는 데 쓰면 안 됩니다")
            result = {
                "target_key": key,
                "target": {k: info[k] for k in ("experiment_id", "run_id", "history", "method", "reference",
                                                "model_tag", "base_model_tag", "model_id", "dataset_id",
                                                "scenario", "split_id", "deletion_request_id", "run_mode")},
                "class_names": A.DATASETS[info["dataset_id"]]["class_names"],
                "holdout": score(info, p, labels),
                "experiment_row": info["experiment_row"],
                "checks": {"reproduction": info["reproduction_check"], "model_state_sha256":
                           info["model_state_sha256"], "predictions_sha256": p.sha256, "labels_sha256": labels_sha, 
                           "hashes_verified": True, "labels_opened_only_here": True,
                           "model_consistency": proof},
                "evaluation_number": before + 1,
                "warnings": warnings,
            }
            ev = Eval(evaluation_id=A.new_id("heval"), finalization_id=f.finalization_id,
                      predictions_id=p.predictions_id, result=result)
            db.session.add(ev)
            db.session.commit()
            (holdout_dir(f.finalization_id) / f"evaluation_{ev.evaluation_id}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=1))
            return {"schema_version": V, "evaluation_id": ev.evaluation_id, "finalization_id": f.finalization_id,
                    "predictions_id": p.predictions_id, "result": result, "created_at": ev.created_at}, 201

    @ns.route("/evaluations")
    class HoldoutEvaluationList(Resource):
        @ns.doc("최종 평가 기록")
        @ns.marshal_with(eval_list_model)
        def get(self):
            """지금까지 한 최종 평가 (최근 순)"""
            items = []
            for ev in Eval.query.order_by(Eval.created_at.desc()):
                r = ev.result
                fin = r["holdout"]["models"]["final"]["combined"]
                g = r["holdout"]["gap"]["combined"]
                items.append({"evaluation_id": ev.evaluation_id, "finalization_id": ev.finalization_id,
                              "created_at": ev.created_at.isoformat(), "target": r["target"],
                              "evaluation_number": r.get("evaluation_number"), "warnings": r.get("warnings"),
                              "summary": {"accuracy": fin["accuracy"], "macro_f1": fin["macro_f1"],
                                          "gap": g["final_vs_reference"], "gap_reduction": g.get("gap_reduction"),
                                          "n_samples": r["holdout"]["n_samples"]}})
            return {"schema_version": V, "items": items}

    @ns.route("/evaluations/<string:evaluation_id>")
    @ns.param("evaluation_id", "최종 평가 ID (heval_...)")
    @ns.response(404, "그 ID 의 최종 평가가 없습니다")
    class HoldoutEvaluationItem(Resource):
        @ns.doc("최종 평가 하나 보기")
        @ns.marshal_with(eval_model)
        def get(self, evaluation_id):
            """저장된 최종 평가 결과"""
            ev = db.session.get(Eval, evaluation_id)
            if ev is None:
                ns.abort(404, f"{evaluation_id} 최종 평가가 없습니다")
            return {"schema_version": V, "evaluation_id": ev.evaluation_id, "finalization_id": ev.finalization_id,
                    "predictions_id": ev.predictions_id, "result": ev.result, "created_at": ev.created_at}

    def holdout_page():
        return render_template("holdout.html")

    A.app.add_url_rule("/holdout", "holdout_page", holdout_page)
