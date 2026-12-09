"""Holdout 정답 파일 업로드·교체 API — 명세서 14장 V6 ("Holdout 입력 및 정답 관리").

app.py 의 기존 코드와 holdout_api.py 는 고치지 않고, 맨 아래에서
    import holdout_files_api
    holdout_files_api.register(sys.modules[__name__])
로 붙입니다 (holdout_api.py 와 같은 `holdout` 이름공간).

  POST /api/holdout/files/{split_id}/labels   holdout_labels.csv (sample_id,label) 올리기 / 교체
        form: file (CSV), dry_run (true 면 검사만), confirm_replace (이미 최종 평가가 있을 때 필요)
  GET  /api/holdout/files/{split_id}/labels/history   올리기·교체 기록 (정답 값은 들어 있지 않음)

검사: 열 이름 · sample_id 중복 · Holdout 입력 목록(holdout_inputs.csv)과 ID 가 정확히 같은지 · label 은 0~9 정수 · 클래스 분포.
저장: 같은 파일에 들어 있는 다른 데이터셋 행은 그대로 두고, 이 데이터셋 행만 바꿉니다.
      바꾸기 전 원래 파일은 holdout/backup/ 에 복사하고, SHA-256 과 행 수만 holdout/labels_changes.json 에 기록합니다.
정답 값은 응답·기록 어디에도 돌려주지 않습니다 (클래스별 개수만).
"""
import csv
import hashlib
import io
import json
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone

from flask_restx import Resource, fields, reqparse
from sqlalchemy import text
from werkzeug.datastructures import FileStorage

MAX_BYTES = 1_000_000
EXPECTED_ROWS = 500

_labels_lock = threading.Lock()

def _sha(data):
    return hashlib.sha256(data).hexdigest()


def register(A):
    api, db = A.api, A.db
    V = A.SCHEMA_VERSION
    ns = api.namespace("holdout", description="V6 최종 평가: 모델 확정 → 정답 없이 Holdout 예측 → 정답 대조")

    def split_or_abort(split_id):
        s = db.session.get(A.Split, split_id)
        if s is None:
            ns.abort(404, f"{split_id} 분할이 없습니다")
        return s

    def paths(split):
        root = A.PROJECT_ROOT / split.data_dir / "holdout"
        return root, root / "holdout_inputs.csv", root / "holdout_labels.csv", root / "labels_changes.json"

    def input_ids(split, inputs_path):
        if not inputs_path.is_file():
            ns.abort(409, f"Holdout 입력 파일이 없습니다: {A.rel_path(inputs_path)}")
        return {r["sample_id"] for r in A.read_csv(inputs_path) if r["sample_id"].startswith(f"{split.dataset_id}_")}

    def evaluations_using(split):
        """이 정답 파일을 쓰는(같은 data_dir·데이터셋) 분할로 한 최종 평가 개수."""
        same = {s.split_id for s in A.Split.query.filter_by(data_dir=split.data_dir, dataset_id=split.dataset_id)}
        try:
            rows = db.session.execute(text("SELECT result FROM holdout_evaluation")).all()
        except Exception:  # noqa: BLE001  (최종 평가 표가 아직 없을 수 있음)
            db.session.rollback()
            return 0
        n = 0
        for (res,) in rows:
            res = json.loads(res) if isinstance(res, str) else res
            if ((res or {}).get("target") or {}).get("split_id") in same:
                n += 1
        return n

    def parse_and_check(split, data, ids):
        """업로드한 CSV 를 검사합니다. (정답 dict, 오류 목록, 경고 목록) — 정답 값은 밖으로 내보내지 않습니다."""
        errors, warnings = [], []
        try:
            text_ = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            return None, ["UTF-8 로 저장된 CSV 파일이어야 합니다"], warnings
        reader = csv.DictReader(io.StringIO(text_))
        if reader.fieldnames is None or [h.strip() for h in reader.fieldnames] != ["sample_id", "label"]:
            return None, [f"열 이름은 sample_id,label 두 개여야 합니다 (지금: {', '.join(reader.fieldnames or []) or '없음'})"], warnings
        reader.fieldnames = [h.strip() for h in reader.fieldnames]
        labels, dup, bad_label = {}, [], []
        n_rows = 0
        for r in reader:
            n_rows += 1
            sid, lab = (r["sample_id"] or "").strip(), (r["label"] or "").strip()
            if sid in labels:
                dup.append(sid)
            try:
                v = int(lab)
                if not 0 <= v <= 9:
                    raise ValueError
                labels[sid] = v
            except ValueError:
                bad_label.append(sid)
        if dup:
            errors.append(f"sample_id 가 중복된 행이 {len(dup)}개 있습니다 (예: {dup[0]})")
        if bad_label:
            errors.append(f"label 이 0~9 정수가 아닌 행이 {len(bad_label)}개 있습니다 (예: {bad_label[0]})")
        wrong_ds = [s for s in labels if not s.startswith(f"{split.dataset_id}_")]
        if wrong_ds:
            errors.append(f"{split.dataset_id} 가 아닌 데이터셋의 sample_id 가 {len(wrong_ds)}개 있습니다 (예: {wrong_ds[0]})")
        got = set(labels) - set(wrong_ds)
        missing, extra = sorted(ids - got), sorted(got - ids)
        if missing:
            errors.append(f"Holdout 입력 이미지 중 정답이 없는 ID 가 {len(missing)}개 있습니다 (예: {missing[0]})")
        if extra:
            errors.append(f"Holdout 입력 목록에 없는 ID 가 {len(extra)}개 있습니다 (예: {extra[0]})")
        if n_rows != EXPECTED_ROWS:
            warnings.append(f"행 수가 {n_rows}개입니다 (Holdout 은 보통 {EXPECTED_ROWS}개)")
        counts = [0] * 10
        for sid, v in labels.items():
            if sid in ids:
                counts[v] += 1
        if not errors and len(set(counts)) > 1:
            warnings.append(f"클래스 분포가 고르지 않습니다 ({counts}). 의도한 것이 맞는지 확인하세요")
        return (labels if not errors else None), errors, warnings

    def read_changes(path):
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []

    parser = reqparse.RequestParser()
    parser.add_argument("file", type=FileStorage, location="files", required=True,
                        help="holdout_labels.csv 형식 (열: sample_id,label)")
    parser.add_argument("dry_run", type=str, location="form", default="false", help="true 면 검사만 하고 저장하지 않음")
    parser.add_argument("confirm_replace", type=str, location="form", default="false",
                        help="이미 최종 평가를 한 분할의 정답을 바꿀 때 true")

    result_model = api.model("HoldoutLabelsUpload", {
        "schema_version": fields.String(example=V),
        "split_id": fields.String(), "dataset_id": fields.String(),
        "ok": fields.Boolean(description="검사를 통과했는지"),
        "saved": fields.Boolean(description="파일을 실제로 바꿨는지 (dry_run 이면 false)"),
        "action": fields.String(description="검사만 / 새로 올림 / 교체"),
        "rows": fields.Integer(), "class_counts": fields.List(fields.Integer, description="클래스 0~9 별 개수"),
        "errors": fields.List(fields.String), "warnings": fields.List(fields.String),
        "evaluations_before": fields.Integer(description="이 정답 파일로 이미 한 최종 평가 횟수"),
        "sha256": fields.String(description="저장 후 holdout_labels.csv 전체의 SHA-256"),
        "previous_sha256": fields.String(), "backup": fields.String(description="바꾸기 전 파일의 백업 위치"),
    })

    @ns.route("/files/<string:split_id>/labels")
    @ns.param("split_id", "분할 ID")
    class HoldoutLabelsUpload(Resource):
        @ns.doc("Holdout 정답 파일 올리기·교체")
        @ns.expect(parser)
        @ns.marshal_with(result_model)
        @ns.response(400, "파일이 없거나 너무 큽니다")
        @ns.response(404, "그 ID 의 분할이 없습니다")
        @ns.response(409, "이미 최종 평가를 한 분할이라 확인이 필요합니다")
        @ns.response(422, "파일 검사를 통과하지 못했습니다 (errors 참고)")
        def post(self, split_id):
            """정답 CSV 를 검사(형식·ID 일치·0~9·분포)하고 저장한다. 원래 파일은 백업하고 해시만 기록한다"""
            split = split_or_abort(split_id)
            args = parser.parse_args()
            data = args["file"].read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                ns.abort(400, "파일이 너무 큽니다 (1MB 이하)")
            if not data:
                ns.abort(400, "빈 파일입니다")
            dry = str(args["dry_run"]).lower() == "true"
            confirm = str(args["confirm_replace"]).lower() == "true"
            root, inputs_path, labels_path, changes_path = paths(split)
            ids = input_ids(split, inputs_path)
            labels, errors, warnings = parse_and_check(split, data, ids)
            with _labels_lock:
                used = evaluations_using(split)
                exists_before = labels_path.is_file()
                counts = [0] * 10
                for v in (labels or {}).values():
                    counts[v] += 1
                out = {"schema_version": V, "split_id": split_id, "dataset_id": split.dataset_id,
                      "ok": not errors, "saved": False, "action": "검사만", "rows": len(labels or {}),
                      "class_counts": counts, "errors": errors, "warnings": warnings,
                       "evaluations_before": used, "sha256": None, "previous_sha256": None, "backup": None}
                if exists_before:
                    out["previous_sha256"] = _sha(labels_path.read_bytes())
                if errors:
                    if dry:
                        return out
                    ns.abort(422, "; ".join(errors))
                if exists_before and used:
                    out["warnings"].append(
                        f"이 정답 파일로 이미 {used}번 최종 평가를 했습니다. 교체하면 이전 평가 결과와 정답이 달라집니다. "
                        "이전 평가 기록은 그대로 남고 다시 계산되지 않습니다")
                if dry:
                    out["action"] = "검사만 (교체 시 위 경고 확인)" if exists_before else "검사만"
                    return out
                if exists_before and used and not confirm:
                    ns.abort(409, f"이미 최종 평가를 {used}번 한 분할입니다. 정답을 교체하려면 confirm_replace=true 가 필요합니다")

                # 다른 데이터셋의 행은 그대로 두고 이 데이터셋 행만 바꿉니다
                keep = []
                if exists_before:
                    keep = [r for r in A.read_csv(labels_path) if not r["sample_id"].startswith(f"{split.dataset_id}_")]
                rows = sorted([{"sample_id": r["sample_id"], "label": r["label"]} for r in keep] +
                              [{"sample_id": s, "label": str(v)} for s, v in labels.items()], key=lambda r: r["sample_id"])
                buf = io.StringIO()
                w = csv.DictWriter(buf, fieldnames=["sample_id", "label"], lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
                new_bytes = buf.getvalue().encode("utf-8")
                root.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
                stamp += "_" + uuid.uuid4().hex
                backup_rel = None
                if exists_before:
                    bdir = root / "backup"
                    bdir.mkdir(exist_ok=True)
                    bpath = bdir / f"holdout_labels_{stamp}.csv"
                    shutil.copy2(labels_path, bpath)
                    backup_rel = A.rel_path(bpath)
                tmp = labels_path.with_suffix(".csv.tmp")
                tmp.write_bytes(new_bytes)
                os.replace(tmp, labels_path)
                new_sha = _sha(new_bytes)
                changes = read_changes(changes_path)
                changes.append({"time": A.utc_now().isoformat(), "split_id": split_id, "dataset_id": split.dataset_id,
                                "action": "replace" if exists_before else "upload", "rows": len(labels),
                                "class_counts": counts, "previous_sha256": out["previous_sha256"], "sha256": new_sha,
                                "backup": backup_rel, "evaluations_before": used, "confirmed_replace": confirm})
                changes_tmp = changes_path.with_suffix(".json.tmp")
                changes_tmp.write_text(
                    json.dumps(changes, ensure_ascii=False, indent=1),
                    encoding="utf-8"
                )
                os.replace(changes_tmp, changes_path)
                out.update(saved=True, action="교체" if exists_before else "새로 올림", sha256=new_sha, backup=backup_rel)
                return out

    @ns.route("/files/<string:split_id>/labels/history")
    @ns.param("split_id", "분할 ID")
    class HoldoutLabelsHistory(Resource):
        @ns.doc("정답 파일 올리기·교체 기록")
        def get(self, split_id):
            """이 분할의 데이터셋 정답 파일을 올리거나 바꾼 기록 (해시·행 수·백업 위치만, 정답 값 없음)"""
            split = split_or_abort(split_id)
            _, _, _, changes_path = paths(split)
            items = [c for c in read_changes(changes_path) if c.get("dataset_id") == split.dataset_id]
            return {"schema_version": V, "split_id": split_id, "items": list(reversed(items))}
