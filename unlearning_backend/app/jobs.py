"""비동기 작업 관리 (명세서 13장: 학습·Unlearning은 Flask 요청과 분리된 작업으로 실행).

- 요청이 오면 jobs 테이블에 작업을 만들고 작업 ID를 즉시 돌려줍니다.
- 실제 계산은 백그라운드 스레드 풀에서 실행되며 진행률/결과/오류를 DB에 기록합니다.
- 나중에 Celery/RQ나 별도 프로세스로 바꾸려면 submit()만 교체하면 됩니다.
"""
import traceback
from concurrent.futures import ThreadPoolExecutor

from . import db

_executor = None
_app = None


def init_app(app):
    global _executor, _app
    _app = app
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=app.config["JOB_WORKERS"], thread_name_prefix="job")
    # 서버가 재시작되면 실행 중이던 작업은 이어갈 수 없으므로 실패로 표시
    with app.app_context():
        for j in db.query("SELECT id FROM jobs WHERE status IN ('queued','running')"):
            db.update("jobs", j["id"], {"status": "failed", "error": "서버 재시작으로 중단됨", "finished_at": db.now()})


class JobContext:
    """작업 함수에 전달되는 객체. report()로 진행 상황을 기록합니다."""

    def __init__(self, job_id, config):
        self.job_id = job_id
        self.config = config

    def report(self, progress, message=None):
        db.update("jobs", self.job_id, {"progress": round(float(progress), 4), "message": message})


def submit(job_type, target_id, fn, *, on_success=None, on_failure=None, **kwargs):
    """fn(ctx, **kwargs) -> dict 를 백그라운드로 실행하고 job 레코드를 돌려줍니다.

    on_success(result) / on_failure(error_message): 대상 테이블(models, experiments 등) 상태 갱신용 콜백
    """
    job_id = db.new_id("job")
    db.insert("jobs", {"id": job_id, "type": job_type, "target_id": target_id, "status": "queued",
                       "progress": 0, "message": "대기 중", "created_at": db.now()})
    app = _app

    def runner():
        with app.app_context():
            ctx = JobContext(job_id, app.config)
            db.update("jobs", job_id, {"status": "running", "started_at": db.now(), "message": "실행 중"})
            try:
                result = fn(ctx, **kwargs) or {}
                if on_success:
                    on_success(result)
                db.update("jobs", job_id, {"status": "succeeded", "progress": 1.0, "message": "완료",
                                           "result": result, "finished_at": db.now()})
            except Exception as e:  # noqa: BLE001 - 모든 오류를 작업 상태에 기록
                err = f"{type(e).__name__}: {e}"
                app.logger.error("job %s failed\n%s", job_id, traceback.format_exc())
                if on_failure:
                    try:
                        on_failure(err)
                    except Exception:  # noqa: BLE001
                        pass
                db.update("jobs", job_id, {"status": "failed", "message": "오류", "error": err,
                                           "finished_at": db.now()})

    _executor.submit(runner)
    return db.get("jobs", job_id)


def public(job):
    """API 응답용 작업 표현."""
    if job is None:
        return None
    return {k: job[k] for k in ("id", "type", "target_id", "status", "progress", "message", "result",
                                 "error", "created_at", "started_at", "finished_at")}
