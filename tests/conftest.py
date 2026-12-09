"""pytest 공통 설정.

실행:  python -m pytest tests -q            (저장소 최상위에서)
       python -m pytest tests -q -m "not slow"   (분할 재생성처럼 오래 걸리는 검사 제외)

웹 API 를 부르는 테스트는 실제 DB(backend/instance/pipeline_api.db)를 임시 폴더에 복사해서 씁니다.
그래서 테스트가 실제 DB·실행 중인 서버의 작업을 바꾸지 않습니다.
"""
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "data_pipeline"))

REAL_DB = ROOT / "backend" / "instance" / "pipeline_api.db"


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: 데이터 분할을 다시 만드는 등 오래 걸리는 검사")


def data_dirs():
    """분할 산출물이 있는 폴더들 (data/ 와 data/api_runs/seed*)."""
    cands = [ROOT / "data"] + sorted((ROOT / "data" / "api_runs").glob("seed*"))
    return [d for d in cands if (d / "manifests" / "split_manifest.csv").is_file()]


@pytest.fixture(scope="session")
def app_module(tmp_path_factory):
    """실제 DB 사본으로 Flask 앱을 엽니다 (DB 가 없으면 빈 DB)."""
    db = tmp_path_factory.mktemp("db") / "pipeline_api.db"
    if REAL_DB.is_file():
        shutil.copy(REAL_DB, db)
    os.environ["DATABASE_URL"] = "sqlite:///" + db.as_posix()
    import app  # noqa: E402

    return app


@pytest.fixture(scope="session")
def client(app_module):
    return app_module.app.test_client()
