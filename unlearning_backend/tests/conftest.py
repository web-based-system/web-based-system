import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app  # noqa: E402


@pytest.fixture(scope="session")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("srv")
    return create_app({"DATABASE": str(tmp / "t.db"), "DATA_DIR": str(tmp / "data"), "RUNS_DIR": str(tmp / "runs"),
                       "DATASET_SOURCE": "synthetic", "MOCK_STEP_DELAY": 0, "TESTING": True})


@pytest.fixture(scope="session")
def client(app):
    return app.test_client()


def wait_job(client, job_id, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}").get_json()
        if j["status"] in ("succeeded", "failed"):
            return j
        time.sleep(0.1)
    raise TimeoutError(job_id)
