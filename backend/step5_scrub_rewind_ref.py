"""Step 5 실험: SCRUB+Rewind 의 오라클 버전. 되돌릴 목표 = Ref 모델의 삭제 대상 정확도 (= 1 − 오류율).

  python backend/step5_scrub_rewind_ref.py      → artifacts/step5/scrub_rewind_ref_results.json
  python backend/step5_scrub_table.py --rewind  → STEP5_23 지표표 (이 결과가 있으면 함께 넣음)

Ref (R_early / R_late Step 200) 는 삭제 대상을 빼고 다시 학습한 모델이라 실제 운영에서는 알 수 없습니다.
그래서 Rewind 가 목표를 정확히 알 때 얼마까지 좋아질 수 있는지 보는 상한선이며, 선정 후보에 넣지 않습니다.
후보: step5_scrub_rewind.py 와 같은 격자 (A 24개 + B 6개) 에 rewind = ref. 결과를 보기 전에 정했습니다.
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_ga as G  # noqa: E402
import step5_scrub_rewind as W  # noqa: E402
import step5_setup  # noqa: E402

RESULTS = G.OUT / "scrub_rewind_ref_results.json"
W.REWINDS = ("ref",)
W.RW_NAME["ref"] = "ref"


def candidates():
    return [c for c in W.candidates() if c[1] in ("base", "rewind")]


def main():
    started = time.perf_counter()
    with A.app.app_context():
        client = A.app.test_client()
        setup = step5_setup.prepare(client)
        G.ensure_experiments(client, setup)
        rows = []
        for key, c in setup["conditions"].items():
            rows += G.run_condition(key, c, candidates())
        env = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "torch": torch.__version__, "python": sys.version.split()[0]}
        RESULTS.write_text(json.dumps({
            "grid_a": W.GRID_A, "grid_b": W.GRID_B, "rows": rows, "environment": env,
            "total_seconds": round(time.perf_counter() - started, 1),
        }, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"저장: {A.rel_path(RESULTS)}  ({time.perf_counter() - started:.0f}s)")


if __name__ == "__main__":
    main()
