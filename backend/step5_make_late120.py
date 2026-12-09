"""Late 이력의 Step 120 Checkpoint 를 만듭니다 (원 실험은 0/40/100/160/200 만 저장).

  python backend/step5_make_late120.py   → 각 실험의 checkpoints/late_step120.pt

late_step100.pt (모델 + Adam + 난수 상태) 에서 Late 학습 일정의 Step 101~120 을 그대로 재생합니다.
확인: 같은 방법으로 Step 160 까지 재생한 가중치가 저장된 late_step160.pt 와 같아야 합니다.
Late 의 Step 1~160 은 B_core(유지 데이터)뿐이라 Step 120 은 삭제 대상을 학습하지 않았습니다.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_setup  # noqa: E402

history = A.history


def max_diff(a, b):
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


def main():
    with A.app.app_context():
        setup = step5_setup.load_setup()
        for key, c in setup["conditions"].items():
            e = A.db.session.get(A.Experiment, c["experiment_id"])
            v = A.experiment_context_values(e)
            cfg, out = v["config"], A.experiment_dir(e.experiment_id)
            ck = out / "checkpoints"
            ctx = A.build_context(v)
            batches = dict(np.load(out / "batches.npz"))
            steps = history.plan("late", batches)
            assert all(name == "B_core" for name, _ in steps[:160])
            # 확인: 100 → 160 재생 == 저장된 160
            model, opt, s0 = history.load_checkpoint(ck / "late_step100.pt", cfg["lr"])
            assert s0 == 100
            history.train_steps(model, opt, steps[100:160], ctx["store"])
            d160 = max_diff(model.state_dict(), history.load_model(ck / "late_step160.pt").state_dict())
            assert d160 == 0.0, f"{key}: 재생한 Step 160 이 저장본과 다름 ({d160})"
            # Step 120 만들기
            model, opt, _ = history.load_checkpoint(ck / "late_step100.pt", cfg["lr"])
            history.train_steps(model, opt, steps[100:120], ctx["store"])
            size = history.save_checkpoint(ck / "late_step120.pt", model, opt, "late", 120, steps[:120])
            print(f"{key}: 160 재생 차이 {d160}, late_step120.pt {size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
