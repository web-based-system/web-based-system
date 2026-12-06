"""2스텝 증류 실험의 갱신 시간 반복 측정 → artifacts/step5/e2_timing.json

M3, M4 v2, 매 스텝 이력가중 KD(중복 제거 전 코드 / 후 코드), 2스텝마다 이력가중 KD 를 같은 조건에서 번갈아 실행합니다.
중복 제거 전 코드는 artifacts/step5/backup_before_every2/unlearn_m4.py 를 불러옵니다.

  python backend/step5_timing.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_ga as G  # noqa: E402
import step5_setup  # noqa: E402
import unlearn_m4  # noqa: E402

REPEATS = 5
E34 = "--every34" in sys.argv  # M3, M4 v2, 증류 1·2·3·4 Step 마다 (모두 β 0.3, T 4) → e34_timing.json
spec = importlib.util.spec_from_file_location("unlearn_m4_old", G.OUT / "backup_before_every2" / "unlearn_m4.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

KD = {"weight": 0.3, "temperature": 4.0, "scope": "all", "teacher": "pre_exposure", "weighting": "delta_rec",
      "alpha": 0.5}


def main():
    res = json.loads((G.OUT / ("e34kd_results.json" if E34 else "e2kd_results.json")).read_text())
    if E34:
        names = ["M3", "M4 v2", "매 스텝 KD", "2스텝마다 KD", "3스텝마다 KD", "4스텝마다 KD"]
    else:
        ranked = next(r["method"] for r in res["ranking"] if r["method"].startswith("KD_"))
        _, _, t, w = ranked.split("_")
        e2 = {**KD, "temperature": float(t[1:]), "weight": float(w), "every": 2}
        names = ["M3", "M4 v2", "매 스텝 KD (중복 제거 전)", "매 스텝 KD (중복 제거 후)", f"2스텝마다 KD β={w}, T={t[1:]}"]
    times = {n: {"early": [], "late": []} for n in names}
    identical = total = 0
    with A.app.app_context():
        for key, c in step5_setup.load_setup()["conditions"].items():
            e = A.db.session.get(A.Experiment, c["experiment_id"])
            v = A.experiment_context_values(e)
            config, out = v["config"], A.experiment_dir(e.experiment_id)
            ckpt = out / "checkpoints"
            ctx = A.build_context(v)
            batches = dict(np.load(out / "batches.npz"))
            for h in ("early", "late"):
                def m4(mod, m4cfg):
                    return mod.run(ckpt / f"{h}_step{G.FINAL:03d}.pt", h, batches, ctx["store"], ctx["episode_ids"],
                                   ctx["validation"], {**config, "m4": m4cfg}, config["seed"],
                                   teacher_path=ctx["base_path"])
                runs = [lambda: A.history.rollback_replay(h, ckpt, ctx["base_path"], batches, ctx["store"], config,
                                                          config["seed"]),
                        lambda: m4(unlearn_m4, {})]
                if E34:
                    runs += [lambda k=k: m4(unlearn_m4, {"kd": {**KD, "every": k}}) for k in (1, 2, 3, 4)]
                else:
                    runs += [lambda: m4(old, {"kd": KD}), lambda: m4(unlearn_m4, {"kd": KD}),
                             lambda: m4(unlearn_m4, {"kd": e2})]
                got = {n: [] for n in names}
                hashes = {}
                for rep in range(REPEATS + 1):  # 첫 회는 예열
                    order = list(range(len(runs)))
                    np.random.default_rng(rep).shuffle(order)
                    for k in order:
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        model, cost = runs[k]()
                        if rep:
                            got[names[k]].append(cost["seconds"])
                        if k in (2, 3) and not E34:
                            hashes[k] = A.history.state_hash(model)
                for n in names:
                    times[n][h].append(float(np.median(got[n])))
                if not E34:
                    total += 1
                    identical += hashes[2] == hashes[3]
            print(key, "완료", flush=True)
    methods = []
    for n in names:
        early, late = float(np.mean(times[n]["early"])), float(np.mean(times[n]["late"]))
        methods.append({"name": n, "early": early, "late": late, "mean": (early + late) / 2})
    (G.OUT / ("e34_timing.json" if E34 else "e2_timing.json")).write_text(json.dumps(
        {"repeats": REPEATS, "methods": methods, "identical": identical, "total": total}, ensure_ascii=False, indent=2))
    for m in methods:
        print(m)
    print("identical", identical, total)


if __name__ == "__main__":
    main()
