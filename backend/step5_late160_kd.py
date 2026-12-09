"""Step 5 비교: M0, M4 v2, Late 160 체크포인트 그대로, 2스텝 가중 증류(교사 Late 160) 의 성능.

  python backend/step5_late160_kd.py   → artifacts/step5/late160_kd_results.json, STEP5_24_Late160교사_가중증류_비교.xlsx

방법 (모두 같은 8조건 × Early/Late = 16조건, 같은 Checkpoint·지표)
  M0                          : 삭제 처리 없는 원래 모델 (Step 200)
  M4 v2                       : 기존 선정안
  Late 160 체크포인트 그대로  : late_step160.pt 를 처리 없이 평가 (이 실험 구조에서는 R_late Step 160 과 같은 가중치)
  5번 2스텝 가중 증류         : M4 v2 + 이력 가중 KD (STEP5_08 후보 1위: β 0.6, T 1, delta_rec α 0.5, 2스텝마다),
                                교사 = 노출 직전 Checkpoint (Early Step 0, Late Step 160)  ← 비교용 원래 버전
  5번, 교사 Late 160          : 위와 같고 교사만 Early·Late 모두 late_step160.pt (Late 는 원래 버전과 같아야 함)
  5번, 교사 Late 120          : 교사 late_step120.pt (step5_make_late120.py 로 만듦, 삭제 대상 학습 전)
"""
import json
import sys
import time
from pathlib import Path

import torch
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as A  # noqa: E402
import step5_ga as G  # noqa: E402
import step5_setup  # noqa: E402
from step5_report import DS_NAME, F4, HIST_NAME, ROOT, Sheet, avg, by_method  # noqa: E402
from step5_scrub_table import FMT, HDR, MB, ckpt_dir, values  # noqa: E402

RESULTS = G.OUT / "late160_kd_results.json"
OUT = ROOT / "STEP5_24_Late160교사_가중증류_비교.xlsx"
KD5 = {"weight": 0.6, "temperature": 1.0, "scope": "all", "weighting": "delta_rec", "alpha": 0.5, "every": 2}
METHODS = [
    ("M0", "base", {}),
    ("M4 v2", "base", {}),
    ("Late 160 체크포인트 그대로 (학습 없음)", "ref", {"eval_ckpt": "late_step160.pt"}),
    ("5번 2스텝 가중 증류 (교사 노출 직전)", "kd", {"kd": {**KD5, "teacher": "pre_exposure"}}),
    ("5번 2스텝 가중 증류 (교사 Late 160)", "kd", {"kd": {**KD5, "teacher": "late160"}}),
    ("5번 2스텝 가중 증류 (교사 Late 120)", "kd", {"kd": {**KD5, "teacher": "late120"}}),
]
DESC = {
    "M0": "삭제 처리 없는 원래 모델",
    "M4 v2": "기존 선정안",
    "Late 160 체크포인트 그대로 (학습 없음)": "late_step160.pt를 아무 학습 없이 결과 모델로 평가 (선생님으로 쓰는 것이 아님)",
    "5번 2스텝 가중 증류 (교사 노출 직전)": "M4 v2 + 이력 가중 KD, 교사 Early Step 0 / Late Step 160 (기존 5번)",
    "5번 2스텝 가중 증류 (교사 Late 160)": "M4 v2 + 이력 가중 KD, 교사 Early·Late 모두 Late Step 160",
    "5번 2스텝 가중 증류 (교사 Late 120)": "M4 v2 + 이력 가중 KD, 교사 Early·Late 모두 Late Step 120 (Step 100에서 재생해 만듦)",
}


def ckpt_mb(r):
    """삭제 처리에 보관해야 하는 Checkpoint 파일 (실제 크기)."""
    m, d, h = r["method"], ckpt_dir(r["experiment_id"]), r["history"]
    if m == "M0":
        return 0.0
    if m.startswith("Late 160 체크포인트"):
        files = {d / "late_step160.pt"}
    else:
        files = {d / f"{h}_step200.pt"}
        kd = r.get("kd") or {}
        if kd.get("weight"):
            ws = kd["weight_stats"]
            files |= {d / f"{h}_step{ws['pre_step']:03d}.pt", d / f"{h}_step{ws['post_step']:03d}.pt"}
            files.add(d / f"late_step{kd['teacher_step']:03d}.pt" if kd["teacher"].startswith("late")
                      else d / f"{h}_step{kd['teacher_step']:03d}.pt")
    return sum(f.stat().st_size for f in files) / MB


def main():
    started = time.perf_counter()
    with A.app.app_context():
        client = A.app.test_client()
        setup = step5_setup.prepare(client)
        G.ensure_experiments(client, setup)
        rows = []
        for key, c in setup["conditions"].items():
            rows += G.run_condition(key, c, METHODS)
    for r in rows:
        r["ckpt_mb"] = ckpt_mb(r)
    RESULTS.write_text(json.dumps({"methods": METHODS, "rows": rows,
                                   "total_seconds": round(time.perf_counter() - started, 1)},
                                  ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    report(rows)
    print(f"저장: {A.rel_path(RESULTS)}  ({time.perf_counter() - started:.0f}s)")


def report(rows):
    names = [m[0] for m in METHODS]
    m0 = {(r["condition"], r["history"]): r["cnn"]["gap"]["forget"] for r in by_method(rows, "M0")}

    def vals(rs):
        v = values(rs, avg(rs, lambda r: m0[(r["condition"], r["history"])]))
        v[-1] = avg(rs, lambda r: r["ckpt_mb"])
        return v

    wb = Workbook()
    wb.remove(wb.active)
    s = Sheet(wb, "평균", "M0 · M4 v2 · Late 160 체크포인트 그대로 · 2스텝 가중 증류 비교", "같은 실행에서 잰 CNN 단독 지표",
              [16, 46] + [13] * 13)
    for n in names:
        s.note(f"{n}: {DESC[n]}")
    s.note("주의: late_step160.pt 는 이 실험 구조에서 Ref(R_late)의 Step 160과 가중치가 같습니다. 그래서 '그대로'와 "
           "이 Checkpoint를 교사로 쓰는 방법은 Ref에 구조적으로 가깝습니다.")
    s.note("Checkpoint 용량 = 삭제 처리에 보관해야 하는 파일 크기(MB). 가중 증류는 Step 200 + 교사 + 이력 가중치용 노출 전후 Checkpoint.")
    s.r += 1
    for title, keep in (("16조건", lambda r: True), ("Early", lambda r: r["history"] == "early"),
                        ("Late", lambda r: r["history"] == "late"), ("S1", lambda r: r["scenario"] == "S1"),
                        ("S2", lambda r: r["scenario"] == "S2")):
        s.section(f"{title} 평균", 15)
        s.table(["범위", "방법"] + HDR, [[title, n] + vals([r for r in by_method(rows, n) if keep(r)]) for n in names],
                [None, None] + FMT)
        s.r += 1
    s = Sheet(wb, "조건별 지표", "데이터셋 · 요청 · 이력별 지표", "시드 21, 42 평균", [10, 8, 8, 46] + [13] * 13)
    for ds in ("cifar10", "svhn"):
        for sc in ("S1", "S2"):
            s.section(f"{DS_NAME[ds]}   {sc}", 17)
            out = []
            for h in ("early", "late"):
                for n in names:
                    rs = [r for r in by_method(rows, n) if (r["dataset_id"], r["scenario"], r["history"]) == (ds, sc, h)]
                    out.append([DS_NAME[ds], sc, HIST_NAME[h], n] + vals(rs))
            s.table(["데이터셋", "요청", "이력", "방법"] + HDR, out, [None] * 4 + FMT)
            s.r += 1
    s = Sheet(wb, "시드별", "16조건 × 방법 원자료", "평균하지 않은 값", [10, 7, 8, 8, 46] + [13] * 13)
    out = [[DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]], r["method"]] + vals([r])
           for r in sorted(rows, key=lambda r: (r["dataset_id"], r["scenario"], r["history"], r["seed"], names.index(r["method"])))]
    s.table(["데이터셋", "시드", "요청", "이력", "방법"] + HDR, out, [None, "0", None, None, None] + FMT)
    wb.save(OUT)
    print(f"저장: {OUT}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report(json.loads(RESULTS.read_text())["rows"])
    else:
        main()
