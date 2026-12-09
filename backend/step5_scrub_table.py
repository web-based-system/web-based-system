"""step5_scrub.py 결과 → STEP5_21_SCRUB_지표표.xlsx

데이터셋 · 삭제 요청 · 이력(Early/Late)별로 방법마다 한 행, 지표를 열로 둔 표입니다.

  python backend/step5_scrub_table.py [출력 경로]
  python backend/step5_scrub_table.py --swap [출력 경로]   # step5_scrub_swap.py 결과 → STEP5_22 지표표

Checkpoint 용량 = 그 방법이 삭제 처리를 하려면 보관해야 하는 Checkpoint 파일 크기 (실제 파일 크기, MB = 10^6 B)
  M0          : 0 (삭제 처리 없음)
  M2, M4 v2   : 현재 모델(그 이력의 Step 200) 파일 1개
  SCRUB       : 현재 모델(Step 200) 파일 1개 = 선생님이자 학생의 시작점 (실행 중 선생님 복사본을 메모리에 둠)
  M3          : 그 이력의 Step 0·40·100·160·200 전부 (되돌릴 지점을 요청 전에는 알 수 없음)
  SWAP (--swap): Step 200 + 가까워지기 선생님 late_step160 / 선생님 그대로: late_step160
"""
import json
import sys
from pathlib import Path

from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step5_report import DS_NAME, F4, HIST_NAME, I0, ROOT, S3, Sheet, avg, by_method  # noqa: E402
from step5_scrub_report import label  # noqa: E402

RESULTS = ROOT / "artifacts" / "step5" / "scrub_results.json"
DEFAULT_OUT = ROOT / "STEP5_21_SCRUB_지표표.xlsx"
REWIND = "--rewind" in sys.argv
if REWIND:
    sys.argv.remove("--rewind")
    RESULTS = ROOT / "artifacts" / "step5" / "scrub_rewind_results.json"
    DEFAULT_OUT = ROOT / "STEP5_23_SCRUB_Rewind_지표표.xlsx"
SWAP = "--swap" in sys.argv
if SWAP:
    sys.argv.remove("--swap")
    RESULTS = ROOT / "artifacts" / "step5" / "scrub_swap_results.json"
    DEFAULT_OUT = ROOT / "STEP5_22_SCRUB_Late160교사_지표표.xlsx"
EXP = ROOT / "artifacts" / "experiments"
STEPS = (0, 40, 100, 160, 200)
MB = 1e6

HDR = ["Forget Acc", "Retain Acc", "Validation Acc", "Public Test Acc", "Forget Gap", "Retain Gap", "Validation Gap",
       "Public Test Gap", "Forget Gap Reduction", "MIA AUC", "Gradient Update 수", "삭제 처리 시간 (초)",
       "Checkpoint 용량 (MB)"]
FMT = [F4] * 10 + ["0.0", S3, "0.0"]


def ckpt_dir(experiment_id):
    return next(EXP.glob(f"{experiment_id}*")) / "checkpoints"


def ckpt_mb(row):
    m = row["method"]
    if m in ("M0", "M1"):
        return 0.0
    d, h = ckpt_dir(row["experiment_id"]), row["history"]
    if m.startswith("선생님"):
        return (d / "late_step160.pt").stat().st_size / MB
    files = [d / f"{h}_step{s:03d}.pt" for s in (STEPS if m == "M3" else (200,))]
    if m.startswith("SWAP_") or m.startswith("RW_L160"):
        files.append(d / "late_step160.pt")
    return sum(f.stat().st_size for f in files) / MB


def parse_swap(name):
    p = name.split("_")
    return {"lr": float(p[1][2:]), "epochs": int(p[2][1:]), "max_epochs": int(p[3][1:]), "alpha": float(p[4][1:])}


def swap_name(lr, ep, mx, a):
    return f"SWAP_lr{lr:g}_E{ep}_M{mx}_a{a:g}"


def swap_label(n):
    if n.startswith("SWAP_"):
        c = parse_swap(n)
        far = f"멀어지기 {c['max_epochs']}에폭(선생님 Step 200)" if c["max_epochs"] else "멀어지기 없음"
        return f"Late 160 선생님: lr {c['lr']:g}, {c['epochs']}에폭, {far}, α {c['alpha']:g}"
    if n.startswith("SCRUB_"):
        return "기존 SCRUB(선생님 Step 200): " + label(n).replace("SCRUB ", "")
    return label(n)


RW_DESC = {"none": "Rewind 없음", "self": "Rewind self", "orig": "Rewind orig", "ref": "Rewind Ref(오라클)"}
RW_KINDS = ("none", "self", "orig", "ref")


def parse_rw(n):
    p = n.split("_")
    return {"teacher": p[1], "rewind": p[2], "lr": float(p[3][2:]), "epochs": int(p[4][1:]),
            "max_epochs": int(p[5][1:]), "alpha": float(p[6][1:])}


def rw_label(n):
    if not n.startswith("RW_"):
        return label(n)
    c = parse_rw(n)
    t = "선생님 Step 200" if c["teacher"] == "S200" else "가까워지기 선생님 Late 160"
    return (f"{RW_DESC[c['rewind']]} · {t}: lr {c['lr']:g}, {c['epochs']}에폭, 멀어지기 {c['max_epochs']}에폭, "
            f"α {c['alpha']:g}")


def rw_family(n, rw):
    p = n.split("_")
    p[2] = rw
    return "_".join(p)


def values(rs, m0_gap):
    g = lambda f: avg(rs, f)  # noqa: E731
    fg = g(lambda r: r["cnn"]["gap"]["forget"])
    return [g(lambda r: r["cnn"]["acc"]["forget"]), g(lambda r: r["cnn"]["acc"]["retain"]),
            g(lambda r: r["cnn"]["val_acc"]), g(lambda r: r["cnn"]["acc"]["test"]), fg,
            g(lambda r: r["cnn"]["gap"]["retain"]), g(lambda r: r["cnn"]["val_gap"]),
            g(lambda r: r["cnn"]["gap"]["test"]), m0_gap - fg, g(lambda r: r["cnn"]["mia_auc"]),
            g(lambda r: r["updates"]), g(lambda r: r["seconds"]), g(ckpt_mb)]


def main(out_path):
    D = json.loads(RESULTS.read_text())
    rows = D["rows"]
    if REWIND:
        ref_file = RESULTS.parent / "scrub_rewind_ref_results.json"
        if ref_file.exists():  # 오라클 Ref 목표 결과 (선정에는 넣지 않음)
            rows = rows + [r for r in json.loads(ref_file.read_text())["rows"] if r["method"].startswith("RW_")]
        top = D["top"]
        names = [n for n in dict.fromkeys(r["method"] for r in rows) if n.startswith("RW_")]

        def fg(n):
            return avg(by_method(rows, n), lambda r: r["cnn"]["gap"]["forget"])
        rk = {r["method"]: r for r in D["ranking"]}
        best = {t: min((n for n in names if f"_{t}_" in n and "_none_" not in n and n in rk), key=lambda n: rk[n]["val_gap"])
                for t in ("S200", "L160")}  # 시드 21 검증 Gap 1위 Rewind (선생님별)
        methods = ["M0", "M2", "M3", "M4 v2"] + D["refs"]
        for n in [best["S200"], best["L160"], top, D["chosen_relax"], D["chosen"]]:
            if n.startswith("RW_"):
                methods += [m for m in (rw_family(n, x) for x in RW_KINDS)
                            if m not in methods and by_method(rows, m)]
        name = {n: rw_label(n) + ("  (검증 Gap 1위)" if n == top else "") for n in methods}
    elif SWAP:
        top = D["top"]
        swaps = [n for n in dict.fromkeys(r["method"] for r in rows) if n.startswith("SWAP_")]
        tm = parse_swap(top)
        pair = swap_name(tm["lr"], tm["epochs"], 0 if tm["max_epochs"] else 1, tm["alpha"])  # 멀어지기만 다른 짝
        methods = ["M0", "M2", "M3", "M4 v2"] + D["refs"] + [top] + ([pair] if pair in swaps else [])
        if D["chosen"] not in methods:
            methods.append(D["chosen"])
        name = {n: swap_label(n) + ("  (검증 Gap 1위)" if n == top else "") for n in methods}
    else:
        top, abl = D["top_scrub"], D["ablations"]
        methods = ["M0", "M2", "M3", "M4 v2", top] + abl
        if D["chosen"] not in methods:
            methods.insert(5, D["chosen"])
        name = {n: label(n) + ("  (검증 Gap 1위)" if n == top else "") for n in methods}
    m0 = {(r["condition"], r["history"]): r["cnn"]["gap"]["forget"] for r in by_method(rows, "M0")}

    def m0_gap(rs):
        return avg(rs, lambda r: m0[(r["condition"], r["history"])])

    wb = Workbook()
    wb.remove(wb.active)
    notes = [
        "Acc·Gap은 CNN 단독 예측입니다. Gap = 표본별 0.5 × Σ|P_model − P_ref| 의 평균, Ref = R_early / R_late (삭제 대상을 빼고 학습한 모델).",
        "Validation = 채점용 1,000장, Public Test = 공개 Test. Forget Gap Reduction = M0(삭제 전) Forget Gap − 그 방법의 Forget Gap.",
        "MIA AUC = 손실 기반 ROC-AUC, 0.5에 가까울수록 삭제 대상과 처음 보는 이미지를 구분하기 어렵다는 뜻입니다.",
        "삭제 처리 시간 = 갱신에 걸린 시간(초). M4 v2의 Validation 손실 검사 시간, SCRUB의 선생님 순전파 시간을 포함합니다.",
        "Checkpoint 용량 = 삭제 처리에 보관해야 하는 Checkpoint 파일 크기(MB). M2·M4 v2·SCRUB은 Step 200 파일 1개, "
        "M3은 Step 0·40·100·160·200 전부, M0은 0입니다.",
    ]
    if REWIND:
        notes += [
            "Rewind: 멀어지기 Step마다 저장하고, 그 에폭 멀어지기가 끝나면 삭제 대상 정확도가 목표에 가장 가까운 Step(0 포함)으로 되돌림.",
            "  self = 그 시점 학생의 같은 분포 검증 정확도, orig = 원래 모델(Step 200)의 같은 분포 검증 정확도.",
            "  같은 분포 검증 = Validation 점검용 1,000장 중 삭제 대상 클래스(S1 전체, S2 클래스 3). 선정용 채점 1,000장과 겹치지 않음.",
            "표의 방법: 선생님별 시드 21 검증 Gap 1위 Rewind와 같은 설정의 Rewind 없음/self/orig 3종을 나란히 둠. 전체 90개는 '후보 전체' 시트.",
            "  Ref(오라클) = Ref 모델(R_early/R_late)의 삭제 대상 정확도. 실제로는 알 수 없어 상한선 비교용이며 선정 후보가 아님.",
            "Gradient Update 수에는 되돌리며 버린 Step도 넣었습니다. 처리 시간에는 Rewind 정확도 측정 시간이 들어 있습니다.",
        ]
    if SWAP:
        notes += [
            "Late 160 선생님 = 같은 데이터셋·시드·요청 실험의 late_step160.pt (Late 이력이 삭제 대상을 처음 학습하기 직전, 새로 학습하지 않음).",
            "Late 160 선생님 방식: 멀어지기는 원래 SCRUB처럼 Step 200 선생님, 가까워지기만 Late 160 선생님. Checkpoint는 Step 200 + Late 160.",
            "선생님 Late 160 그대로 = 그 Checkpoint를 아무 처리 없이 평가한 값 (만드는 비용 160 Step은 넣지 않음).",
        ]

    # ---------------------------------------------------------------- 8조건 (시드 평균)
    s = Sheet(wb, "조건별 지표", "데이터셋 · 삭제 요청 · 이력별 지표" + (" (가까워지기 선생님 Late 160)" if SWAP else " (SCRUB+Rewind)" if REWIND else ""), "시드 21, 42 평균입니다.", [10, 8, 8, 64] + [13] * 13)
    for t in notes:
        s.note(t)
    s.r += 1
    for ds in ("cifar10", "svhn"):
        for sc in ("S1", "S2"):
            s.section(f"{DS_NAME[ds]}   {sc}", 17)
            out = []
            for h in ("early", "late"):
                for n in methods:
                    rs = [r for r in by_method(rows, n) if (r["dataset_id"], r["scenario"], r["history"]) == (ds, sc, h)]
                    out.append([DS_NAME[ds], sc, HIST_NAME[h], name[n]] + values(rs, m0_gap(rs)))
            s.table(["데이터셋", "요청", "이력", "방법"] + HDR, out, [None] * 4 + FMT)
            s.r += 1

    # ---------------------------------------------------------------- 한 표로 (필터용)
    s = Sheet(wb, "전체 표", "조건별 지표 (한 표)", "시드 21, 42 평균입니다. 필터로 골라 볼 수 있습니다.", [10, 8, 8, 64] + [13] * 13)
    out = []
    for ds in ("cifar10", "svhn"):
        for sc in ("S1", "S2"):
            for h in ("early", "late"):
                for n in methods:
                    rs = [r for r in by_method(rows, n) if (r["dataset_id"], r["scenario"], r["history"]) == (ds, sc, h)]
                    out.append([DS_NAME[ds], sc, HIST_NAME[h], name[n]] + values(rs, m0_gap(rs)))
    start = s.r
    s.table(["데이터셋", "요청", "이력", "방법"] + HDR, out, [None] * 4 + FMT)
    s.ws.freeze_panes = s.ws.cell(start + 1, 6)
    s.ws.auto_filter.ref = f"B{start}:R{start + len(out)}"

    # ---------------------------------------------------------------- 16조건 평균 · 이력별 평균
    s = Sheet(wb, "평균", "전체 평균과 이력별 평균", "16조건 평균, 이력별 8조건 평균입니다.", [14, 64] + [13] * 13)
    for title, keep in (("16조건 평균", lambda r: True), ("Early 8조건 평균", lambda r: r["history"] == "early"),
                        ("Late 8조건 평균", lambda r: r["history"] == "late"), ("S1 8조건 평균", lambda r: r["scenario"] == "S1"),
                        ("S2 8조건 평균", lambda r: r["scenario"] == "S2")):
        s.section(title, 15)
        out = []
        for n in methods:
            rs = [r for r in by_method(rows, n) if keep(r)]
            out.append([title.split()[0], name[n]] + values(rs, m0_gap(rs)))
        s.table(["범위", "방법"] + HDR, out, [None, None] + FMT)
        s.r += 1

    # ---------------------------------------------------------------- 시드별 원자료
    s = Sheet(wb, "시드별", "16조건 × 방법 원자료", "평균하지 않은 값입니다.", [10, 7, 8, 8, 64] + [13] * 13)
    out = []
    for r in sorted((r for r in rows if r["method"] in methods),
                    key=lambda r: (r["dataset_id"], r["scenario"], r["history"], r["seed"], methods.index(r["method"]))):
        out.append([DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]], name[r["method"]]] +
                   values([r], m0[(r["condition"], r["history"])]))
    start = s.r
    s.table(["데이터셋", "시드", "요청", "이력", "방법"] + HDR, out, [None, I0, None, None, None] + FMT)
    s.ws.freeze_panes = s.ws.cell(start + 1, 7)
    s.ws.auto_filter.ref = f"B{start}:S{start + len(out)}"

    if REWIND:
        s = Sheet(wb, "후보 전체", "Rewind 후보 90개 + 오라클 30개", "16조건 평균 + 시드 21 검증. 판정(주) = 두 데이터셋 정확도 ≥ M4 v2, "
                  "판정(−2%p) = M4 v2 − 2%p 이상.", [64, 10, 10, 11, 11, 11, 11] + [13] * 13)
        rk, rk2 = {r["method"]: r for r in D["ranking"]}, {r["method"]: r for r in D["ranking_relax"]}
        out = []
        names_all = [n for n in dict.fromkeys(r["method"] for r in rows) if n.startswith("RW_")]
        for n in ["M4 v2"] + names_all:
            rs = by_method(rows, n)
            if n not in rk:  # 오라클: 선정 대상 아님
                out.append([rw_label(n), "-", "-", None, None, None,
                            avg([w for r in rs for w in (r.get("rewinds") or [])], lambda w: w["step"])] +
                           values(rs, avg(rs, lambda r: m0[(r["condition"], r["history"])])))
                continue
            steps = [w["step"] for r in rs for w in (r.get("rewinds") or [])]
            out.append([rw_label(n), rk[n]["passed"], rk2[n]["passed"], rk[n]["val_gap"], rk[n]["acc_diff_pp"]["cifar10"],
                        rk[n]["acc_diff_pp"]["svhn"], (sum(steps) / len(steps)) if steps else None] +
                       values(rs, avg(rs, lambda r: m0[(r["condition"], r["history"])])))
        start = s.r
        s.table(["방법", "통과(주)", "통과(−2%p)", "21 검증 Gap", "CIFAR %p", "SVHN %p", "평균 되돌린 Step"] + HDR, out,
                [None, None, None, F4, "+0.00;-0.00;0.00", "+0.00;-0.00;0.00", "0.0"] + FMT)
        s.ws.freeze_panes = s.ws.cell(start + 1, 3)
        s.ws.auto_filter.ref = f"B{start}:U{start + len(out)}"
    wb.save(out_path)
    print(f"저장: {out_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
