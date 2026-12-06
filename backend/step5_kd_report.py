"""step5_kd.py 결과 → STEP5_04_M4_KD_비교결과.xlsx (서식과 공통 표는 step5_report.py 를 따릅니다).

  python backend/step5_kd_report.py [--history] [출력 경로]
"""
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step5_report import DS_NAME, F4, F6, HIST_NAME, I0, NAVY, P2, ROOT, S3, Sheet, avg, by_method, split_by_scenario, summary_line  # noqa: E402

RESULTS = ROOT / "artifacts" / "step5" / "kd_results.json"
DEFAULT_OUT = ROOT / "STEP5_04_M4_KD_비교결과.xlsx"
HISTORY = "--history" in sys.argv
if HISTORY:
    RESULTS = ROOT / "artifacts" / "step5" / "histkd_results.json"
    DEFAULT_OUT = ROOT / "STEP5_05_M4_이력KD_비교결과.xlsx"
MIX = "--mix" in sys.argv
if MIX:
    HISTORY = True
    RESULTS = ROOT / "artifacts" / "step5" / "mixkd_results.json"
    DEFAULT_OUT = ROOT / "STEP5_06_M4_이력KD_GA_비교결과.xlsx"
HW = "--hw" in sys.argv
if HW:
    HISTORY = True
    RESULTS = ROOT / "artifacts" / "step5" / "hwkd_results.json"
    DEFAULT_OUT = ROOT / "STEP5_07_M4_이력가중KD_비교결과.xlsx"
E2 = "--every2" in sys.argv
if E2:
    HISTORY = True
    RESULTS = ROOT / "artifacts" / "step5" / "e2kd_results.json"
    DEFAULT_OUT = ROOT / "STEP5_08_M4_이력가중KD_2스텝_비교결과.xlsx"
TIMING = ROOT / "artifacts" / "step5" / "e2_timing.json"
E34 = "--every34" in sys.argv
if E34:
    E2 = HISTORY = True
    RESULTS = ROOT / "artifacts" / "step5" / "e34kd_results.json"
    DEFAULT_OUT = ROOT / "STEP5_09_M4_이력가중KD_3_4스텝_비교결과.xlsx"
    TIMING = ROOT / "artifacts" / "step5" / "e34_timing.json"
WMODE = {"delta": "손실변화", "deltarec": "손실변화×최근성"}
KDN = "이력가중 KD 간격 적용" if E34 else "이력가중 KD 2스텝마다" if E2 else "이력가중 KD" if HW else "이력 KD+GA" if MIX else "이력 KD" if HISTORY else "KD"
TEACHER = "삭제 대상을 처음 학습하기 직전의 Checkpoint(Early는 Step 0, Late는 Step 160)" if HISTORY else "Base"
SCOPE = {"all": "전체", "first_half": "앞 절반"}


def parse_kd(name):
    """KD_{scope}_T{T}_{β} → (β, T, scope)."""
    p = name.split("_")
    return float(p[-1]), float(p[-2][1:]), "_".join(p[1:-2])


def main(out_path):
    D = json.loads(RESULTS.read_text())
    rows, chosen, ranking = D["rows"], D["chosen"], D["ranking"]
    adopted = chosen != "M4 v2"
    kd_names = list(dict.fromkeys(r["method"] for r in rows if r["kind"] == "kd"))
    abl = list(dict.fromkeys(r["method"] for r in rows if r["kind"] == "ablation"))
    ranked_kd = [r["method"] for r in ranking if r["method"].startswith("KD_")]
    featured = chosen if adopted else ranked_kd[0]
    best_gap = min(kd_names, key=lambda n: avg(by_method(rows, n), lambda r: r["cnn"]["gap"]["forget"]))
    n_kd, ga_ref = len(kd_names), D["ga_ref"]
    passed = {r["method"]: r["passed"] for r in ranking}
    gap = lambda n: avg(by_method(rows, n), lambda r: r["cnn"]["gap"]["forget"])
    acc = lambda n: avg(by_method(rows, n), lambda r: r["cnn"]["acc"]["test"])
    sec = lambda n: avg(by_method(rows, n), lambda r: r["seconds"])
    m0_gap = gap("M0")

    def label(n):
        if n.startswith("E1_"):
            return "이력가중 KD 매 스텝 β=0.3, T=4"
        if n.startswith("E2_"):
            _, t, w = n.split("_")
            return f"2스텝마다 β={w}, T={t[1:]}"
        if E2 and n.startswith("KD_"):
            _, k, t, w = n.split("_")
            tag = " (선정)" if n == chosen else (" (후보 1위, 미선정)" if n == featured and not adopted else "")
            return f"{k[1:]}스텝마다 β={w}, T={t[1:]}{tag}"
        if n.startswith("HKD_"):
            t, w = n.split("_")[1:]
            return f"이력 KD β={w}, T={t[1:]} ({'균일 가중' if HW else 'GA 없음'})"
        if n.startswith("KD_"):
            if HW:
                _, mode, a, t, w = n.split("_")
                tag = " (선정)" if n == chosen else (" (후보 1위, 미선정)" if n == featured and not adopted else "")
                return f"{WMODE[mode]} α={a[1:]}, β={w}, T={t[1:]}{tag}"
            if MIX:
                _, mode, lam, t, w = n.split("_")
                tag = " (선정)" if n == chosen else (" (후보 1위, 미선정)" if n == featured and not adopted else "")
                return f"KD β={w}, T={t[1:]} + GA λ={lam[1:]} {mode}{tag}"
            w, t, scope = parse_kd(n)
            tag = " (선정)" if n == chosen else ((" (KD 검증 1위, 미선정)") if n == featured and not adopted else "")
            return f"{KDN} β={w:g}, T={t:g}, {SCOPE[scope]}{tag}"
        return {**({} if MIX or HW or E2 else {D.get("base_kd_ref"): "Base KD β=0.03, T=1, 전체"}), ga_ref: "GA λ=0.3 (bounded, 앞 절반)", "M0": "M0 삭제 전", "M1": "M1 메모리 삭제", "M2": "M2 기본 미세조정",
                "M3": "M3 복원 후 재학습", "M4 v2": "M4 v2" if adopted else "M4 v2 (선정 유지)"}.get(n, n)

    sel = chosen if adopted else "M4 v2"
    n_pass = sum(passed[n] for n in kd_names)
    wins = lambda a, b: sum(
        1 for r in by_method(rows, a)
        if r["cnn"]["gap"]["forget"] < next(x for x in by_method(rows, b) if (x["condition"], x["history"]) ==
                                            (r["condition"], r["history"]))["cnn"]["gap"]["forget"])
    main_methods = ["M0", "M1", "M2", "M3", "M4 v1", "M4 v2", "이력 제거 60회", ga_ref, featured]
    if D.get("base_kd_ref"):
        main_methods.insert(-1, D["base_kd_ref"])
    main_methods = [n for n in main_methods if n]
    if best_gap not in main_methods:
        main_methods.append(best_gap)

    wb = Workbook()
    wb.remove(wb.active)
    SUM_HDR = ["방법", "평균 갱신", "평균 배치 처리", "Forget Gap", "M0 대비 감소", "Retain 정확도", "Test 정확도", "MIA AUC", "0.5와 거리"]
    SUM_FMT = [None, "0.0", "0.0"] + [F6] * 6

    s = Sheet(wb, "결과 요약", "STEP 5   M4 v2에 " + ("3·4스텝마다 쓰는 이력 가중 증류" if E34 else "2스텝마다 쓰는 이력 가중 증류" if E2 else "이미지별 이력 가중 증류" if HW else "학습 이력 기반 증류와 GA" if MIX else "학습 이력 기반 증류" if HISTORY else "Base 모델 증류") + "를 더한 삭제 효과", "결과 요약", [44] + [15] * 9)
    s.section(f"① 선정안은 {label(sel)}입니다. Base는 STEP4의 {D['base_model_name']} 모델입니다."
              + ("" if adopted else (f"  KD 후보 {n_kd}개는 모두 검증 정확도 기준에 미달했습니다." if not n_pass else
                                    f"  정확도 기준을 통과한 KD {n_pass}개는 검증 Gap이 M4 v2보다 컸습니다.")), 10)
    s.note("KD: 매 스텝 손실 = CE(유지 배치) + β·T²·KL(teacher 예측 ‖ 현재 예측, 삭제 대상 배치).")
    s.note(f"teacher는 {TEACHER}입니다.")
    s.r += 1
    s.section("② 삭제 전후의 CNN 성능    16조건 평균입니다. Forget Gap과 0.5와 거리는 작을수록 좋습니다.", 10)
    s.table(SUM_HDR, [[label(n)] + summary_line(by_method(rows, n), m0_gap) for n in main_methods], SUM_FMT)
    s.section(f"③ {label(featured)}와 기준의 비교    Gap 감소율이 음수이면 Gap이 커진 것입니다.", 10)
    out = []
    for n in [x for x in ["M2", "M3", "M4 v2", ga_ref, D.get("base_kd_ref")] if x] + abl:
        a, b = summary_line(by_method(rows, featured), m0_gap), summary_line(by_method(rows, n), m0_gap)
        out.append([label(n), b[2], a[2], (b[2] - a[2]) / b[2] if b[2] else None, (a[4] - b[4]) * 100,
                    (a[5] - b[5]) * 100, a[7] - b[7], a[1] - b[1]])
    s.table(["비교 기준", "기준 Gap", "KD Gap", "Gap 감소율", "Retain %p", "Test %p", "거리 차이", "추가 배치 처리"], out,
            [None, F6, F6, "0.0%", P2, P2, F6, "0.0"])
    s.note(f"M4 v2보다 Forget Gap이 작은 조건은 16개 중 {wins(featured, 'M4 v2')}개입니다.")

    s = Sheet(wb, "핵심 비교", "기존 방법과 KD 후보의 삭제 효과와 비용", "핵심 비교",
              [44, 14, 14, 14, 12, 13, 11, 11, 11, 14, 15, 11])
    hdr = ["방법", "Forget Gap", "Test 정확도", "0.5와 거리", "평균 갱신", "배치 처리", "Early 초", "Late 초", "평균 초",
           "시간 (M4 v2=1)", "Gap − M4 v2", "시드 21"]
    fmt = [None, F4, F4, F4, "0.0", "0.0", S3, S3, S3, "0.00", "+0.0000;-0.0000;0.0000", None]

    def core(text, n):
        s.groups[-1][1].append((text, n))
        rs = by_method(rows, n)
        return [text, gap(n), acc(n), avg(rs, lambda r: abs(r["cnn"]["mia_auc"] - 0.5)), avg(rs, lambda r: r["updates"]),
                avg(rs, lambda r: r["batch_passes"]),
                avg([r for r in rs if r["history"] == "early"], lambda r: r["seconds"]),
                avg([r for r in rs if r["history"] == "late"], lambda r: r["seconds"]), sec(n), sec(n) / sec("M4 v2"),
                gap(n) - gap("M4 v2"), ("통과" if passed[n] else "미달") if n.startswith("KD_") else "-"]

    s.section("① 대표 방법 비교    16조건 평균, CNN 단독입니다. Forget Gap, 0.5와 거리, 비용은 작을수록 좋습니다.", 12)
    s.table(hdr, [core(label(n), n) for n in main_methods[2:]], fmt)
    s.note("배치 처리 = 순전파·역전파한 배치 수. KD의 Base 예측 계산(순전파 10배치, 한 번)은 배치 처리에 넣지 않았고 갱신 시간에는 넣었습니다.")
    s.note(f"초는 {D['environment']['device']}에서 조건당 1회 잰 값이며 측정 편차가 있습니다. KD와 M3는 Checkpoint 보관이 필요합니다.")
    s.r += 1
    no = "②③④⑤⑥⑦⑧⑨"
    grid = D["kd_grid"]
    i = 0
    mg = D.get("mix_grid")
    if mg:
        for mode in mg["mode"]:
            for t in mg["temperature"]:
                s.section(f"{no[i]} GA 방식 {mode}, T={t:g}    같은 β에서 λ=0(GA 없음)과 비교합니다.", 12)
                out = [core("M4 v2", "M4 v2")]
                for w in mg["beta"]:
                    out.append(core(f"β={w:g}, λ=0", f"HKD_T{t:g}_{w:g}"))
                    out += [core(f"β={w:g}, λ={lam:g}", f"KD_{mode}_g{lam:g}_T{t:g}_{w:g}") for lam in mg["ga"]]
                s.table(hdr, out, fmt)
                i += 1
    hg = D.get("hw_grid")
    if hg:
        for mode in hg["mode"]:
            for t in hg["temperature"]:
                key = mode.replace("_", "")
                s.section(f"{no[i]} 가중치 {WMODE[key]}, T={t:g}    같은 β의 균일 가중(α=0)과 비교합니다.", 12)
                out = [core("M4 v2", "M4 v2")]
                for w in hg["beta"]:
                    out.append(core(f"β={w:g}, 균일(α=0)", f"HKD_T{t:g}_{w:g}"))
                    out += [core(f"β={w:g}, α={a:g}", f"KD_{key}_a{a:g}_T{t:g}_{w:g}") for a in hg["alpha"]]
                s.table(hdr, out, fmt)
                i += 1
    eg = D.get("e2_grid")
    if eg:
        for t in eg["temperature"]:
            s.section(f"{no[i]} 삭제 대상 배치를 2스텝마다, T={t:g}    매 스텝 방식, M4 v2와 비교합니다.", 12)
            s.table(hdr, [core("M4 v2", "M4 v2"), core(label(D["base_kd_ref"]), D["base_kd_ref"])]
                    + [core(f"2스텝마다 β={w:g}", f"KD_e2_T{t:g}_{w:g}") for w in eg["beta"]], fmt)
            i += 1
    kg = D.get("e34_grid")
    if kg:
        passing = {k: next((r["method"] for r in ranking if r["passed"] and r["method"].startswith(f"KD_e{k}_")), None)
                   for k in kg["every"]}
        s.section(f"{no[i]} 삭제 대상 배치 간격별 비교    같은 β=0.3, T=4입니다. 간격만 다릅니다.", 12)
        s.table(hdr, [core("M4 v2", "M4 v2"), core("매 스텝", D["base_kd_ref"]), core("2스텝마다", "E2_T4_0.3")]
                + [core(f"{k}스텝마다", f"KD_e{k}_T4_0.3") for k in kg["every"]], fmt)
        i += 1
        for k in kg["every"]:
            for t in kg["temperature"]:
                s.section(f"{no[i]} 삭제 대상 배치를 {k}스텝마다, T={t:g}", 12)
                s.table(hdr, [core("M4 v2", "M4 v2")]
                        + [core(f"{k}스텝마다 β={w:g}", f"KD_e{k}_T{t:g}_{w:g}") for w in kg["beta"]], fmt)
                i += 1
        for k, n in passing.items():
            s.note(f"{k}스텝: 시드 21 정확도 기준을 통과한 후보 중 검증 Gap 1위는 " + (label(n) if n else "없음"))
    for scope in ([] if mg or hg or eg or kg else grid["scope"]):
        for t in grid["temperature"]:
            s.section(f"{no[i]} β별 결과: T={t:g}, {SCOPE[scope]} 스텝에 KD    첫 행은 KD 없음(β=0)입니다.", 12)
            s.table(hdr, [core("M4 v2 (β=0)", "M4 v2")]
                    + [core(f"β={w:g}", f"KD_{scope}_T{t:g}_{w:g}") for w in grid["weight"]], fmt)
            i += 1
    s.section("정리", 12)
    n_better = sum(gap(n) < gap("M4 v2") for n in kd_names)
    s.note(f"KD 후보 {n_kd}개 중 {n_better}개가 16조건 평균 Forget Gap이 M4 v2보다 작고, 시드 21 검증 기준 통과는 "
           f"{sum(passed[n] for n in kd_names)}개입니다.")
    s.note(f"평균 Forget Gap이 가장 작은 후보는 {label(best_gap)}: {gap(best_gap):.4f} (M4 v2 {gap('M4 v2'):.4f}, M3 {gap('M3'):.4f}). "
           "이 값은 평가 결과를 보고 고른 것이어서 선정안이 아닙니다.")

    if adopted:
        s.note(f"선정 KD의 Forget Gap 감소는 M4 v2 대비 {(gap('M4 v2') - gap(chosen)) / gap('M4 v2'):.1%}로 작고, "
               f"갱신 시간은 {sec(chosen) / sec('M4 v2'):.2f}배입니다. M3(평균 {sec('M3'):.3f}초, Gap {gap('M3'):.4f})보다 "
               f"{'느리고' if sec(chosen) > sec('M3') else '빠르지만'} Gap은 큽니다.")

    s.r += 1
    s.section("이력별 결과    Early와 Late 각각 8조건 평균입니다. M3는 Late에서 Step 160부터 40스텝만 다시 학습합니다.", 12)
    for h in ("early", "late"):
        s.table([f"{HIST_NAME[h]} 방법", "Forget Gap", "Test 정확도", "0.5와 거리", "평균 갱신", "배치 처리", "평균 초"],
                [[label(n)] + [avg([r for r in by_method(rows, n) if r["history"] == h], f) for f in (
                    lambda r: r["cnn"]["gap"]["forget"], lambda r: r["cnn"]["acc"]["test"],
                    lambda r: abs(r["cnn"]["mia_auc"] - 0.5), lambda r: r["updates"], lambda r: r["batch_passes"],
                    lambda r: r["seconds"])] for n in main_methods[2:]], [None, F4, F4, F4, "0.0", "0.0", S3])

    split_by_scenario(s, rows)

    s = Sheet(wb, "KD 선정", "M4 v2 + KD 수치 선정 과정", "KD 선정", [30, 9, 9, 9, 11, 13, 13, 13, 13, 13, 13, 12])
    s.section("선정 규칙    결과를 보기 전에 정했고 GA 선정과 같은 방식입니다.", 12)
    first = (f"후보: λ {list(mg['ga'])} × GA 방식 {list(mg['mode'])} × β {list(mg['beta'])} × T {list(mg['temperature'])}, 전체 스텝 = {n_kd}개."
             if mg else f"후보: β {', '.join(f'{w:g}' for w in grid['weight'])} × T {', '.join(f'{t:g}' for t in grid['temperature'])}"
             f" × 범위 전체, 앞 절반 = {n_kd}개. M4 v2(β=0)를 함께 둡니다.")
    if D.get("e34_grid"):
        kg = D["e34_grid"]
        first = f"후보: 이력 가중(delta_rec, α 0.5) × 간격 {list(kg['every'])}스텝 × β {list(kg['beta'])} × T {list(kg['temperature'])} = {n_kd}개. M4 v2를 함께 둡니다."
    if D.get("e2_grid"):
        eg = D["e2_grid"]
        first = f"후보: 이력 가중(delta_rec, α 0.5), 삭제 대상 배치 2스텝마다 × β {list(eg['beta'])} × T {list(eg['temperature'])} = {n_kd}개. M4 v2를 함께 둡니다."
    hg = D.get("hw_grid")
    if hg:
        first = f"후보: 가중치 {list(hg['mode'])} × α {list(hg['alpha'])} × β {list(hg['beta'])} × T {list(hg['temperature'])}, 전체 스텝 = {n_kd}개. M4 v2를 함께 둡니다."
    for text in [first,
                 "자료: 시드 21의 8조건, Validation 채점용 1,000장. 두 데이터셋 모두 평균 검증 정확도가 M4 v2 이상이어야 통과합니다.",
                 "통과 후보 중 평균 검증 Gap이 가장 작은 것을 고릅니다. 동점: 검증 정확도 → 검증 손실 → β. 시드 42는 확인만 합니다."]:
        s.note(text)
    s.r += 1
    s.table(["후보", "순위", "판정", "β", "검증 Gap", "검증 정확도", "검증 손실", "CIFAR 차이 %p", "SVHN 차이 %p",
             "42 검증 Gap", "42 검증 정확도", "42 Gap 순위"],
            [[label(r["method"]), r["rank"], "통과" if r["passed"] else "미달", r["beta"], r["val_gap"], r["val_acc"],
              r["val_loss"], r["acc_diff_pp"]["cifar10"], r["acc_diff_pp"]["svhn"], r["seed42"]["val_gap"],
              r["seed42"]["val_acc"], r["rank42_by_gap"]] for r in ranking],
            [None, I0, None, "0.00", F6, F6, F6, P2, P2, F6, F6, I0])

    s = Sheet(wb, "조건별 차이", "삭제 요청과 학습 시점에 따른 차이", "조건별 차이", [20] + [18] * 12)
    comp = list(dict.fromkeys(["M2", "M4 v2", featured, best_gap]))
    s.section("CNN의 Forget Gap    작을수록 Ref와 예측이 가깝습니다.", 8)
    for group, keyf, keys in [("요청과 이력", lambda r: (r["scenario"], r["history"]),
                               [(a, h) for a in ("S1", "S2") for h in ("early", "late")]),
                              ("데이터셋과 이력", lambda r: (r["dataset_id"], r["history"]),
                               [(d, h) for d in ("cifar10", "svhn") for h in ("early", "late")])]:
        s.table([group] + [label(n) for n in comp],
                [[f"{DS_NAME.get(k[0], k[0])} {HIST_NAME[k[1]]}"]
                 + [avg([r for r in by_method(rows, n) if keyf(r) == k], lambda r: r["cnn"]["gap"]["forget"]) for n in comp]
                 for k in keys], [None] + [F6] * len(comp))
    for c in range(3, 6):
        s.ws.column_dimensions[get_column_letter(c)].width = 34

    s = Sheet(wb, "예측과 비용", "메모리 삭제의 효과와 방법별 학습 비용", "예측과 비용", [44] + [14] * 8)
    s.section("삭제 방식별 Forget Gap과 Test 정확도", 9)
    s.table(["방법", "CNN Gap", "메모리 Gap", "결합 Gap", "CNN Test", "메모리 Test", "결합 Test", "Early CNN Gap", "Late CNN Gap"],
            [[label(n), gap(n), avg(by_method(rows, n), lambda r: r["memory"]["gap_forget"]),
              avg(by_method(rows, n), lambda r: r["combined"]["gap"]["forget"]), acc(n),
              avg(by_method(rows, n), lambda r: r["memory"]["acc_test"]),
              avg(by_method(rows, n), lambda r: r["combined"]["acc"]["test"])]
             + [avg([r for r in by_method(rows, n) if r["history"] == h], lambda r: r["cnn"]["gap"]["forget"])
                for h in ("early", "late")] for n in main_methods + abl], [None] + [F6] * 8)

    s = Sheet(wb, "실험 기준", "이번 실험에서 정한 값", "실험 기준", [22, 110])
    s.section("방법과 실험 조건", 2)
    for a, b in [("16조건", "데이터셋 2개(CIFAR-10, SVHN) × 시드 2개(21, 42) × 삭제 요청 2개(S1, S2) × 노출 이력 2개(Early, Late). GA 실험과 같은 분할·Base·Checkpoint."),
                 ("M4 v2", "Early lr 2.5e-5 / 20회 / 10회마다 점검, 최저 손실 가중치. Late lr 3e-4 / 100회."),
                 ("증류(KD)", f"teacher = {TEACHER} (평가 모드). 삭제 대상 배치 50장은 GA와 같은 순서. KL은 배치 평균에 T²를 곱합니다."),
                 *([("GA 결합", "loss에 −λ·CE(삭제 대상 배치)를 더합니다. 같은 배치의 순전파 한 번으로 GA와 KD를 계산합니다.")] if MIX else []),
                 ("Ref", "삭제 대상 대신 B_fill을 넣은 R_early / R_late (Step 200). Base와는 다른 모델입니다."),
                 ("해석 범위", "평가 표본을 여러 조건에서 공유하고 수치는 단순 평균입니다. 유의성이나 완전한 삭제를 뜻하지 않습니다."),
                 ("환경", f"{D['environment']['device']}, torch {D['environment']['torch']}, Python {D['environment']['python']}. 전체 {D['total_seconds']}초.")]:
        s.cell(s.r, 2, a, bold=True, color=NAVY)
        s.cell(s.r, 3, b)
        s.r += 1

    if HW:
        s = Sheet(wb, "손실 식", "최종 손실 계산 식과 이미지별 이력 값", "손실 식", [30, 100])
        s.section("손실 식    매 스텝: 유지 배치 50장 + 삭제 대상 배치 50장", 2)
        for a, b in [("전체 손실", "L = (1/|R|) Σ_{r∈R} CE(f(x_r), y_r)  +  β · T² · (1/|F|) Σ_{i∈F} w_i · KL(q_i^T ‖ p_i^T)"),
                     ("p_i^T / q_i^T", "현재 모델 / teacher의 softmax(logit / T). KL(q‖p) = Σ_c q_c (log q_c − log p_c)"),
                     ("teacher", "삭제 대상을 처음 학습하기 직전 Checkpoint (Early Step 0, Late Step 160)"),
                     ("가중치 w_i", "w_i = (1 − α) + α · s_i / mean_j(s_j)   (삭제 대상 500장 평균 1)"),
                     ("s_i (손실변화)", "s_i = (c_i / c_max) · Δ_i"),
                     ("s_i (손실변화×최근성)", "s_i = (c_i / c_max) · Δ_i · (t_last_i / 200)"),
                     ("Δ_i", "max(0, CE_pre(x_i) − CE_post(x_i)). pre/post = 노출 구간 직전/직후 Checkpoint (Early 0→40, Late 160→200)"),
                     ("c_i", "학습 횟수. 이 실험에서는 모든 이미지가 4회라 c_i / c_max = 1 (효과 없음)"),
                     ("최종(규칙상 선정)", label(sel) + ("" if adopted else " — 증류 항 없음: L = (1/|R|) Σ CE"))]:
            s.cell(s.r, 2, a, bold=True, color=NAVY)
            s.cell(s.r, 3, b)
            s.r += 1
        s.r += 1
        s.section("이미지별 이력 값의 분포    조건 16개 (delta, α=1)", 2)
        ref_name = next(n for n in kd_names if n.startswith("KD_delta_a1_"))
        st = [(r, r["kd"]["weight_stats"]) for r in by_method(rows, ref_name)]
        s.table(["조건 / 이력", "노출 전 평균 손실", "노출 후 평균 손실", "평균 Δ", "Δ=0 비율", "w 최소", "w 최대"],
                [[f"{r['condition']} {HIST_NAME[r['history']]}", w["loss_pre"], w["loss_post"], w["delta_mean"],
                  w["delta_zero_share"], w["w_min"], w["w_max"]] for r, w in st], [None, F4, F4, F4, F4, F4, F4])
        for c in "DEFGH":
            s.ws.column_dimensions[c].width = 18

    if E2 and TIMING.is_file():
        T = json.loads(TIMING.read_text())
        s = Sheet(wb, "시간 측정", "갱신 시간 반복 측정", "시간 측정", [44] + [14] * 6)
        s.section(f"16조건 × 이력별 {T['repeats']}회 반복의 중앙값을 평균했습니다.", 6)
        s.table(["방법", "Early 초", "Late 초", "평균 초", "M4 v2=1"],
                [[m["name"], m["early"], m["late"], m["mean"], m["mean"] / T["methods"][1]["mean"]] for m in T["methods"]],
                [None, S3, S3, S3, "0.00"])
        if T.get("total"):
            s.note(f"중복 제거 전후의 매 스텝 방식은 가중치가 {T['identical']}/{T['total']}개 실행에서 비트 단위로 같았습니다.")
        s.note("다른 시트의 초는 조건당 1회 측정값입니다. 비용 비교는 이 시트를 쓰세요.")

    s = Sheet(wb, "삭제 지표", "조건별 CNN 지표", "삭제 지표", [10, 8, 8, 8, 30] + [13] * 11)
    s.table(["데이터셋", "시드", "요청", "이력", "방법", "갱신 수", "배치 처리", "갱신 초", "Forget Gap", "F 정확도", "R 정확도",
             "T 정확도", "MIA AUC", "V Gap", "V 정확도", "V 손실"],
            [[DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]], label(r["method"]), r["updates"],
              r["batch_passes"], r["seconds"], r["cnn"]["gap"]["forget"], r["cnn"]["acc"]["forget"],
              r["cnn"]["acc"]["retain"], r["cnn"]["acc"]["test"], r["cnn"]["mia_auc"], r["cnn"]["val_gap"],
              r["cnn"]["val_acc"], r["cnn"]["val_loss"]] for r in rows],
            [None, I0, None, None, None, I0, I0, S3] + [F6] * 8)
    s.ws.freeze_panes = "G7"
    wb.save(out_path)
    print(f"저장: {out_path}")


if __name__ == "__main__":
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(Path(paths[0]) if paths else DEFAULT_OUT)
