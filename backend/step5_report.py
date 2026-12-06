"""step5_ga.py 결과(artifacts/step5/ga_results.json) → STEP5_01_M4_비교결과.xlsx 와 같은 구성의 엑셀.

  python backend/step5_report.py [출력 경로]

기본 출력: 프로젝트 루트/STEP5_03_M4_GA_비교결과.xlsx
"""
import json
import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "artifacts" / "step5" / "ga_results.json"
DEFAULT_OUT = ROOT / "STEP5_03_M4_GA_비교결과.xlsx"

FONT = "Malgun Gothic"
NAVY, SUB, BODY, ZEBRA, HEAD = "FF233B50", "FF475F6C", "FF21364A", "FFEFF5F8", "FFF2F2F2"
DS_NAME = {"cifar10": "CIFAR-10", "svhn": "SVHN"}
HIST_NAME = {"early": "Early", "late": "Late"}
BASE_METHODS = ["M0", "M1", "M2", "M3", "M4 v1", "M4 v2", "이력 제거 60회"]
DESC = {"M0": "삭제 전", "M1": "메모리 삭제", "M2": "기본 미세조정", "M3": "복원 후 재학습",
        "M4 v1": "최초", "M4 v2": "후속 (GA 없음)", "이력 제거 60회": "이력 정보 없음"}


# ----------------------------------------------------------------- 서식 도우미
class Sheet:
    def __init__(self, wb, title, heading, subtitle, widths):
        self.ws = wb.create_sheet(title)
        self.ws.sheet_view.showGridLines = False
        self.ws.column_dimensions["A"].width = 2.625
        for i, w in enumerate(widths):
            self.ws.column_dimensions[get_column_letter(i + 2)].width = w
        self.cell(2, 2, heading, size=14, bold=True, color=NAVY)
        self.cell(3, 2, subtitle, color=SUB)
        self.r = 5
        self.groups = []  # [(구역 제목, [(표시 이름, method)])] — S1/S2 분리 표에 다시 씁니다

    def cell(self, r, c, v, size=10, bold=False, color=BODY, fill=None, fmt=None, align=None):
        x = self.ws.cell(r, c, v)
        x.font = Font(name=FONT, size=size, bold=bold, color=color)
        if fill:
            x.fill = PatternFill("solid", fgColor=fill)
        if fmt:
            x.number_format = fmt
        if align:
            x.alignment = Alignment(horizontal=align, vertical="center", wrap_text=False)
        return x

    def section(self, text, ncol):
        self.groups.append((text, []))
        self.cell(self.r, 1, "x", color="FFBDCDD7")
        for c in range(2, 2 + ncol):
            self.cell(self.r, c, text if c == 2 else None, bold=True, color="FFFFFFFF", fill=NAVY)
        self.r += 2

    def note(self, text):
        self.cell(self.r, 2, text, color=SUB)
        self.r += 1

    def table(self, header, rows, fmts=None):
        for j, h in enumerate(header):
            self.cell(self.r, 2 + j, h, bold=True, color=NAVY, fill=HEAD, align="center")
        self.r += 1
        for i, row in enumerate(rows):
            fill = ZEBRA if i % 2 else None
            for j, v in enumerate(row):
                if isinstance(v, (np.floating, np.integer)):
                    v = v.item()
                fmt = (fmts[j] if fmts and j < len(fmts) else None) if isinstance(v, (int, float)) else None
                if isinstance(v, bool):
                    v, fmt = ("예" if v else "아니요"), None
                self.cell(self.r, 2 + j, v, fill=fill, fmt=fmt,
                          align="right" if isinstance(v, (int, float)) else None)
            self.r += 1
        self.r += 1


F6, F4, P2, I0, S3 = "0.000000", "0.0000", "0.00", "#,##0", "0.000"


SCENARIO_NAME = {"S1": "클래스마다 50장씩 500장 삭제", "S2": "클래스 3에서만 500장 삭제"}


def split_by_scenario(s, rows):
    """핵심 비교의 표들을 S1 / S2 로 나눠 아래에 다시 만듭니다 (같은 방법·순서, 시나리오별 8조건 평균)."""
    groups = [(title, list(items)) for title, items in s.groups if items]
    header = ["방법", "Forget Gap", "Test 정확도", "0.5와 거리", "평균 갱신", "배치 처리", "Early Gap", "Late Gap",
              "Early 초", "Late 초", "평균 초", "Gap − M4 v2"]
    fmts = [None, F4, F4, F4, "0.0", "0.0", F4, F4, S3, S3, S3, "+0.0000;-0.0000;0.0000"]
    for sc, desc in SCENARIO_NAME.items():
        sub = [r for r in rows if r["scenario"] == sc]

        def line(label, name):
            rs = by_method(sub, name)
            hist = {h: [r for r in rs if r["history"] == h] for h in ("early", "late")}
            gap = lambda x: avg(x, lambda r: r["cnn"]["gap"]["forget"])
            return [label, gap(rs), avg(rs, lambda r: r["cnn"]["acc"]["test"]),
                    avg(rs, lambda r: abs(r["cnn"]["mia_auc"] - 0.5)), avg(rs, lambda r: r["updates"]),
                    avg(rs, lambda r: r["batch_passes"]), gap(hist["early"]), gap(hist["late"]),
                    avg(hist["early"], lambda r: r["seconds"]), avg(hist["late"], lambda r: r["seconds"]),
                    avg(rs, lambda r: r["seconds"]), gap(rs) - gap(by_method(sub, "M4 v2"))]

        s.r += 1
        s.section(f"■ {sc}만: {desc}    데이터셋 2개 × 시드 2개 × 이력 2개 = 8조건 평균입니다.", 12)
        s.note("Early Gap, Late Gap은 각 4조건 평균입니다. 선정은 S1·S2를 합친 검증 자료로 했으며 시나리오별로 다시 고르지 않았습니다.")
        s.r += 1
        for title, items in groups:
            s.section(f"{sc}   {title.split('    ')[0]}", 12)
            s.table(header, [line(label, name) for label, name in items], fmts)


def parse_ga(name):
    """GA_{mode}_{scope}_{λ} → (λ, mode, scope). scope 에 밑줄(first_half)이 있을 수 있습니다."""
    parts = name.split("_")
    return float(parts[-1]), parts[1], "_".join(parts[2:-1])


def avg(rows, f):
    xs = [f(r) for r in rows]
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def by_method(rows, name):
    return [r for r in rows if r["method"] == name]


def summary_line(rows, m0_gap):
    """CNN 단독 16조건 평균: 갱신, 배치 처리, Forget Gap, 감소, Retain, Test, MIA, 거리."""
    g = avg(rows, lambda r: r["cnn"]["gap"]["forget"])
    return [avg(rows, lambda r: r["updates"]), avg(rows, lambda r: r["batch_passes"]), g, m0_gap - g,
            avg(rows, lambda r: r["cnn"]["acc"]["retain"]), avg(rows, lambda r: r["cnn"]["acc"]["test"]),
            avg(rows, lambda r: r["cnn"]["mia_auc"]), avg(rows, lambda r: abs(r["cnn"]["mia_auc"] - 0.5))]


def main(out_path):
    D = json.loads(RESULTS.read_text())
    rows, chosen, ranking = D["rows"], D["chosen"], D["ranking"]
    ga_rows = [r for r in rows if r["kind"] == "ga"]
    abl_names = list(dict.fromkeys(r["method"] for r in rows if r["kind"] == "ablation"))
    adopted = chosen != "M4 v2"
    n_ga = len({r["method"] for r in ga_rows})
    # GA 를 채택하지 못했으면 검증 순위가 가장 높은 GA 후보를 참고로 함께 보여 줍니다 (선정안은 아님).
    featured = chosen if adopted else next(r["method"] for r in ranking if r["method"].startswith("GA_"))
    feat_name = "M4 v2 + GA (선정)" if adopted else "GA 검증 최상위 (기준 미달)"
    sel_name = feat_name if adopted else "M4 v2"
    m0_gap = avg(by_method(rows, "M0"), lambda r: r["cnn"]["gap"]["forget"])
    fw, fm, fs = parse_ga(featured)
    gac = {"weight": fw, "mode": fm, "scope": fs}
    v2 = D["m4_default"]

    def disp(name):
        return f"{feat_name} {name}" if name == featured and not adopted else (feat_name if name == featured else name)

    main_methods = BASE_METHODS + [featured]
    wb = Workbook()
    wb.remove(wb.active)

    # ============================================================ 결과 요약
    s = Sheet(wb, "결과 요약", "STEP 5   M4 v2에 Gradient Ascent를 더한 삭제 효과",
              "결과 요약", [24, 16, 16, 16, 16, 16, 17, 17, 18, 18])
    s.section(f"① 선정안은 {sel_name}입니다. Base는 STEP4의 {D['base_model_name']} 모델입니다."
              + ("" if adopted else f"  GA 후보 {n_ga}개는 모두 검증 정확도 기준에 미달했습니다."), 10)
    s.table(["노출 이력", "마지막 노출", "학습률", "스텝 한도", "손실 검사", "가중치 선택",
             "GA λ" + ("" if adopted else " (참고)"), "GA 방식", "GA 범위"],
            [[HIST_NAME[h], 40 if h == "early" else 200, v2[h]["lr"], v2[h]["max_steps"],
              "10회마다" if v2[h]["loss_check"] else "없음",
              "손실 최저 시점" if v2[h]["select"] == "min_loss" else "마지막 시점",
              gac["weight"], gac["mode"], gac["scope"]] for h in ("early", "late")],
            [None, I0, F6, I0, None, None, "0.000", None, None])
    s.note("GA는 매 스텝 손실을 CE(유지 배치) − λ·CE(삭제 대상 배치)로 계산합니다. bounded는 손실이 ln10 미만인 삭제 대상만 키웁니다.")
    s.note("first_half는 앞 절반 스텝에만 GA를 적용하고 뒤 절반은 유지 데이터로만 학습합니다. 후보별 선정 근거는 GA 선정 시트에 있습니다.")
    s.r += 1
    s.section("② 삭제 전후의 CNN 성능    CIFAR-10과 SVHN의 16조건 평균입니다. Forget Gap과 0.5와 거리는 작을수록 좋습니다.", 10)
    s.table(["방법", "평균 갱신", "평균 배치 처리", "Forget Gap", "M0 대비 감소", "Retain 정확도", "Test 정확도",
             "MIA AUC", "0.5와 거리"],
            [[f"{disp(n)}  {DESC.get(n, '')}".strip()] + summary_line(by_method(rows, n), m0_gap)
             for n in main_methods], [None, "0.0", "0.0", F6, F6, F6, F6, F6, F6])
    s.note("Forget Gap은 삭제 대상에서, 그 대상을 한 번도 학습하지 않은 Ref 모델과 예측 확률이 얼마나 다른지 나타냅니다.")
    s.note("배치 처리는 순전파·역전파한 배치 수입니다. GA를 쓰면 한 스텝에서 유지 배치와 삭제 대상 배치를 함께 처리합니다.")
    s.r += 1
    if True:
        s.section(("③ 선정안이" if adopted else f"③ 참고: {feat_name} {featured}이(가)")
                  + " 기준보다 얼마나 달라졌나    Gap 감소율은 각 기준의 평균 Gap으로 나눴습니다. 음수는 Gap이 커졌다는 뜻입니다.", 10)
        sel = summary_line(by_method(rows, featured), m0_gap)
        out = []
        for n in ["M2", "M4 v1", "M4 v2"] + abl_names:
            b = summary_line(by_method(rows, n), m0_gap)
            out.append([n, b[2], sel[2], (b[2] - sel[2]) / b[2] if b[2] else None, (sel[4] - b[4]) * 100,
                        (sel[5] - b[5]) * 100, sel[7] - b[7], sel[1] - b[1]])
        s.table(["비교 기준", "기준 Gap", "GA Gap", "Gap 감소율", "Retain %p", "Test %p", "거리 차이", "추가 배치 처리"],
                out, [None, F6, F6, "0.0%", P2, P2, F6, "0.0"])
        better = sum(1 for key in {(r["condition"], r["history"]) for r in rows}
                     if next(r for r in rows if r["method"] == featured and (r["condition"], r["history"]) == key)
                     ["cnn"]["gap"]["forget"] <
                     next(r for r in rows if r["method"] == "M4 v2" and (r["condition"], r["history"]) == key)
                     ["cnn"]["gap"]["forget"])
        s.note(f"M4 v2와 비교하면 16조건 중 {better}개에서 Forget Gap이 줄고 {16 - better}개에서 같거나 커졌습니다.")
        if not adopted:
            s.note("시드 21 검증 기준(데이터셋별 정확도 ≥ M4 v2)을 통과한 GA 후보가 없어 GA를 채택하지 않았습니다. "
                   f"λ별 전체 결과는 핵심 비교, 요소별 비교와 후보 {n_ga}개 시트에 있습니다.")

    # ============================================================ 핵심 비교
    s = Sheet(wb, "핵심 비교", "기존 방법과 GA 후보의 삭제 효과와 비용", "핵심 비교",
              [44, 14, 14, 14, 12, 13, 11, 11, 11, 14, 15, 11])
    ga_names = [r["method"] for r in ranking if r["method"].startswith("GA_")]
    passed = {r["method"]: r["passed"] for r in ranking}

    def ga_label(name, extra=""):
        w, mode, scope = parse_ga(name)
        return f"GA λ={w:g} ({mode}, {'앞 절반' if scope == 'first_half' else '전체'}){extra}"

    v2_rows = by_method(rows, "M4 v2")
    v2_gap = avg(v2_rows, lambda r: r["cnn"]["gap"]["forget"])
    v2_sec = avg(v2_rows, lambda r: r["seconds"])
    core_header = ["방법", "Forget Gap", "Test 정확도", "0.5와 거리", "평균 갱신", "배치 처리", "Early 초", "Late 초",
                   "평균 초", "시간 (M4 v2=1)", "Gap − M4 v2", "시드 21"]
    core_fmts = [None, F4, F4, F4, "0.0", "0.0", S3, S3, S3, "0.00", "+0.0000;-0.0000;0.0000", None]

    def core_row(label, name):
        s.groups[-1][1].append((label, name))
        rs = by_method(rows, name)
        gap = avg(rs, lambda r: r["cnn"]["gap"]["forget"])
        sec = avg(rs, lambda r: r["seconds"])
        return [label, gap, avg(rs, lambda r: r["cnn"]["acc"]["test"]),
                avg(rs, lambda r: abs(r["cnn"]["mia_auc"] - 0.5)), avg(rs, lambda r: r["updates"]),
                avg(rs, lambda r: r["batch_passes"]),
                avg([r for r in rs if r["history"] == "early"], lambda r: r["seconds"]),
                avg([r for r in rs if r["history"] == "late"], lambda r: r["seconds"]),
                sec, sec / v2_sec, gap - v2_gap,
                ("통과" if passed[name] else "미달") if name.startswith("GA_") else "-"]

    lambdas = sorted({parse_ga(n)[0] for n in ga_names})
    smallest = f"GA_bounded_first_half_{lambdas[0]:g}"
    top_ga = ga_names[0]
    worst = f"GA_plain_all_{lambdas[-1]:g}"
    picks = [("M2 기본 미세조정", "M2"), ("M3 복원 후 재학습", "M3"),
             ("M4 v2 (선정 유지)" if not adopted else "M4 v2", "M4 v2")]
    if adopted:
        picks.append((ga_label(chosen, " (선정)"), chosen))
    for label, name in [(ga_label(smallest, ", 가장 약함"), smallest),
                        (ga_label(top_ga, ", GA 검증 1위"), top_ga), (ga_label(worst, ", 가장 강함"), worst)]:
        if name not in [p[1] for p in picks]:
            picks.append((label, name))
    s.section("① 대표 방법 비교    CIFAR-10과 SVHN의 16조건 평균, CNN 단독입니다. Forget Gap, 0.5와 거리, 비용은 작을수록 좋습니다.", 12)
    s.table(core_header, [core_row(label, n) for label, n in picks], core_fmts)
    s.note("평균 갱신 = 실제 실행한 gradient update 수. 배치 처리 = 순전파·역전파한 배치 수 (GA 스텝은 유지 + 삭제 대상 2배치).")
    s.note(f"초는 {D['environment']['device']}에서 조건당 1회 잰 갱신 시간(손실 점검·가중치 복원 포함)이며 측정 편차가 있습니다. "
           "Base·Ref 학습과 평가 시간은 뺐습니다.")
    s.r += 1
    no = "②③④⑤"
    for i, (mode, scope) in enumerate([("bounded", "first_half"), ("bounded", "all"),
                                       ("plain", "first_half"), ("plain", "all")]):
        s.section(f"{no[i]} λ별 결과: {mode}, {'앞 절반 스텝에만 GA' if scope == 'first_half' else '전체 스텝에 GA'}"
                  "    첫 행은 GA 없음(λ=0)입니다.", 12)
        s.table(core_header, [core_row("M4 v2 (λ=0)", "M4 v2")]
                + [core_row(f"λ={w:g}", f"GA_{mode}_{scope}_{w:g}") for w in lambdas], core_fmts)
    s.note("시드 21 통과 = 두 데이터셋 모두 평균 검증 정확도가 M4 v2 이상. 선정 규칙은 GA 선정 시트에 있습니다.")
    s.r += 1
    s.section("⑥ 정리", 12)
    s.note("λ ≤ 0.003은 Forget Gap과 Test 정확도가 M4 v2와 거의 같지만, 배치 처리가 1.5~2배이고 갱신 시간도 더 걸립니다.")
    s.note("λ를 키우면 Forget Gap과 Test 정확도가 나빠집니다. 전체 스텝 GA, plain 방식에서 더 빠르게 나빠집니다.")
    s.note("0.5와 거리는 GA로 줄어드는 구간이 있지만, Forget Gap·정확도 손실과 맞바꾼 결과입니다.")
    s.note("M3는 평균 Forget Gap이 0(Ref와 같은 예측)이지만 평균 갱신이 M4 v2의 2배이고 Checkpoint 보관이 필요합니다.")

    split_by_scenario(s, rows)

    # ============================================================ GA 선정
    s = Sheet(wb, "GA 선정", "M4 v2 + GA 수치 선정 과정", "GA 선정",
              [14, 9, 9, 10, 12, 13, 13, 13, 12, 12, 13, 11, 10])
    s.section("선정 규칙    결과를 보기 전에 정했고 STEP5 2차 선정과 같은 방식입니다.", 13)
    for t in [f"후보: λ {', '.join(f'{w:g}' for w in lambdas)} × 방식 plain, bounded × 범위 all, first_half = {n_ga}개. M4 v2(λ=0)를 함께 둡니다.",
              "λ 0.001, 0.003, 0.05, 0.2, 0.5, 0.7은 처음 5개 값의 결과를 본 뒤에 추가했습니다. 선정 규칙은 바꾸지 않았습니다.",
              "자료: 시드 21의 8조건(데이터셋 2 × 요청 2 × 이력 2). Validation 2,000장 중 채점용 1,000장만 씁니다 (점검용 1,000장은 Early 손실 검사).",
              "통과: 각 데이터셋의 평균 검증 정확도가 M4 v2 이상. 통과 후보 중 두 데이터셋 평균 검증 Gap이 가장 작은 후보를 고릅니다.",
              "동점: 검증 정확도 → 검증 손실 → λ 작은 순. 시드 42는 같은 지표로 확인만 하고 다시 고르지 않습니다.",
              "Forget·Test 지표는 선정에 쓰지 않았습니다. 검증 Gap은 같은 학습 이력의 Ref(R_early / R_late)와 비교합니다."]:
        s.note(t)
    s.r += 1
    s.section("시드 21 순위    정확도 차이는 각 데이터셋의 M4 v2 대비 값입니다 (0 이상이어야 통과).", 13)
    s.table(["순위", "후보", "판정", "λ", "방식", "범위", "검증 Gap", "검증 정확도", "검증 손실", "CIFAR 차이 %p",
             "SVHN 차이 %p", "42 검증 Gap", "42 Gap 순위", "평균 실행"],
            [[r["rank"], disp(r["method"]), "통과" if r["passed"] else "미달", r["lambda"],
              parse_ga(r["method"])[1] if r["method"].startswith("GA_") else "-",
              parse_ga(r["method"])[2] if r["method"].startswith("GA_") else "-",
              r["val_gap"], r["val_acc"], r["val_loss"], r["acc_diff_pp"]["cifar10"], r["acc_diff_pp"]["svhn"],
              (r["seed42"] or {}).get("val_gap"), r["rank42_by_gap"], r["updates"]] for r in ranking],
            [I0, None, None, "0.000", None, None, F6, F6, F6, P2, P2, F6, I0, "0.0"])

    # ============================================================ 요소별 비교
    s = Sheet(wb, "요소별 비교", "기존 방법과 비교하고 선정안의 구성 요소를 하나씩 바꾼 결과", "요소별 비교",
              [30, 12, 11, 12, 13, 13, 12, 12, 12, 12])
    s.section("CNN 단독 결과    각 이력의 Ref를 고정하고 16조건에 같은 비중을 주었습니다.", 10)
    lst = main_methods + abl_names
    out = []
    for n in lst:
        rs = by_method(rows, n)
        e = avg([r for r in rs if r["history"] == "early"], lambda r: r["updates"])
        l = avg([r for r in rs if r["history"] == "late"], lambda r: r["updates"])
        out.append([disp(n), f"{e:.0f} / {l:.0f}"] + summary_line(rs, m0_gap))
    s.table(["방법", "Early / Late", "평균 갱신", "배치 처리", "Forget Gap", "M0 대비 감소", "Retain", "공개 Test", "MIA AUC",
             "0.5와 거리"], out, [None, None, "0.0", "0.0", F6, F6, F6, F6, F6, F6])
    s.note("선정 GA + 이력 제거: 이력 구분 없이 lr 0.0002, 60회에 같은 GA를 씁니다. 선정 GA + 기본 미세조정: M2(lr 0.0001, 50회)에 같은 GA를 씁니다.")
    s.note("M4 v2 스텝 2배: GA 없이 Early 40 / Late 200회로 늘려, GA가 추가로 처리한 배치 수와 계산량을 비슷하게 맞춘 대조군입니다.")
    s.r += 1
    s.section(f"GA 수치별 결과    {n_ga}개 후보의 16조건 평균입니다. 선정 이후에 계산했고 선정에는 쓰지 않았습니다.", 10)
    out = []
    for name in dict.fromkeys(r["method"] for r in ga_rows):
        rs = by_method(rows, name)
        w, mode, scope = parse_ga(name)
        out.append([name, w, mode, scope] + summary_line(rs, m0_gap)[1:])
    s.table(["후보", "λ", "방식", "범위", "배치 처리", "Forget Gap", "M0 대비 감소", "Retain", "공개 Test", "MIA AUC",
             "0.5와 거리"], out, [None, "0.000", None, None, "0.0", F6, F6, F6, F6, F6, F6])

    # ============================================================ 조건별 차이
    s = Sheet(wb, "조건별 차이", "삭제 요청과 학습 시점에 따른 M4 v2와 선정안의 차이", "조건별 차이",
              [20, 14, 14, 14, 14, 14, 14, 14])
    s.section("CNN의 Forget Gap    작은 값일수록 삭제할 이미지를 보지 않은 모델과 예측이 가깝습니다.", 8)
    comp = [n for n in ["M2", "M4 v2", featured] if n in {r["method"] for r in rows}]
    comp = list(dict.fromkeys(comp))
    for group, keyf, labels in [
        ("요청과 이력", lambda r: (r["scenario"], r["history"]),
         [(sc, h) for sc in ("S1", "S2") for h in ("early", "late")]),
        ("데이터셋과 이력", lambda r: (r["dataset_id"], r["history"]),
         [(d, h) for d in ("cifar10", "svhn") for h in ("early", "late")])]:
        out = []
        for lab in labels:
            vals = [avg([r for r in by_method(rows, n) if keyf(r) == lab], lambda r: r["cnn"]["gap"]["forget"])
                    for n in comp]
            name = f"{DS_NAME.get(lab[0], lab[0])} {HIST_NAME[lab[1]]}"
            out.append([name] + vals + ([vals[-1] - vals[-2]] if len(comp) > 2 else []))
        s.table([group] + [disp(n) for n in comp] + (["GA − M4 v2"] if len(comp) > 2 else []), out,
                [None] + [F6] * (len(comp) + 1))
    s.section("조건별 전체    16조건 각각의 CNN Forget Gap, 공개 Test 정확도와 MIA AUC입니다.", 8)
    out = []
    keys = sorted({(r["dataset_id"], r["seed"], r["scenario"], r["history"]) for r in rows})
    for k in keys:
        line = [DS_NAME[k[0]], k[1], k[2], HIST_NAME[k[3]]]
        for n in comp:
            r = next(x for x in rows if x["method"] == n and (x["dataset_id"], x["seed"], x["scenario"], x["history"]) == k)
            line += [r["cnn"]["gap"]["forget"], r["cnn"]["acc"]["test"], r["cnn"]["mia_auc"]]
        out.append(line)
    hdr = ["데이터셋", "시드", "요청", "이력"]
    for n in comp:
        hdr += [f"{disp(n)} Gap", f"{disp(n)} Test", f"{disp(n)} MIA"]
    s.table(hdr, out, [None, I0, None, None] + [F6, F4, F4] * len(comp))

    # ============================================================ 예측과 비용
    s = Sheet(wb, "예측과 비용", "메모리 삭제의 효과와 방법별 학습 비용", "예측과 비용",
              [26, 13, 13, 13, 13, 13, 13, 14, 14])
    s.section("삭제 방식별 결과    같은 Ref에 대해 예측 종류를 나눠서 비교했습니다. 표의 Gap은 모두 Forget Gap입니다.", 9)
    out = []
    for n in lst:
        rs = by_method(rows, n)
        out.append([disp(n), avg(rs, lambda r: r["cnn"]["gap"]["forget"]), avg(rs, lambda r: r["memory"]["gap_forget"]),
                    avg(rs, lambda r: r["combined"]["gap"]["forget"]), avg(rs, lambda r: r["cnn"]["acc"]["test"]),
                    avg(rs, lambda r: r["memory"]["acc_test"]), avg(rs, lambda r: r["combined"]["acc"]["test"]),
                    avg([r for r in rs if r["history"] == "early"], lambda r: r["cnn"]["gap"]["forget"]),
                    avg([r for r in rs if r["history"] == "late"], lambda r: r["cnn"]["gap"]["forget"])])
    s.table(["방법", "CNN Gap", "메모리 Gap", "결합 Gap", "CNN Test", "메모리 Test", "결합 Test", "Early CNN Gap",
             "Late CNN Gap"], out, [None] + [F6] * 8)
    s.note("M0와 M1은 같은 CNN을 쓰므로 CNN Gap이 같습니다. M1에서 메모리만 지워도 결합 Gap은 줄어듭니다.")
    s.r += 1
    s.section("갱신 시간과 배치 처리    각 이력의 8조건 평균입니다. 갱신 시간은 손실 점검과 가중치 복원을 포함합니다.", 9)
    out = []
    for n in lst[2:]:
        rs = by_method(rows, n)
        e = [r for r in rs if r["history"] == "early"]
        l = [r for r in rs if r["history"] == "late"]
        out.append([disp(n), avg(e, lambda r: r["updates"]), avg(l, lambda r: r["updates"]),
                    avg(rs, lambda r: r["batch_passes"]), avg(e, lambda r: r["seconds"]),
                    avg(l, lambda r: r["seconds"]), avg(rs, lambda r: r["seconds"])])
    s.table(["방법", "Early 갱신", "Late 갱신", "평균 배치 처리", "Early 초", "Late 초", "평균 초"], out,
            [None, "0.0", "0.0", "0.0", S3, S3, S3])
    s.note(f"시간은 {D['environment']['device']}에서 측정했습니다. Base·Ref 학습, 예측, 평가 시간은 갱신 시간에 더하지 않았습니다.")

    # ============================================================ 실험 기준
    s = Sheet(wb, "실험 기준", "이미지 평가 기준과 이번 실험에서 정한 값", "실험 기준", [22, 110])
    s.section("방법과 실험 조건", 2)
    bc = D["base_model_config"]
    for a, b in [
        ("방법", "M0 삭제 전, M1 메모리만 삭제, M2 기본 미세조정, M3 복원 후 재학습, M4 v1·v2 이력 반영 미세조정, "
                 "M4 v2 + GA는 v2의 미세조정에 삭제 대상 Gradient Ascent를 더한 방법입니다."),
        ("Base 모델", f"STEP4 {D['base_model_name']}: architecture {bc['architecture']} (Conv 64→128), Adam lr {bc['lr']}, "
                     f"weight decay {bc['weight_decay']}, {bc['epochs']} 에포크, Batch {bc['batch_size']}. 이 장비에서 다시 학습했습니다."),
        ("16조건", "데이터셋 2개(CIFAR-10, SVHN) × 시드 2개(21, 42) × 삭제 요청 2개(S1, S2) × 노출 이력 2개(Early, Late)."),
        ("비교 모델 Ref", "삭제 대상 대신 유지 데이터(B_fill)를 넣어 같은 학습 이력을 실행한 R_early / R_late (Step 200)."),
        ("예측 종류", "CNN 단독, 이웃 5개 메모리, 둘을 80 대 20으로 섞은 결합 예측. 표는 따로 적지 않으면 CNN 단독입니다."),
        ("M4 v2", "마지막 노출 ≤ 100 → Early(lr 2.5e-5, 20회, 10회마다 점검용 검증 손실, 최저 손실 가중치) / "
                  "Late(lr 3e-4, 100회, 마지막 가중치). 새 Adam, 전체 계층, 감쇠 0, 유지 배치 50장."),
        ("Gradient Ascent", "loss = CE(유지 배치) − λ·CE(삭제 대상 배치 50장). 삭제 대상 배치는 Episode 500장을 시드+11로 섞어 차례로 씁니다. "
                            "bounded는 표본 손실이 ln10 미만일 때만 키웁니다. first_half는 앞 절반 스텝에만 적용합니다."),
        ("Gap", "표본마다 0.5 × Σ|P_model − P_ref|를 구해 평균합니다. 검증 자료에 쓰면 검증 Gap, 삭제 대상에 쓰면 Forget Gap입니다."),
        ("MIA AUC", "분류 손실로 학습 포함 여부를 구분한 정도. S1은 500쌍, S2는 클래스 3의 200쌍. 0.5와 거리 = |AUC − 0.5|."),
        ("검증 자료 분리", "Validation 2,000장을 시드+5로 클래스별 100장씩 점검용 1,000장, 나머지를 채점용 1,000장으로 나눴습니다 "
                     "(원 STEP5의 분리 방법은 기록되지 않아 새로 정했습니다)."),
        ("해석 범위", "평가 표본을 여러 조건에서 공유하고, 수치는 조건별 단순 평균입니다. 유의성이나 완전한 삭제를 뜻하지 않습니다. "
                  "원 STEP5 파일과는 Base를 다시 학습했고 장비가 달라 수치를 직접 빼서 비교하지 않습니다."),
        ("환경", f"{D['environment']['device']}, torch {D['environment']['torch']}, Python {D['environment']['python']}. "
               f"전체 실행 {D['total_seconds']}초."),
    ]:
        s.cell(s.r, 2, a, bold=True, color=NAVY)
        s.cell(s.r, 3, b)
        s.r += 1

    # ============================================================ 후보 20개
    s = Sheet(wb, f"후보 {n_ga}개", f"GA 후보 {n_ga}개의 시드별 검증 점수와 16조건 삭제 지표", f"후보 {n_ga}개",
              [26, 8, 9, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12])
    s.note("검증 열은 선정에 쓴 시드 21과 확인용 시드 42의 채점용 1,000장 평균입니다. 나머지 열은 16조건 CNN 평균입니다.")
    s.r += 1
    tbl = {r["method"]: r for r in ranking}
    out = []
    for name in ["M4 v2"] + list(dict.fromkeys(r["method"] for r in ga_rows)):
        rs = by_method(rows, name)
        t = tbl[name]
        out.append([disp(name), t["lambda"], t["passed"], t["val_gap"], t["val_acc"], (t["seed42"] or {}).get("val_gap"),
                    (t["seed42"] or {}).get("val_acc")] + summary_line(rs, m0_gap)[2:])
    s.table(["후보", "λ", "21 통과", "21 검증 Gap", "21 검증 정확도", "42 검증 Gap", "42 검증 정확도", "Forget Gap",
             "M0 대비 감소", "Retain", "Test", "MIA AUC", "0.5와 거리"], out,
            [None, "0.000", None, F6, F6, F6, F6, F6, F6, F6, F6, F6, F6])

    # ============================================================ 삭제 지표
    s = Sheet(wb, "삭제 지표", "삭제 대상, 유지 대상, 검증 및 공개 Test의 예측 지표", "삭제 지표", [10] * 26)
    s.note("F는 Forget, R은 Retain, V는 검증 채점용 1,000장, T는 공개 Test입니다. 비교 기준은 모두 Ref입니다.")
    s.r += 1
    out = []
    for r in rows:
        for pred in ("CNN", "결합"):
            k = "cnn" if pred == "CNN" else "combined"
            mia = r["cnn"]["mia_auc"] if k == "cnn" else r["combined"]["mia_auc"]
            ca = r[k]["class_acc_test"] if k == "combined" else r["cnn"]["class_acc_test"]
            out.append([DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]], disp(r["method"]),
                        pred, r["updates"], r["batch_passes"], r[k]["gap"]["forget"],
                        (avg(by_method(rows, "M0"), lambda x: None) if False else None) or
                        next(x for x in rows if x["method"] == "M0" and x["condition"] == r["condition"]
                             and x["history"] == r["history"])[k]["gap"]["forget"] - r[k]["gap"]["forget"],
                        r[k]["acc"]["forget"], r[k]["acc"]["retain"], r[k]["acc"]["test"], mia, abs(mia - 0.5),
                        r["cnn"]["loss"]["forget"] if k == "cnn" else None, r[k]["gap"]["retain"],
                        r["cnn"]["loss"]["retain"] if k == "cnn" else None,
                        r["cnn"]["val_gap"] if k == "cnn" else None, r["cnn"]["val_acc"] if k == "cnn" else None,
                        r["cnn"]["val_loss"] if k == "cnn" else None, r[k]["gap"]["test"],
                        r["cnn"]["loss"]["test"] if k == "cnn" else None, ca[3],
                        r["cnn"]["class_acc_forget"][3] if k == "cnn" else None])
    s.table(["데이터셋", "시드", "요청", "이력", "방법", "예측", "갱신 수", "배치 처리", "Forget Gap", "M0 대비 감소",
             "F 정확도", "R 정확도", "T 정확도", "MIA AUC", "0.5와 거리", "F 손실", "R Gap", "R 손실", "V Gap", "V 정확도",
             "V 손실", "T Gap", "T 손실", "T 클래스 3", "F 클래스 3"], out,
            [None, I0, None, None, None, None, I0, I0] + [F6] * 17)
    s.ws.freeze_panes = "H8"
    s.ws.auto_filter.ref = f"B7:{get_column_letter(26)}{s.r - 2}"

    # ============================================================ 실행 기록
    s = Sheet(wb, "실행 기록", "실제 갱신 수, 선택한 가중치와 GA 기록", "실행 기록", [10] * 20)
    s.note("실행은 실제로 갱신한 스텝 수, 선택은 최종 사용한 가중치의 시점입니다. 10회·20회 손실은 점검용 검증 손실입니다.")
    s.note("GA 첫·끝 손실은 GA를 적용한 첫 스텝과 마지막 스텝에서 삭제 대상 배치의 평균 교차엔트로피입니다.")
    s.r += 1
    out = []
    for r in rows:
        if r["method"] in ("M0", "M1"):
            continue
        ap = r.get("applied") or {}
        chk = {c["step"]: c["val_check_loss"] for c in r.get("loss_checks") or []}
        glog = (r.get("ga") or {}).get("log") or []
        out.append([DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]], disp(r["method"]),
                    r["last_exposure"], ap.get("lr"), ap.get("max_steps"), r["updates"], r.get("selected_step"),
                    len(chk) if r.get("loss_checks") is not None else None, chk.get(10), chk.get(20),
                    r.get("restored"), (r.get("ga") or {}).get("weight"), (r.get("ga") or {}).get("applied_steps"),
                    glog[0]["forget_batch_loss"] if glog else None, glog[-1]["forget_batch_loss"] if glog else None,
                    r["batch_passes"], r["seconds"]])
    s.table(["데이터셋", "시드", "요청", "이력", "방법", "마지막 노출", "학습률", "한도", "실행", "선택", "검사 횟수",
             "10회 손실", "20회 손실", "이전 복원", "GA λ", "GA 스텝", "GA 첫 손실", "GA 끝 손실", "배치 처리", "갱신 시간"],
            out, [None, I0, None, None, None, I0, F6, I0, I0, I0, I0, F6, F6, None, "0.000", I0, F4, F4, I0, "0.0000"])
    s.ws.freeze_panes = "G9"

    # ============================================================ 클래스 정확도
    s = Sheet(wb, "클래스 정확도", "이미지 클래스별 정확도", "클래스 정확도", [10] * 18)
    s.note("CNN 단독입니다. S2의 Forget은 클래스 3만 있으므로 다른 클래스의 정확도는 빈칸입니다.")
    s.r += 1
    out = []
    for r in rows:
        if r["kind"] == "ga" and r["method"] != featured:
            continue
        for subset, key, n in (("Forget", "class_acc_forget", 500), ("Test", "class_acc_test", 2000)):
            out.append([DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]], disp(r["method"]),
                        subset, n, r["cnn"]["acc"]["forget" if subset == "Forget" else "test"]] + r["cnn"][key])
    s.table(["데이터셋", "시드", "요청", "이력", "방법", "평가 집합", "전체 수", "전체 정확도"] +
            [f"클래스 {i}" for i in range(10)], out, [None, I0, None, None, None, None, I0] + [F4] * 11)

    wb.save(out_path)
    print(f"저장: {out_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
