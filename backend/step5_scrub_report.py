"""step5_scrub.py 결과 → STEP5_21_SCRUB_비교결과.xlsx (서식과 공통 표는 step5_report.py 를 따릅니다).

  python backend/step5_scrub_report.py [출력 경로]
"""
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step5_report import DS_NAME, F4, F6, HIST_NAME, I0, P2, ROOT, S3, Sheet, avg, by_method, split_by_scenario, summary_line  # noqa: E402

RESULTS = ROOT / "artifacts" / "step5" / "scrub_results.json"
DEFAULT_OUT = ROOT / "STEP5_21_SCRUB_비교결과.xlsx"
BASE = ["M0", "M1", "M2", "M3", "M4 v1", "M4 v2", "이력 제거 60회"]
DESC = {"M0": "삭제 전", "M1": "메모리 삭제", "M2": "기본 미세조정", "M3": "복원 후 재학습", "M4 v1": "최초",
        "M4 v2": "이력 반영 (기존 선정안)", "이력 제거 60회": "이력 정보 없음"}
SIGNED = "+0.0000;-0.0000;0.0000"


def parse(name):
    """SCRUB_lr{lr}_E{ep}_M{mx}_a{α} → dict."""
    p = name.split()[0].split("_")
    return {"lr": float(p[1][2:]), "epochs": int(p[2][1:]), "max_epochs": int(p[3][1:]), "alpha": float(p[4][1:])}


def label(name):
    if not name.startswith("SCRUB_"):
        return f"{name}  {DESC.get(name, '')}".strip()
    c = parse(name)
    tail = name[len(name.split()[0]):].strip()
    base = f"SCRUB lr {c['lr']:g}, {c['epochs']}에폭, 멀어지기 {c['max_epochs']}에폭, α {c['alpha']:g}"
    return f"{base} → {tail}" if tail else base


def main(out_path):
    D = json.loads(RESULTS.read_text())
    rows, ranking, chosen, top = D["rows"], D["ranking"], D["chosen"], D["top_scrub"]
    adopted = chosen != "M4 v2"
    abl = D["ablations"]
    scrub_names = list(dict.fromkeys(r["method"] for r in rows if r["kind"] == "scrub"))
    m0_gap = avg(by_method(rows, "M0"), lambda r: r["cnn"]["gap"]["forget"])
    passed = {r["method"]: r["passed"] for r in ranking}
    rank = {r["method"]: r["rank"] for r in ranking}

    def gap(n, rs=None):
        return avg(rs if rs is not None else by_method(rows, n), lambda r: r["cnn"]["gap"]["forget"])

    def sec(n):
        return avg(by_method(rows, n), lambda r: r["seconds"])

    wb = Workbook()
    wb.remove(wb.active)

    # ============================================================ 결과 요약
    s = Sheet(wb, "결과 요약", "STEP 5   선생님-학생 방식(SCRUB) Unlearning과 M4 v2 비교", "결과 요약",
              [52, 14, 14, 14, 14, 14, 14, 14, 14])
    s.section(f"① 선정안은 {label(chosen) if adopted else 'M4 v2 (SCRUB 미채택)'}입니다. "
              f"Base는 STEP4의 {D['base_model_name']} 모델입니다.", 9)
    s.note("SCRUB: 선생님 = 그 이력(Early/Late)의 Step 200 모델(고정), 학생 = 같은 모델에서 시작. 에폭마다")
    s.note("  ① 멀어지기(앞쪽 몇 에폭만): 삭제 대상 500장(10 Step)에서 −T²·KL(선생님‖학생)을 줄임 = KL을 키움")
    s.note("  ② 가까워지기(매 에폭): 유지 배치 10 Step에서 γ·CE + α·T²·KL(선생님‖학생)을 줄임 (γ 0.99, T 4)")
    if not adopted:
        s.note(f"SCRUB 후보 36개 중 시드 21 검증 기준(데이터셋별 정확도 ≥ M4 v2)을 통과하면서 M4 v2보다 검증 Gap이 작은 것이 없었습니다.")
    s.r += 1
    s.section("② 삭제 전후의 CNN 성능    CIFAR-10과 SVHN의 16조건 평균입니다. Forget Gap과 0.5와 거리는 작을수록 좋습니다.", 9)
    lst = BASE + [top] + abl
    s.table(["방법", "평균 갱신", "배치 처리", "Forget Gap", "M0 대비 감소", "Retain 정확도", "Test 정확도", "MIA AUC",
             "0.5와 거리"],
            [[label(n) + ("  (검증 Gap 1위 SCRUB)" if n == top else "")] + summary_line(by_method(rows, n), m0_gap)
             for n in lst], [None, "0.0", "0.0", F6, F6, F6, F6, F6, F6])
    s.note("배치 처리 = 학생이 순전파·역전파한 배치 수. SCRUB는 같은 수만큼 선생님 순전파(갱신 없음)를 더 합니다.")
    s.r += 1
    s.section(f"③ 검증 Gap 1위 SCRUB가 기준보다 얼마나 달라졌나    음수 Gap 감소율은 Gap이 커졌다는 뜻입니다.", 9)
    sel = summary_line(by_method(rows, top), m0_gap)
    out = []
    for n in ["M2", "M3", "M4 v2"]:
        b = summary_line(by_method(rows, n), m0_gap)
        out.append([n, b[2], sel[2], (b[2] - sel[2]) / b[2] if b[2] else None, (sel[4] - b[4]) * 100,
                    (sel[5] - b[5]) * 100, sel[7] - b[7], sel[0] - b[0]])
    s.table(["비교 기준", "기준 Gap", "SCRUB Gap", "Gap 감소율", "Retain %p", "Test %p", "거리 차이", "추가 갱신"],
            out, [None, F6, F6, "0.0%", P2, P2, F6, "0.0"])
    keys = sorted({(r["condition"], r["history"]) for r in rows})
    better = sum(gap(None, [r for r in by_method(rows, top) if (r["condition"], r["history"]) == k]) <
                 gap(None, [r for r in by_method(rows, "M4 v2") if (r["condition"], r["history"]) == k]) for k in keys)
    s.note(f"M4 v2와 비교하면 16조건 중 {better}개에서 Forget Gap이 줄고 {16 - better}개에서 같거나 커졌습니다.")

    # ============================================================ 핵심 비교
    s = Sheet(wb, "핵심 비교", "기존 방법과 SCRUB의 삭제 효과와 비용", "핵심 비교",
              [60, 12, 12, 12, 11, 11, 11, 11, 11, 13, 13, 9])
    hdr = ["방법", "Forget Gap", "Test 정확도", "0.5와 거리", "평균 갱신", "배치 처리", "Early 초", "Late 초", "평균 초",
           "시간 (M4 v2=1)", "Gap − M4 v2", "시드 21"]
    fmt = [None, F4, F4, F4, "0.0", "0.0", S3, S3, S3, "0.00", SIGNED, None]

    def core(text, n):
        s.groups[-1][1].append((text, n))
        rs = by_method(rows, n)
        return [text, gap(n), avg(rs, lambda r: r["cnn"]["acc"]["test"]),
                avg(rs, lambda r: abs(r["cnn"]["mia_auc"] - 0.5)), avg(rs, lambda r: r["updates"]),
                avg(rs, lambda r: r["batch_passes"]),
                avg([r for r in rs if r["history"] == "early"], lambda r: r["seconds"]),
                avg([r for r in rs if r["history"] == "late"], lambda r: r["seconds"]), sec(n), sec(n) / sec("M4 v2"),
                gap(n) - gap("M4 v2"), ("통과" if passed[n] else "미달") if n in passed and n != "M4 v2" else "-"]

    s.section("① 대표 방법 비교    16조건 평균, CNN 단독입니다. Forget Gap, 0.5와 거리, 비용은 작을수록 좋습니다.", 12)
    s.table(hdr, [core(label(n) + ("  (검증 Gap 1위)" if n == top else ""), n)
                  for n in ["M2", "M3", "M4 v2", top] + abl], fmt)
    s.note(f"초는 {D['environment']['device']}에서 조건당 1회 잰 갱신 시간이며 측정 편차가 있습니다. 선생님 순전파 시간은 포함했습니다.")
    s.r += 1
    no = "②③④⑤⑥⑦⑧⑨"
    g = D["scrub_grid"]
    for i, lr in enumerate(g["lr"]):
        s.section(f"{no[i]} 학습률 {lr:g}    전체 에폭 × 멀어지기 에폭 × α (36개 후보 중 12개)", 12)
        s.table(hdr, [core("M4 v2", "M4 v2")] +
                [core(f"{ep}에폭, 멀어지기 {mx}에폭, α {a:g}", f"SCRUB_lr{lr:g}_E{ep}_M{mx}_a{a:g}")
                 for ep in g["epochs"] for mx in g["max_epochs"] for a in g["alpha"]], fmt)
    split_by_scenario(s, rows)

    # ============================================================ SCRUB 선정
    s = Sheet(wb, "SCRUB 선정", "SCRUB 수치 선정 과정", "SCRUB 선정", [44, 8, 9, 9, 9, 9, 12, 12, 12, 12, 12, 12, 11, 10])
    s.section("선정 규칙    결과를 보기 전에 정했고 앞선 STEP5 실험과 같은 방식입니다.", 14)
    for t in ["후보: lr 5e-5, 1e-4, 3e-4 × 전체 에폭 3, 5 × 멀어지기 에폭 1, 2 × α 0.001, 0.1, 1 = 36개. M4 v2를 함께 둡니다.",
              "에폭 = 멀어지기 10 Step(삭제 대상 500장, 앞쪽 에폭만) + 가까워지기 10 Step(유지 배치). Early·Late에 같은 설정을 씁니다.",
              "자료: 시드 21의 8조건, Validation 채점용 1,000장. 통과 = 각 데이터셋 평균 검증 정확도 ≥ M4 v2.",
              "통과 후보 중 두 데이터셋 평균 검증 Gap이 가장 작은 것. 동점은 검증 정확도 → 검증 손실 → lr 작은 순.",
              "시드 42는 같은 지표로 확인만 합니다. Forget·Test 지표는 선정에 쓰지 않았습니다.",
              "Ablation은 검증 Gap이 가장 작은 SCRUB(통과 여부와 관계없이)에 대해 멀어지기 없음, 매 에폭 멀어지기를 실행했습니다."]:
        s.note(t)
    s.r += 1
    s.section("시드 21 순위", 14)
    s.table(["후보", "순위", "판정", "lr", "에폭", "멀어지기", "α", "검증 Gap", "검증 정확도", "검증 손실", "CIFAR 차이 %p",
             "SVHN 차이 %p", "42 검증 Gap", "42 순위"],
            [[label(r["method"]), r["rank"], "통과" if r["passed"] else "미달"] +
             ([parse(r["method"])[k] for k in ("lr", "epochs", "max_epochs", "alpha")] if r["method"].startswith("SCRUB_")
              else ["-"] * 4) +
             [r["val_gap"], r["val_acc"], r["val_loss"], r["acc_diff_pp"]["cifar10"], r["acc_diff_pp"]["svhn"],
              r["seed42"]["val_gap"], r["rank42_by_gap"]] for r in ranking],
            [None, I0, None, "0.00000", I0, I0, "0.000", F6, F6, F6, P2, P2, F6, I0])

    # ============================================================ 요소별 비교
    s = Sheet(wb, "요소별 비교", "SCRUB 구성 요소와 수치별 효과", "요소별 비교", [60, 12, 11, 11, 12, 12, 12, 12, 12, 12])
    s.section("멀어지기 단계 Ablation    검증 Gap 1위 SCRUB에서 멀어지기 에폭 수만 바꿨습니다.", 10)
    out = []
    for n in [top] + abl + ["M4 v2"]:
        rs = by_method(rows, n)
        out.append([label(n), avg(rs, lambda r: r.get("max_steps") or 0), avg(rs, lambda r: r.get("min_steps") or r["updates"]),
                    gap(n), gap(None, [r for r in rs if r["history"] == "early"]),
                    gap(None, [r for r in rs if r["history"] == "late"]), avg(rs, lambda r: r["cnn"]["acc"]["retain"]),
                    avg(rs, lambda r: r["cnn"]["acc"]["test"]), avg(rs, lambda r: r["cnn"]["mia_auc"]),
                    avg(rs, lambda r: abs(r["cnn"]["mia_auc"] - 0.5))])
    s.table(["방법", "멀어지기 Step", "가까워지기 Step", "Forget Gap", "Early Gap", "Late Gap", "Retain", "Test", "MIA AUC",
             "0.5와 거리"], out, [None, "0.0", "0.0", F6, F6, F6, F6, F6, F6, F6])
    s.note("M4 v2 행의 가까워지기 Step 칸은 M4 v2의 전체 갱신 수입니다.")
    s.r += 1
    for key, title in (("alpha", "α (유지 단계 KL 가중치)"), ("max_epochs", "멀어지기 에폭 수"), ("epochs", "전체 에폭 수"),
                       ("lr", "학습률")):
        s.section(f"{title}별 평균    나머지 수치는 36개 후보 전체에서 평균했습니다 (선정 이후 계산, 선정에는 쓰지 않음).", 10)
        out = []
        for v in g[key]:
            names = [n for n in scrub_names if parse(n)[key] == v]
            rs = [r for n in names for r in by_method(rows, n)]
            out.append([f"{title} {v:g}", len(names), gap(None, rs), gap(None, [r for r in rs if r["history"] == "early"]),
                        gap(None, [r for r in rs if r["history"] == "late"]), avg(rs, lambda r: r["cnn"]["acc"]["test"]),
                        avg(rs, lambda r: abs(r["cnn"]["mia_auc"] - 0.5)),
                        sum(passed[n] for n in names)])
        s.table(["값", "후보 수", "Forget Gap", "Early Gap", "Late Gap", "Test", "0.5와 거리", "시드 21 통과"], out,
                [None, I0, F6, F6, F6, F6, F6, I0])

    # ============================================================ 조건별 차이
    s = Sheet(wb, "조건별 차이", "삭제 요청·이력·데이터셋별 M4 v2와 SCRUB 차이", "조건별 차이", [22, 14, 14, 14, 14, 14, 14, 14, 14, 14])
    comp = ["M2", "M4 v2", top]
    s.section("CNN의 Forget Gap    작을수록 삭제할 이미지를 보지 않은 모델과 예측이 가깝습니다.", 6)
    for group, keyf, labs in [("요청과 이력", lambda r: (r["scenario"], r["history"]),
                               [(a, b) for a in ("S1", "S2") for b in ("early", "late")]),
                              ("데이터셋과 이력", lambda r: (r["dataset_id"], r["history"]),
                               [(a, b) for a in ("cifar10", "svhn") for b in ("early", "late")])]:
        out = []
        for lab in labs:
            v = [gap(None, [r for r in by_method(rows, n) if keyf(r) == lab]) for n in comp]
            out.append([f"{DS_NAME.get(lab[0], lab[0])} {HIST_NAME[lab[1]]}"] + v + [v[2] - v[1]])
        s.table([group, "M2", "M4 v2", "SCRUB (검증 1위)", "SCRUB − M4 v2"], out, [None, F6, F6, F6, SIGNED])
    s.section("조건별 전체    16조건 각각의 CNN Forget Gap, 공개 Test 정확도, MIA AUC입니다.", 10)
    out = []
    for k in sorted({(r["dataset_id"], r["seed"], r["scenario"], r["history"]) for r in rows}):
        line = [DS_NAME[k[0]], k[1], k[2], HIST_NAME[k[3]]]
        for n in comp:
            r = next(x for x in rows if x["method"] == n and (x["dataset_id"], x["seed"], x["scenario"], x["history"]) == k)
            line += [r["cnn"]["gap"]["forget"], r["cnn"]["acc"]["test"], r["cnn"]["mia_auc"]]
        out.append(line)
    hdr2 = ["데이터셋", "시드", "요청", "이력"]
    for n in ("M2", "M4 v2", "SCRUB"):
        hdr2 += [f"{n} Gap", f"{n} Test", f"{n} MIA"]
    s.table(hdr2, out, [None, I0, None, None] + [F6, F4, F4] * 3)

    # ============================================================ 예측과 비용
    s = Sheet(wb, "예측과 비용", "예측 종류별 Gap과 방법별 학습 비용", "예측과 비용", [60, 13, 13, 13, 13, 13, 13, 13, 13])
    s.section("삭제 방식별 결과    같은 Ref에 대해 예측 종류를 나눠서 비교했습니다. 표의 Gap은 모두 Forget Gap입니다.", 9)
    out = []
    for n in lst:
        rs = by_method(rows, n)
        out.append([label(n), gap(n), avg(rs, lambda r: r["memory"]["gap_forget"]), avg(rs, lambda r: r["combined"]["gap"]["forget"]),
                    avg(rs, lambda r: r["cnn"]["acc"]["test"]), avg(rs, lambda r: r["memory"]["acc_test"]),
                    avg(rs, lambda r: r["combined"]["acc"]["test"])])
    s.table(["방법", "CNN Gap", "메모리 Gap", "결합 Gap", "CNN Test", "메모리 Test", "결합 Test"], out, [None] + [F6] * 6)
    s.r += 1
    s.section("갱신 시간과 배치 처리    각 이력의 8조건 평균입니다.", 9)
    out = []
    for n in lst[2:]:
        rs = by_method(rows, n)
        e, l = [r for r in rs if r["history"] == "early"], [r for r in rs if r["history"] == "late"]
        out.append([label(n), avg(e, lambda r: r["updates"]), avg(l, lambda r: r["updates"]),
                    avg(rs, lambda r: r.get("teacher_forwards") or 0), avg(e, lambda r: r["seconds"]),
                    avg(l, lambda r: r["seconds"]), avg(rs, lambda r: r["seconds"])])
    s.table(["방법", "Early 갱신", "Late 갱신", "선생님 순전파", "Early 초", "Late 초", "평균 초"], out,
            [None, "0.0", "0.0", "0.0", S3, S3, S3])
    s.note("SCRUB와 M3는 이력의 Checkpoint가 필요합니다 (SCRUB는 Step 200 = 선생님, M3는 노출 이전 Checkpoint).")

    # ============================================================ 실험 기준
    s = Sheet(wb, "실험 기준", "SCRUB 실험에서 정한 값과 해석 범위", "실험 기준", [22, 120])
    s.section("방법과 실험 조건", 2)
    d = D["scrub_default"]
    for a, b in [
        ("출처", "Kurmanji et al., 2023, Towards Unbounded Machine Unlearning (SCRUB). 원 구현 github.com/meghdadk/SCRUB를 참고해 새로 작성했습니다."),
        ("선생님·학생", "선생님 = Early 또는 Late의 Step 200 모델(Original, 고정). 학생 = 같은 가중치에서 시작해 갱신합니다."),
        ("멀어지기", "앞쪽 max_epochs 에폭에서만. 삭제 대상 500장을 시드+13으로 섞어 50장씩 10 Step, loss = −T²·KL(p_선생님^T ‖ p_학생^T)."),
        ("가까워지기", f"매 에폭 유지 배치 {d['retain_steps']} Step, loss = γ·CE + α·T²·KL (γ {d['gamma']}, T {d['temperature']:g}). "
                  "유지 배치는 M2·M4 v2와 같은 순서로 시작하며 Episode는 넣지 않습니다."),
        ("원 구현과 다른 점", "SGD 대신 팀 코드의 Adam(weight decay 0). 유지 단계는 Base 전체가 아니라 에폭마다 10배치. 학생과 선생님이 같은 상태에서 "
                       "시작하므로 첫 멀어지기 Step의 KL 기울기는 0에 가깝고, Adam이 부동소수점 오차 수준의 기울기를 정규화해 움직이기 시작합니다 "
                       "(원 구현은 BatchNorm의 학습/평가 모드 차이로 처음부터 차이가 납니다). 결정적 모드라 결과는 재현됩니다."),
        ("Base 모델", f"STEP4 {D['base_model_name']} (Conv 64→128, Adam lr 0.001, weight decay 0.0001, 5에포크)."),
        ("16조건", "데이터셋 2개(CIFAR-10, SVHN) × 시드 2개(21, 42) × 삭제 요청 2개(S1, S2) × 노출 이력 2개(Early, Late). "
                 "M4 v2·M2·M3와 같은 Original·Ref Checkpoint를 씁니다."),
        ("Gap·MIA", "Gap = 표본별 0.5 × Σ|P_model − P_ref|의 평균, Ref = R_early / R_late. MIA는 손실 기반 ROC-AUC, 0.5와 거리 = |AUC − 0.5|."),
        ("검증 자료", "Validation 2,000장을 시드+5로 클래스별 층화해 점검용 1,000장(M4 v2 Early 손실 검사)과 채점용 1,000장(선정)으로 나눴습니다."),
        ("해석 범위", "평가 표본을 여러 조건에서 공유하고 수치는 조건별 단순 평균입니다. 유의성이나 완전한 삭제를 뜻하지 않습니다."),
        ("환경", f"{D['environment']['device']}, torch {D['environment']['torch']}, Python {D['environment']['python']}. "
               f"전체 실행 {D['total_seconds']}초."),
    ]:
        s.cell(s.r, 2, a, bold=True)
        s.cell(s.r, 3, b)
        s.r += 1

    # ============================================================ 후보 36개
    s = Sheet(wb, "후보 36개", "SCRUB 후보 36개의 검증 점수와 16조건 삭제 지표", "후보 36개",
              [52, 9, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12])
    s.note("검증 열은 시드 21(선정)과 42(확인)의 채점용 1,000장 평균입니다. 나머지는 16조건 CNN 평균입니다.")
    s.r += 1
    tbl = {r["method"]: r for r in ranking}
    s.table(["후보", "21 통과", "21 검증 Gap", "21 검증 정확도", "42 검증 Gap", "42 검증 정확도", "Forget Gap", "M0 대비 감소",
             "Retain", "Test", "MIA AUC", "0.5와 거리"],
            [[label(n), tbl[n]["passed"], tbl[n]["val_gap"], tbl[n]["val_acc"], tbl[n]["seed42"]["val_gap"],
              tbl[n]["seed42"]["val_acc"]] + summary_line(by_method(rows, n), m0_gap)[2:]
             for n in ["M4 v2"] + scrub_names], [None, None] + [F6] * 10)

    # ============================================================ 삭제 지표
    s = Sheet(wb, "삭제 지표", "삭제 대상, 유지 대상, 검증 및 공개 Test의 예측 지표", "삭제 지표", [10] * 26)
    s.note("F는 Forget, R은 Retain, V는 검증 채점용 1,000장, T는 공개 Test입니다. 비교 기준은 모두 Ref, 예측은 CNN 단독입니다.")
    s.r += 1
    m0 = {(r["condition"], r["history"]): r for r in by_method(rows, "M0")}
    out = []
    for r in rows:
        k = r["cnn"]
        out.append([DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]], label(r["method"]),
                    r["updates"], r["batch_passes"], k["gap"]["forget"],
                    m0[(r["condition"], r["history"])]["cnn"]["gap"]["forget"] - k["gap"]["forget"],
                    k["acc"]["forget"], k["acc"]["retain"], k["acc"]["test"], k["mia_auc"], abs(k["mia_auc"] - 0.5),
                    k["loss"]["forget"], k["gap"]["retain"], k["loss"]["retain"], k["val_gap"], k["val_acc"], k["val_loss"],
                    k["gap"]["test"], k["loss"]["test"], k["class_acc_test"][3], k["class_acc_forget"][3]])
    s.table(["데이터셋", "시드", "요청", "이력", "방법", "갱신 수", "배치 처리", "Forget Gap", "M0 대비 감소", "F 정확도",
             "R 정확도", "T 정확도", "MIA AUC", "0.5와 거리", "F 손실", "R Gap", "R 손실", "V Gap", "V 정확도", "V 손실",
             "T Gap", "T 손실", "T 클래스 3", "F 클래스 3"], out, [None, I0, None, None, None, I0, I0] + [F6] * 17)
    s.ws.freeze_panes = "G8"
    s.ws.auto_filter.ref = f"B7:{get_column_letter(25)}{s.r - 2}"

    # ============================================================ 실행 기록
    s = Sheet(wb, "실행 기록", "SCRUB 에폭별 손실 기록", "실행 기록", [10] * 20)
    s.note("멀어지기 KL 첫·끝 = 그 에폭 멀어지기 단계의 첫·마지막 Step에서 삭제 대상 배치의 T²·KL(선생님‖학생).")
    s.note("유지 CE·KL = 그 에폭 가까워지기 단계의 평균. 검증 1위 SCRUB과 Ablation만 실었습니다.")
    s.r += 1
    out = []
    for r in rows:
        if r["method"] not in [top] + abl:
            continue
        for e in r["scrub_log"]:
            out.append([DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]], label(r["method"]),
                        e["epoch"], e.get("forget_kl_first"), e.get("forget_kl_last"), e["retain_ce_mean"],
                        e["retain_kl_mean"], r["seconds"]])
    s.table(["데이터셋", "시드", "요청", "이력", "방법", "에폭", "멀어지기 KL 첫", "멀어지기 KL 끝", "유지 CE", "유지 KL",
             "갱신 시간"], out, [None, I0, None, None, None, I0, F4, F4, F4, F4, "0.0000"])
    s.ws.freeze_panes = "H8"

    # ============================================================ 클래스 정확도
    s = Sheet(wb, "클래스 정확도", "이미지 클래스별 정확도", "클래스 정확도", [10] * 18)
    s.note("CNN 단독입니다. S2의 Forget은 클래스 3만 있으므로 다른 클래스의 정확도는 빈칸입니다.")
    s.r += 1
    out = []
    for r in rows:
        if r["kind"] == "scrub" and r["method"] != top:
            continue
        for sub, key, n in (("Forget", "class_acc_forget", 500), ("Test", "class_acc_test", 2000)):
            out.append([DS_NAME[r["dataset_id"]], r["seed"], r["scenario"], HIST_NAME[r["history"]], label(r["method"]),
                        sub, n, r["cnn"]["acc"]["forget" if sub == "Forget" else "test"]] + r["cnn"][key])
    s.table(["데이터셋", "시드", "요청", "이력", "방법", "평가 집합", "전체 수", "전체 정확도"] +
            [f"클래스 {i}" for i in range(10)], out, [None, I0, None, None, None, None, I0] + [F4] * 11)

    wb.save(out_path)
    print(f"저장: {out_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
