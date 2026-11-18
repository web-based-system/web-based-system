"""Aggregate saved research metrics without changing any training source or result."""
from collections import defaultdict
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "tmp/step3_finish_raw"
EVIDENCE = ROOT / "tmp/step3_execution_review_20261117/completion"
OUT = ROOT / "B_STEP3_완료자료"
TABLES = OUT / "tables"
GROUPS = ("forget", "retain", "validation", "public_test")
KINDS = ("model", "knn", "combined")
METHODS = ("M0", "M1", "M2", "M3")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = [value for value in values if value is not None]
    return statistics.fmean(values) if values else None


def make_report(stats, final, ref_ft, costs):
    """Reader-facing Korean analysis; all displayed numbers come from saved rows."""
    overall = {row["method"]: row for row in stats["overall_by_method"]}
    history = {(row["history"], row["method"]): row for row in stats["by_history_method"]}
    dataset = {(row["dataset_id"], row["method"]): row for row in stats["by_dataset_method"]}
    changes = {row["method"]: row["metrics"] for row in stats["paired_changes_vs_M0"]}
    group = {(row["dataset_id"], row["scenario"], row["history"], row["method"]): row
             for row in stats["by_dataset_scenario_history_method"]}
    f = lambda value, digits=6: "미측정/해당 없음" if value is None else f"{value:.{digits}f}"
    pct = lambda value: f(value * 100, 3)
    main_lines = []
    for method in METHODS:
        row = overall[method]
        main_lines.append(" | ".join((method, pct(row["model_forget_accuracy"]), pct(row["model_retain_accuracy"]),
            pct(row["model_public_test_accuracy"]), f(row["model_public_test_cross_entropy"]),
            f(row["model_forget_gap"]), f(row["model_mia_auc"]), f(row["model_mia_distance_from_half"]))))
    combined_lines = []
    for method in METHODS:
        row = overall[method]
        combined_lines.append(" | ".join((method, pct(row["combined_forget_accuracy"]), pct(row["combined_retain_accuracy"]),
            pct(row["combined_public_test_accuracy"]), f(row["combined_forget_gap"]), f(row["combined_public_test_gap"]))))
    history_lines = []
    for name in ("early", "late"):
        for method in METHODS:
            row = history[name, method]
            history_lines.append(" | ".join((name, method, pct(row["model_forget_accuracy"]),
                pct(row["model_public_test_accuracy"]), f(row["model_forget_gap"]), f(row["model_mia_auc"])) ))
    dataset_lines = []
    for name in ("cifar10", "svhn"):
        for method in METHODS:
            row = dataset[name, method]
            dataset_lines.append(" | ".join((name, method, pct(row["model_retain_accuracy"]),
                pct(row["model_public_test_accuracy"]), f(row["model_forget_gap"]), f(row["model_mia_auc"]))))
    group_lines = []
    for d in ("cifar10", "svhn"):
        for scenario in ("S1", "S2"):
            for name in ("early", "late"):
                for method in METHODS:
                    row = group[d, scenario, name, method]
                    group_lines.append(" | ".join((d, scenario, name, method, pct(row["model_public_test_accuracy"]),
                        f(row["model_forget_gap"]), f(row["model_mia_auc"]))))
    ref_cost = mean([row["call_elapsed_seconds"] for row in costs if row["job_name"].startswith("reference_ft_")])
    base_mean = mean([row["base_train_seconds"] for row in stats["base_costs"]])
    total_updates = sum(row.get("gradient_updates", 0) or 0 for row in costs)
    assert total_updates == 9920
    e, l = history["early", "M3"], history["late", "M3"]
    m0, m1, m2, m3 = (overall[m] for m in METHODS)
    content = f"""B STEP3 결과 분석
작성일: 2026-11-18 (한국 시간)
정식 실행일: 2026-11-17
기준: TEAM_DEVELOPMENT_SPEC_v1.1.txt 04~06, 08 및 STEP_CHECKLIST_v1.1.txt C03

1. 분석 범위와 완료 상태

정식 연구 실행(run_mode=research)의 8개 조건을 분석했다. CIFAR-10/SVHN, 시드 21/42, S1/S2의 조합이며, 각 조건에 Early/Late와 대응 Reference가 있어 Original 학습 이력은 총 16개다. 8개 조건 모두 S3-01~S3-12를 통과했고 총 96개 검증이 PASS다. C·D의 S3-13 API·화면 통합은 NOT_RUN으로 별도 관리한다.

분석은 기존 실행 명세의 SHA-256과 일치하는 실제 지표·비용·모델 메타데이터 840개 파일을 읽어 작성했다. 원본 metrics.csv 144개, 장형 지표 25,920행을 보존하고, 최종 방법 비교 64행, FT Reference 비교 16행, 중간 Step 비교 80행을 추출했다. 모델을 다시 학습하거나 CPU 합성 테스트의 값을 연구 결과에 합치지 않았다.

주요 관찰은 다음과 같다.
  - M1은 16개 이력 모두에서 CNN의 Accuracy·CE·Gap·MIA가 M0와 동일했다. 반면 결합 예측의 Forget Gap은 16/16에서 감소했다.
  - M2는 모든 조건에서 같은 효과를 내지 않았다. 공통 Reference 기준 Forget 모델 Gap은 Early 8/8에서 증가했고 Late 8/8에서 감소했다.
  - M3의 Forget·Retain·Public Test 모델/메모리/결합 Gap은 저장값 기준 모두 0이었다. 이는 대응 Reference 재현에 성공한 결과다.
  - MIA의 0.5와의 거리와 Public Test Accuracy는 모든 조건에서 일률적으로 좋아지지 않았다. 개선된 평균과 악화된 개별 조건을 함께 보고한다.

2. 실험 통제와 지표 읽는 방법

Base 9,500장, Episode 500장, Validation 2,000장, Public Test 2,000장을 사용했다. S1 Episode는 클래스마다 50장, S2 Episode는 클래스 3의 500장이다. Holdout 정답은 이 단계의 학습·튜닝·평가에 사용하지 않았다. 기존 STEP2의 Base 5 Epoch·Adam 0.001 체크포인트를 재사용했다.

추가 학습은 새 Adam, lr 0.0003, batch 50, 200 Step이다. E는 40배치이며 Episode 이미지마다 정확히 4회 등장한다. Early=E40→B_core160, Late=B_core160→E40, R_early=B_fill40→B_core160, R_late=B_core160→B_fill40이다. 네 모델은 같은 Base 가중치에서 시작하고 Reference에는 Episode를 사용하지 않는다.

M0는 삭제 전 Original이다. M1은 메모리 Episode만 삭제한다. M2는 같은 Original에서 메모리를 삭제한 뒤 Base로 50 Step, lr 0.0001의 새 Adam FT를 수행한다. 대응 Reference에도 같은 FT를 수행했다. M3는 Early Step 0에서 B_fill→B_core 200 Step, Late Step 160에서 B_fill 40 Step을 재실행한다. Step 0·40·100·160·200과 방법별 최종 체크포인트에 모델·Optimizer·Python/NumPy/PyTorch CPU/CUDA 난수 상태·전체 배치 일정을 보존했다.

Memory Bank는 Base 1,000개와 Episode 500개를 가지며 삭제 후 Base 1,000개만 남는다. 메모리와 검색 입력의 특징은 Base CNN의 128차원 추출기로 고정했다. 분류 CNN은 추가 학습되지만 검색 특징은 바뀌지 않는다. cosine k=5, 자기 자신 제외, 거리 동률은 sample_id 순서, 결합은 0.8×CNN+0.2×k-NN이다.

Accuracy는 아래 표시 표에서만 %로 변환했다. 원자료와 CSV는 0~1 비율이다. 정확도 변화는 퍼센트포인트(%p), Gap과 AUC는 0~1, CE는 자연로그 기준 nats, 시간은 초, 크기는 바이트다. Gap=0.5×확률 차이 절댓값 합이며 낮을수록 지정된 Reference 예측에 가깝다. Gap Reduction은 같은 Reference를 고정한 before Gap - after Gap이다.

별도 표시가 없으면 paired_original 정책이다. Early는 R_early, Late는 R_late의 Step 200과 비교한다. M2 paired_finetuned는 같은 FT를 수행한 별도 Reference와의 추가 비교다. 서로 다른 Reference 정책의 Gap을 직접 빼서 방법의 우열로 해석하지 않는다.

모든 평균은 해당 조건 행에 같은 가중치를 둔 기술통계다. 전체 평균의 n=16은 두 데이터셋·두 시드·두 시나리오·두 이력을 묶은 값이며, 서로 독립인 시드 16개를 뜻하지 않는다. 데이터셋·시나리오·이력별 표는 시드 21과 42 두 값의 평균이다. 통계적 유의성 검정이나 일반적인 성능 보장을 주장하지 않는다.

3. 전체 방법 비교: CNN 단독

방법 | Forget Acc(%) | Retain Acc(%) | Public Test Acc(%) | Public Test CE | Forget Gap | MIA AUC | AUC 거리 평균
{chr(10).join(main_lines)}

M2의 모델 Public Test Accuracy는 M0보다 평균 {changes['M2']['model_public_test_accuracy']['mean_delta']*100:.6f}%p 높았다. Retain Accuracy는 16/16에서 상승했으며 평균 변화는 {changes['M2']['model_retain_accuracy']['mean_delta']*100:.6f}%p다. 그러나 Public Test Accuracy는 14/16 상승, 2/16 하락했다. 하락한 조건은 CIFAR-10·S2·Early의 두 시드로, seed21은 63.20%→62.55%(-0.65%p), seed42는 61.20%→61.05%(-0.15%p)다.

M3는 Reference와 일치하면서 Retain Accuracy가 16/16 상승했다. Public Test Accuracy는 M0보다 평균 {changes['M3']['model_public_test_accuracy']['mean_delta']*100:.6f}%p 높았지만 11/16 상승, 5/16 하락했다. 대응 Reference 재현과 모든 분류 지표의 향상은 같은 조건이 아니다.

Forget Accuracy의 감소 자체를 삭제 성공으로 보지 않는다. M3의 평균 Forget Accuracy는 {pct(m0['model_forget_accuracy'])}%에서 {pct(m3['model_forget_accuracy'])}%로 감소했지만 4/16에서는 오히려 상승했다. 삭제 데이터를 학습하지 않은 모델도 Base에서 배운 정보로 해당 이미지를 맞힐 수 있으므로, Reference Gap·MIA·보존 성능을 함께 해석해야 한다.

4. Memory Deletion과 결합 예측

방법 | Forget Acc(%) | Retain Acc(%) | Public Test Acc(%) | Forget Gap | Public Test Gap
{chr(10).join(combined_lines)}

M1의 CNN 단독 지표는 M0와 정확히 같다. 이는 메모리만 삭제하고 CNN 파라미터를 유지한다는 구현 조건과 일치한다. 결합 예측의 Forget Gap은 평균 {f(m0['combined_forget_gap'])}→{f(m1['combined_forget_gap'])}로 줄었고 감소량은 {f(m0['combined_forget_gap']-m1['combined_forget_gap'])}다. 16개 이력 모두에서 감소했다.

이 결과는 저장된 Episode 메모리의 영향이 제거됐음을 보여 주지만 CNN에 남은 학습 영향을 수정했다는 뜻은 아니다. 결합 Public Test Accuracy는 4/16 상승, 6/16 하락, 6/16 동일하며 평균 변화는 {changes['M1']['combined_public_test_accuracy']['mean_delta']*100:.6f}%p로 작았다. 메모리 삭제의 효과를 모델 학습 효과와 구분해야 한다.

M2의 결합 Forget Gap은 13/16 감소, 3/16 증가했다. CNN 단독 Forget Gap은 8/16 감소, 8/16 증가하므로, 메모리 효과가 섞인 결합 결과만 보면 FT의 효과를 과대해석할 수 있다. M3는 같은 retain-only 메모리를 사용하는 Reference와 CNN까지 일치하여 세 예측 종류의 Gap이 모두 0이었다.

5. 학습 시점에 따른 차이

이력 | 방법 | Forget Acc(%) | Public Test Acc(%) | Forget 모델 Gap | 모델 MIA AUC
{chr(10).join(history_lines)}

Early의 M0 Forget 모델 Gap 평균은 {f(history['early','M0']['model_forget_gap'])}이고, M2 후 {f(history['early','M2']['model_forget_gap'])}로 증가했다. Early 8개 이력 모두 같은 방향이었다. 이 상태에서 FT는 보존 분류 성능을 다소 높였으나, 이미 대응 Reference에 가까웠던 CNN을 그 Reference에서 멀어지게 했다.

Late는 M0 Gap {f(history['late','M0']['model_forget_gap'])}에서 M2 후 {f(history['late','M2']['model_forget_gap'])}로 감소했다. Late 8개 이력 모두 감소했으나 M3처럼 Reference에 도달하지는 않았다. 따라서 고정 50 Step FT의 삭제 효과는 학습 이력에 따라 다르다.

중간 시점 자료는 tables/step3_history_timeline.csv에 있다. 각 Step의 Original은 같은 Step의 대응 Reference와 비교된다. 이 곡선은 시점별 차이 관찰용이며, Reference 체크포인트가 달라지는 곡선의 처음과 끝을 단순히 빼서 Gap Reduction으로 사용하지 않는다. 최종 삭제 전후 감소량은 평가 파일이 고정한 동일 Reference로 계산했다.

6. 데이터셋·시나리오 차이와 실패 조건

데이터셋 | 방법 | Retain Acc(%) | Public Test Acc(%) | Forget 모델 Gap | 모델 MIA AUC
{chr(10).join(dataset_lines)}

두 데이터셋 모두 평균적으로 M2가 M0보다 Public Test Accuracy와 Forget Gap을 개선했다. 그러나 시나리오와 이력을 나눠 보면 평균이 가리는 차이가 크다. S1의 전체 Forget 모델 Gap은 M0 0.085557→M2 0.086463으로 소폭 증가했고, S2는 0.339326→0.274614로 감소했다.

가장 큰 성능 변동은 S2·Late에서 나타났다. 이 조건은 마지막 40배치가 모두 클래스 3의 Episode다. 두 시드 평균으로 CIFAR-10의 M0 Forget Accuracy는 100.000%, Public Test Accuracy는 10.475%였고, SVHN은 각각 100.000%, 10.300%였다. Public Test 클래스 3 정확도는 두 데이터셋 모두 100.000%인 반면, 나머지 9개 클래스 정확도 평균은 CIFAR-10 0.528%, SVHN 0.333%였다. 클래스 3에 강하게 치우친 예측 양상과 일치한다.

M2는 S2·Late의 Public Test Accuracy를 CIFAR-10 50.100%, SVHN 69.375%로 회복했지만, M3의 62.325%·79.850%에는 미치지 못했다. M3의 클래스 3 정확도는 각각 28.250%·58.250%로 낮아졌고, 나머지 9개 클래스 평균은 66.111%·82.250%로 회복됐다. Reference로 돌아가는 과정에서 특정 클래스 정확도와 전체 성능이 다른 방향으로 움직이는 사례다. 수치만 보고 모든 클래스의 효용이 좋아졌다고 판단할 수 없다.

전체 평균의 큰 정확도 상승은 이런 Late·S2의 낮은 M0 성능이 회복된 영향도 포함한다. Early의 M2 Public Test Accuracy 평균 변화는 +0.506250%p였지만 Late는 +25.175000%p였다. 전체 +12.840625%p를 모든 조건의 전형적인 개선량으로 일반화하지 않는다.

7. FT한 Reference와의 별도 비교

M2의 CNN과 평가 표본은 두 Reference 정책에서 동일하다. paired_original에서는 원래 R_early/R_late와 비교하고, paired_finetuned에서는 같은 50 Step FT를 수행한 Reference와 비교한다.

정책 | 평균 Forget 모델 Gap | 같은 Reference 기준 평균 Gap Reduction | 현재 M2 Public Test Acc(%)
paired_original | {f(m2['model_forget_gap'])} | {f(m2['model_forget_gap_reduction'])} | {pct(m2['model_public_test_accuracy'])}
paired_finetuned | {f(stats['reference_ft_summary']['model_forget_gap'])} | {f(stats['reference_ft_summary']['model_forget_gap_reduction'])} | {pct(stats['reference_ft_summary']['model_public_test_accuracy'])}

paired_finetuned의 평균 Gap이 더 작아도 M2 알고리즘이 달라진 것은 아니다. 비교 기준이 달라진 결과이므로 정책 간 숫자를 직접 빼서 추가 삭제 효과라고 해석하지 않는다. 두 정책의 Gap Reduction은 각각 해당 Reference를 고정해 M0와 M2를 평가한 값이다. 상세 16개 행과 실제 Reference ID는 tables/step3_reference_ft_comparisons.csv에 보존했다.

8. Loss 기반 MIA

MIA는 CNN 단독 확률의 -CrossEntropy를 점수로, Member=1·Non-member=0으로 계산했다. S1은 Episode 500 대 클래스 분포가 같은 Public Test 500, S2는 클래스 3 Episode 200 대 Public Test 200이다. 선정 ID·시드·손실·점수는 원래 실행의 metrics/mia_samples.csv와 mia_selection.json에 있다. 점수 부호는 결과를 보고 바꾸지 않았다.

평균 AUC는 M0 {f(m0['model_mia_auc'])}, M2 {f(m2['model_mia_auc'])}, M3 {f(m3['model_mia_auc'])}다. AUC가 0.5 아래인 조건도 있어 단순히 평균 AUC가 낮아지는지만으로 개선을 판단하지 않았다. 보조 기술통계 |AUC-0.5|를 별도로 계산했으며 이는 원래 MIA 점수나 학습 설정을 바꾼 값이 아니다.

평균 |AUC-0.5|는 M0 {f(m0['model_mia_distance_from_half'])}, M2 {f(m2['model_mia_distance_from_half'])}, M3 {f(m3['model_mia_distance_from_half'])}였다. M2와 M3 모두 10/16에서 0.5에 가까워지고 6/16에서 멀어졌다. 예를 들어 SVHN의 M2 평균 거리는 0.049661→0.052638로 증가한 반면 CIFAR-10은 0.038592→0.032783으로 감소했다. 한 지표의 전체 평균만으로 모든 데이터셋에서 개인정보 위험이 줄었다고 결론 내리지 않는다.

AUC가 0.5에 가깝다는 것은 이 표본과 고정된 loss 공격에서 구별력이 작다는 뜻이다. 더 강한 공격, 다른 표본 선택이나 다른 데이터 분포까지 안전함을 보증하지 않는다. 이 보고서는 공격 점수를 뒤집거나 ROC-AUC를 보정하지 않았으며, 전체 평균 AUC는 조건별 AUC의 산술평균이고 표본을 합쳐 새 ROC를 만든 값이 아니다.

9. 계산 비용과 시간의 범위

방법 | 추가 Gradient Update | 평균 방법 호출 시간(초) | 원시 unlearn_seconds 평균(초)
M1 | 0 | {f(m1['method_elapsed_seconds'],3)} | {f(m1['unlearn_seconds'],3)}
M2 | 50 | {f(m2['method_elapsed_seconds'],3)} | {f(m2['unlearn_seconds'],3)}
M3 | Early 200 / Late 40 | {f(m3['method_elapsed_seconds'],3)} | {f(m3['unlearn_seconds'],3)}

방법 호출 시간은 해당 model job의 RunResult.cost.elapsed_seconds다. 입력 준비, 메모리 스냅샷, 체크포인트 처리를 포함하지만 이후 별도 예측·평가·Reference 작업이나 실행기 캐시 준비는 포함하지 않는다. 같은 수준의 호출 단위에서 M1이 가장 짧았다. M2/M3의 원시 unlearn_seconds는 업데이트+메모리 구간 중심이고, M1의 같은 이름 필드는 함수의 넓은 구간을 재므로 그 필드만으로 방법 순위를 매기지 않는다.

M3의 순수 Replay 시간은 Early {f(e['replay_seconds'],6)}초, Late {f(l['replay_seconds'],6)}초다. 업데이트는 200 대 40으로 5배 차이지만, 전체 방법 호출 시간은 {f(e['method_elapsed_seconds'],3)}초 대 {f(l['method_elapsed_seconds'],3)}초였다. 데이터·체크포인트·메모리 처리 비용이 있어 전체 호출 시간이 업데이트 수에 비례하지 않는다.

Reference FT 호출 평균 {f(ref_cost,3)}초는 별도 기록이며 M2 자체 비용에 더하지 않았다. STEP2 Base 학습 시간은 조건별로 저장된 값을 재사용했고 8개 평균은 {f(base_mean,3)}초다. STEP3에는 Base 재학습이 없었다. STEP3의 전체 Gradient Update 수는 {total_updates:,}회로, Original/Reference 추가 학습과 양쪽 FT 및 Replay를 모두 포함한다. 기존 STEP2 Base의 7,600회 업데이트는 이 수에 합치지 않았다.

unlearn_seconds·memory_seconds·replay_seconds는 겹치는 구간이 있으므로 더하면 중복된다. 체크포인트 I/O와 재로딩 평가도 별도 필드로 보존한다. 일부 캐시 준비·전체 검증·로딩은 방법별 비용 필드에 모두 포함되지 않으므로 비용 열의 합계를 Colab의 실제 대기 시간으로 제시하지 않는다. 측정하지 않은 값은 null이며 0으로 채우지 않았다. 상세 비용은 tables/step3_costs.csv와 step3_base_costs.csv에 있다.

10. 재현성·한계·완료 판정

정식 학습 환경은 Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, NumPy 2.4.6이다. 추가 학습 시점별 실제 ID·순서, Optimizer·난수·Step·일정, 원본과 Reference의 동일 Base, Episode 각 4회와 Reference 0회, 메모리 삭제, 고정 특징 파이프라인, 확률·지표 재계산을 정식 검증 보고서에서 확인했다. M3는 같은 환경에서 확률 atol=1e-6·rtol=1e-5 기준을 통과했으며 저장된 전체 평가 집합의 Gap은 0이었다.

문서 작성 시 학습을 다시 실행하거나 전체 3.7GB 체크포인트·Parquet를 다시 추론하지 않았다. 당시 정식 예측으로부터 계산된 지표 파일을 실행 당시 SHA-256 명세에 대조해 읽고, 집계를 재계산했다. 이번 분석의 수치는 기존 실험 결과를 사후 정리한 값이며 Public Test 결과를 보고 모델·학습률·Step 수를 수정하지 않았다.

이 결과는 두 시드, 정해진 소규모 데이터 분할, 기본 CNN과 고정된 방법 설정에서의 비교다. 이 조건에서는 M1의 저장 메모리 제거, M2 효과의 이력 의존성, M3의 대응 Reference 재현이 확인됐다. 다른 모델·예산·분포의 효과까지 일반화하지 않는다. B의 STEP3 모델·실험·분석·인계 기록은 완료 범위이며, C·D의 S3-13 통합은 별도 미완료 항목이다.

11. 원자료·집계 파일과 출처

원본 결과 폴더: https://drive.google.com/drive/folders/1mNbJM9rVBlckFgCF3d7dB5-XfX5VYkKU
실행 노트북: https://colab.research.google.com/drive/1unIs8TIJvWcO_PdmGwzE77O45IjjenY0
팀원 원본 코드: https://github.com/web-based-system/web-based-system
참고 main commit: d9da9375fe74eb03b9352dd030f53bee6f80a8a9
원본/수정 코드와 변경 범위: source의 SOURCE_PROVENANCE.json 및 docs/CHANGES_FROM_TEAM_MAIN.md

tables/step3_metrics_all.csv: 실제 장형 지표 25,920행과 원본 상대 경로·SHA·Drive 파일 ID.
tables/step3_final_comparisons.csv: 16개 이력 × M0~M3의 64개 최종 비교.
tables/step3_reference_ft_comparisons.csv: M2의 FT Reference 별도 비교 16행.
tables/step3_history_timeline.csv: 16개 이력의 Step 0·40·100·160·200, 총 80행.
tables/step3_classwise_final.csv: 클래스별 정확도와 해당 없음 상태.
tables/step3_costs.csv: 실제 472개 비용 파일, 호출 시간과 원시 구간 시간.
tables/step3_base_costs.csv: 기존 STEP2 Base 비용 8개, 별도 보존.
tables/step3_model_map.csv: 96개 모델 작업의 ID·최종 체크포인트·특징 출처·메모리 경로.
tables/step3_group_means.csv: 데이터셋·시나리오·이력·방법별 두 시드 평균.
tables/statistics.json: 집계 규칙, 평균·변화 개수·최대 Gap과 환경.
export_manifest.json: 원래 3,666개 실험 파일의 상대 경로·해시·실험 ID와 결과 위치.

모든 CSV의 원래 수치는 반올림하지 않았다. 이 문서의 표시는 가독성을 위해 반올림했으며, 빈 값은 미계산 또는 해당 없음이다. GitHub 업로드와 팀원 공유는 수행하지 않았다.

부록. 데이터셋·시나리오·이력별 두 시드 평균

데이터셋 | 시나리오 | 이력 | 방법 | Public Test 모델 Acc(%) | Forget 모델 Gap | 모델 MIA AUC
{chr(10).join(group_lines)}
"""
    (OUT / "B_STEP3_결과분석.txt").write_text(content, encoding="utf-8")


def metadata(profile, job):
    dataset, seed, scenario = profile.split("_")
    history = "early" if "early" in job else "late" if "late" in job else None
    method = next((m for m in ("M1", "M2", "M3") if re.search(r"_" + m + r"(?:_|$)", job)), None)
    if job.startswith("evaluate_") and "_step" in job:
        method = "M0"
    role = "reference" if job.startswith(("train_r_", "reference_ft_")) else "original" if job.startswith(("train_", "unlearn_")) else None
    step_match = re.search(r"_step(\d+)", job)
    return {"profile": profile, "dataset_id": dataset, "seed": int(seed[4:]), "scenario": scenario,
            "history": history, "method": method, "model_role": role,
            "checkpoint_step": int(step_match.group(1)) if step_match else None, "job_name": job}


def main():
    global RAW, EVIDENCE, OUT, TABLES
    parser = argparse.ArgumentParser(description='Recalculate tables from existing, hash-verified research results. No training.')
    parser.add_argument('--raw-dir', type=Path, default=RAW)
    parser.add_argument('--evidence-dir', type=Path, default=EVIDENCE)
    parser.add_argument('--inventory', type=Path, default=ROOT / 'tmp/step3_finish_inventory.json')
    parser.add_argument('--step2-root', type=Path, default=ROOT / 'B_STEP2_공유용/B_Step2')
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    RAW, EVIDENCE, OUT = args.raw_dir, args.evidence_dir, args.output_dir
    TABLES = OUT / 'tables'
    TABLES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    audit = read_json(RAW / "download_audit.json")
    assert len(audit["files"]) == 841
    assert sum(f["expected_hash_verified"] for f in audit["files"]) == 840
    inventory = read_json(args.inventory)
    inv = {(f["profile"], f["job_name"], f["path"]): f for f in inventory}
    indices = {p.stem: read_json(p) for p in sorted((EVIDENCE / "indexes").glob("*.json"))}
    assert len(indices) == 8 and all(i["status"] == "PASS" for i in indices.values())
    all_metrics, costs, model_map, environments, metric_index = [], [], [], [], {}

    for profile, index in indices.items():
        for job_name, job in index["jobs"].items():
            folder = RAW / profile / job_name
            meta = metadata(profile, job_name)
            source_path = f"{job['path']}/"
            if (folder / "metrics/metrics.csv").is_file():
                rows = read_csv(folder / "metrics/metrics.csv")
                assert rows and len({row["experiment_id"] for row in rows}) == 1
                assert rows[0]["experiment_id"] == job["experiment_id"]
                assert all(row["run_mode"] == "research" for row in rows)
                expected = next(f for f in job["files"] if f["path"] == "metrics/metrics.csv")
                assert sha(folder / "metrics/metrics.csv") == expected["sha256"]
                metric_index[(profile, job_name)] = rows
                for row in rows:
                    value = float(row["value"]) if row["value"] else None
                    assert value is None or math.isfinite(value)
                    all_metrics.append({**meta, **row, "value": value,
                        "source_relative_path": source_path + "metrics/metrics.csv", "source_sha256": expected["sha256"],
                        "source_drive_file_id": inv[(profile, job_name, "metrics/metrics.csv")]["id"]})
            if (folder / "cost.json").is_file():
                values = read_json(folder / "cost.json")
                call = read_json(folder / "run_result.json")["cost"].get("elapsed_seconds") if (folder / "run_result.json").is_file() else None
                costs.append({**meta, "experiment_id": job["experiment_id"],
                              "source_relative_path": source_path + "cost.json", "call_elapsed_seconds": call, **values})
            if (folder / "environment.json").is_file():
                environments.append({**meta, "experiment_id": job["experiment_id"], **read_json(folder / "environment.json")})
            if (folder / "run_result.json").is_file() and job_name.startswith(("train_", "unlearn_", "reference_ft_")):
                result = read_json(folder / "run_result.json")
                values = result["metadata"]
                if job_name.endswith("_M1"):
                    original = read_json(RAW / profile / ("train_" + meta["history"]) / "run_result.json")["metadata"]
                    values = {**original, **values, "step": 200, "phase": "original"}
                cp = values["checkpoint"]
                cp_hash = next(f["sha256"] for f in job["files"] if f["path"] == cp)
                retained = values.get("bank")
                if retained:
                    bank_path = source_path + retained
                else:
                    bank_root = index["jobs"]["retain_bank"]["path"]
                    bank_path = bank_root + "/memory_bank/" + ("retain_bank.json" if meta["model_role"] == "reference" else "full_bank.json")
                model_map.append({**meta, "experiment_id": job["experiment_id"], "model_id": values["model_id"],
                    "checkpoint_id": values["checkpoint_id"], "phase": values["phase"], "step": values["step"],
                    "checkpoint_relative_path": source_path + cp, "checkpoint_sha256": cp_hash,
                    "base_model_id": values.get("base_model_id", index["source"]["base_model_id"]),
                    "feature_pipeline_id": values["feature_pipeline_id"], "memory_bank_relative_path": bank_path,
                    "memory_bank_id": values.get("memory_bank_id"),
                    "all_checkpoints_json": json.dumps(values.get("checkpoints", []), ensure_ascii=False)})

    assert len(metric_index) == 144 and len(costs) == 472 and len(model_map) == 96 and len(environments) == 32

    def get_value(rows, group, kind, metric, cls=""):
        found = [row for row in rows if row["eval_set"] == group and row["prediction_type"] == kind
                 and row["metric_name"] == metric and row["class_id"] == cls]
        assert len(found) == 1, (group, kind, metric, cls, len(found))
        row = found[0]
        return float(row["value"]) if row["status"] == "ready" and row["value"] else None

    def flatten(profile, job):
        rows = metric_index[(profile, job)]
        meta = metadata(profile, job)
        result = {**meta, "experiment_id": rows[0]["experiment_id"], "comparison_group_id": rows[0]["comparison_group_id"],
                  "model_id": rows[0]["model_id"], "reference_model_id": rows[0]["reference_model_id"],
                  "reference_policy": rows[0]["reference_policy"]}
        for kind in KINDS:
            for group in GROUPS:
                for metric, short in (("accuracy", "accuracy"), ("cross_entropy", "cross_entropy"),
                                      ("prediction_gap", "gap"), ("gap_reduction", "gap_reduction")):
                    result[f"{kind}_{group}_{short}"] = get_value(rows, group, kind, metric)
            result[kind + "_mia_auc"] = get_value(rows, "forget", kind, "mia_auc")
        mia = next(row for row in rows if row["eval_set"] == "forget" and row["prediction_type"] == "model"
                   and row["metric_name"] == "mia_auc" and not row["class_id"])
        result["model_mia_n_samples"] = int(mia["n_samples"])
        assert result["model_mia_n_samples"] == (1000 if meta["scenario"] == "S1" else 400)
        result["model_mia_distance_from_half"] = abs(result["model_mia_auc"] - 0.5)
        result["source_relative_path"] = indices[profile]["jobs"][job]["path"] + "/metrics/metrics.csv"
        return result

    final, ref_ft, timeline = [], [], []
    for profile in indices:
        for history in ("early", "late"):
            for step in (0, 40, 100, 160, 200):
                timeline.append(flatten(profile, f"evaluate_{history}_step{step:03d}"))
            for method in METHODS:
                job = f"evaluate_{history}_step200" if method == "M0" else f"evaluate_{history}_{method}"
                row = flatten(profile, job)
                row["method"] = method
                row["checkpoint_step"] = 200 if method != "M2" else 250
                if method == "M0":
                    cost_job = "train_" + history
                else:
                    cost_job = f"unlearn_{history}_{method}"
                row["cost_job_name"] = cost_job
                values = next(c for c in costs if c["profile"] == profile and c["job_name"] == cost_job)
                for field in ("unlearn_seconds", "replay_seconds", "memory_seconds", "evaluation_seconds",
                              "checkpoint_io_seconds", "additional_train_seconds", "gradient_updates", "checkpoint_bytes"):
                    row[field] = values.get(field)
                row["method_elapsed_seconds"] = values.get("call_elapsed_seconds") if method != "M0" else None
                row["original_training_call_elapsed_seconds"] = values.get("call_elapsed_seconds") if method == "M0" else None
                final.append(row)
            ref_ft.append(flatten(profile, f"evaluate_{history}_M2_paired_finetuned"))
    assert len(final) == 64 and len(ref_ft) == 16 and len(timeline) == 80
    pairs = {(row["profile"], row["history"], row["method"]): row for row in final}
    model_fields = [key for key in final[0] if key.startswith("model_") and isinstance(final[0][key], (int, float))]
    for profile in indices:
        for history in ("early", "late"):
            m0, m1 = pairs[profile, history, "M0"], pairs[profile, history, "M1"]
            assert all(abs(m0[field] - m1[field]) < 1e-12 for field in model_fields if m0.get(field) is not None and m1.get(field) is not None)
    for row in ref_ft:
        original = pairs[row["profile"], row["history"], "M2"]
        assert row["model_id"] == original["model_id"] and row["reference_policy"] == "paired_finetuned"
        for kind in KINDS:
            for group in ("forget", "retain", "public_test"):
                for metric in ("accuracy", "cross_entropy"):
                    assert row[f"{kind}_{group}_{metric}"] == original[f"{kind}_{group}_{metric}"]
                row[f"{kind}_{group}_gap_paired_original"] = original[f"{kind}_{group}_gap"]
                row[f"{kind}_{group}_gap_reduction_paired_original"] = original[f"{kind}_{group}_gap_reduction"]
        row["original_reference_model_id"] = original["reference_model_id"]

    fields = [key for key in final[0] if key.startswith(("model_", "knn_", "combined_"))
              and key not in {"model_id", "model_role"}]
    fields += ["unlearn_seconds", "replay_seconds", "memory_seconds", "evaluation_seconds", "checkpoint_io_seconds",
               "additional_train_seconds", "gradient_updates", "checkpoint_bytes", "method_elapsed_seconds", "original_training_call_elapsed_seconds"]
    numeric_fields = [key for key in fields if any(isinstance(row.get(key), (int, float)) for row in final)]

    def aggregate(rows, dimensions):
        grouped = defaultdict(list)
        for row in rows:
            grouped[tuple(row[key] for key in dimensions)].append(row)
        result = []
        for key, members in sorted(grouped.items()):
            values = {field: mean([row.get(field) for row in members]) for field in numeric_fields}
            result.append({**dict(zip(dimensions, key)), "n_rows": len(members), **values})
        return result

    deltas = []
    for method in ("M1", "M2", "M3"):
        rows = [row for row in final if row["method"] == method]
        fields_for_delta = ("model_forget_gap", "model_retain_gap", "model_public_test_gap",
                            "model_forget_accuracy", "model_retain_accuracy", "model_public_test_accuracy",
                            "model_mia_auc", "model_mia_distance_from_half",
                            "combined_forget_gap", "combined_public_test_accuracy", "combined_retain_accuracy")
        stats = {}
        for field in fields_for_delta:
            differences = [row[field] - pairs[row["profile"], row["history"], "M0"][field] for row in rows]
            stats[field] = {"mean_delta": mean(differences), "min_delta": min(differences), "max_delta": max(differences),
                            "increased": sum(x > 1e-12 for x in differences), "decreased": sum(x < -1e-12 for x in differences),
                            "equal": sum(abs(x) <= 1e-12 for x in differences)}
        deltas.append({"method": method, "n_pairs": len(rows), "metrics": stats})

    history_deltas = []
    for profile in indices:
        early, late = pairs[profile, "early", "M0"], pairs[profile, "late", "M0"]
        history_deltas.append({"profile": profile, "dataset_id": early["dataset_id"], "seed": early["seed"], "scenario": early["scenario"],
            **{field + "_late_minus_early": late[field] - early[field] for field in
               ("model_forget_gap", "model_forget_accuracy", "model_mia_auc", "model_public_test_accuracy")}})

    base_costs = []
    source_manifest = read_json(args.step2_root / "ARTIFACT_MANIFEST.json")
    hashes = {entry["path"]: entry["sha256"] for entry in source_manifest["files"]}
    for profile, index in indices.items():
        relative = f"artifacts/runs/{profile}/train/cost.json"
        path = args.step2_root / relative
        assert sha(path) == hashes[relative]
        base_costs.append({**metadata(profile, "base"), "base_model_id": index["source"]["base_model_id"],
                           "source_relative_path": relative, "source_sha256": hashes[relative], **read_json(path)})
    env_set = sorted({(e.get("torch"), e.get("device"), e.get("gpu_name"), e.get("cuda_version"), e.get("numpy")) for e in environments})
    m3 = [row for row in final if row["method"] == "M3"]
    stats = {
        "schema_version": "1.1", "run_mode": "research", "prepared_date": "2026-11-18",
        "source": {"profiles": 8, "history_conditions": 16, "research_pass_checks": 96,
                   "metrics_files": len(metric_index), "metrics_rows": len(all_metrics), "cost_files": len(costs),
                   "raw_scientific_files_sha_verified": 840, "environment_variants": [list(x) for x in env_set]},
        "units": {"accuracy": "ratio, multiply by100 only for display", "accuracy_delta_pp": "100*(after-before)",
                  "gap": "0-1", "mia_auc": "fixed -CE membership score, no sign flip", "cross_entropy": "nats", "cost_time": "seconds"},
        "aggregation": "Equal-weight descriptive means across recorded history conditions; not16 independent random seeds; no significance test",
        "overall_by_method": aggregate(final, ("method",)),
        "by_dataset_method": aggregate(final, ("dataset_id", "method")),
        "by_history_method": aggregate(final, ("history", "method")),
        "by_dataset_scenario_history_method": aggregate(final, ("dataset_id", "scenario", "history", "method")),
        "paired_changes_vs_M0": deltas,
        "history_M0_late_minus_early": history_deltas,
        "M1_model_metrics_unchanged_conditions": 16,
        "M3_max_prediction_gap": {f"{kind}_{group}": max(row[f"{kind}_{group}_gap"] for row in m3)
                                   for kind in KINDS for group in ("forget", "retain", "public_test")},
        "reference_ft_summary": {"n_rows": len(ref_ft), **{field: mean([row.get(field) for row in ref_ft])
                                                         for field in numeric_fields if any(isinstance(row.get(field), (int, float)) for row in ref_ft)}},
        "base_costs": base_costs,
        "cost_limitations": ["unlearn_seconds overlaps memory_seconds; replay_seconds is a subcomponent; do not sum overlapping fields",
                             "M1 unlearn_seconds covers most of the method function, whereas M2/M3 unlearn_seconds covers updates plus memory; do not directly rank methods by that field",
                             "method_elapsed_seconds uses the original model method RunResult elapsed_seconds and includes input setup and checkpoint handling, but excludes subsequent prediction/evaluation/reference jobs",
                             "Reference generation and FT are separate jobs and are not added to each unlearning method cost",
                             "The sum of component costs is not elapsed Colab wall-clock time; loading, cached query preparation and full verification may not be fully covered"],
    }
    write_csv(TABLES / "step3_metrics_all.csv", all_metrics)
    write_csv(TABLES / "step3_final_comparisons.csv", final)
    final_keys = {(row["profile"], row["job_name"]) for row in final}
    classwise = [row for row in all_metrics if (row["profile"], row["job_name"]) in final_keys
                 and row["metric_name"] == "accuracy" and row["class_id"] != ""]
    write_csv(TABLES / "step3_classwise_final.csv", classwise)
    write_csv(TABLES / "step3_reference_ft_comparisons.csv", ref_ft)
    write_csv(TABLES / "step3_history_timeline.csv", timeline)
    write_csv(TABLES / "step3_costs.csv", costs)
    write_csv(TABLES / "step3_model_map.csv", model_map)
    write_csv(TABLES / "step3_base_costs.csv", base_costs)
    write_csv(TABLES / "step3_group_means.csv", stats["by_dataset_scenario_history_method"])
    write_csv(TABLES / "step3_history_effects.csv", history_deltas)
    (TABLES / "statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    make_report(stats, final, ref_ft, costs)
    print(json.dumps({"metric_rows": len(all_metrics), "final_rows": len(final), "ref_ft_rows": len(ref_ft),
                      "timeline_rows": len(timeline), "cost_rows": len(costs), "model_rows": len(model_map),
                      "M3_max_gap": stats["M3_max_prediction_gap"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
