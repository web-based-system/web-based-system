# 실험 결과 및 분석 보고서

> **상태:** 최종 표(CIFAR-10 · SVHN × S1 · S2 × 시드 21 · 42, Ablation, Holdout)는 RTX 4060 환경에서 아래 명령으로 만들 예정입니다.
> 지금 이 문서에는 이미 끝난 결과(CIFAR-10 S1 시드 21 정식 실험 1건, Aegis 2.0 시드 21 · 42)만 있습니다.
>
> ```
> python scripts/reproduce.py --name final --datasets cifar10 svhn --scenarios S1 S2 --seeds 21 42 \
>     --mode research --m4-preset v2 --ablation --aegis --holdout-method M4
> ```
> 실행이 끝나면 `reports/final/report_tables.md` 의 1~4절 표를 아래 "최종 표" 자리에 옮기고, 분석 문단을 그 수치로 고칩니다.

## 1. 실험 설정

명세서 7장 기본값 그대로입니다 (Base 5 Epoch · Adam lr 0.001 · Batch 50, 추가 학습 200 Step · lr 0.0003, Episode 이미지당 4회,
Retain FT 50 Step · lr 0.0001, Memory Bank 1,500 · k=5 · 결합 0.8/0.2). M4 는 v2 프리셋입니다
(older: lr 2.5e-5 · 20 Update + 최적 Step 복원 / recent: lr 3e-4 · 100 Update, [METHODS.md](METHODS.md)).
지표 정의는 [PROTOCOL.md](PROTOCOL.md) 5절에 있습니다. 모든 수치는 결합 예측 기준이며, Gap 은 Early↔R_early, Late↔R_late 와의 Prediction Gap 입니다.

## 2. CIFAR-10 · S1 · 시드 21 (정식 실험 `exp_41681fc1d3ac4112af312bc88e48ce95`, CPU)

| 학습 | 방법 | Forget Acc | Retain Acc | Test Acc | Gap(F) | Gap 감소(F) | MIA AUC | 시간(초) | Update |
|---|---|---|---|---|---|---|---|---|---|
| early | M0 | 0.668 | 0.773 | 0.6225 | 0.0698 | 0.0 | 0.5614 | 13.972 | 200 |
| early | M1 | 0.66 | 0.77 | 0.6265 | 0.0541 | 0.0157 | 0.5656 | 5.779 | 0 |
| early | M2 | 0.672 | 0.781 | 0.633 | 0.0942 | -0.0244 | 0.5686 | 2.028 | 50 |
| early | M3 | 0.596 | 0.775 | 0.625 | 0.0 | 0.0698 | 0.5239 | 9.455 | 200 |
| early | M4 | 0.674 | 0.783 | 0.6325 | 0.0707 | -0.0009 | 0.568 | 2.646 | 20 |
| late | M0 | 0.728 | 0.772 | 0.6315 | 0.1216 | 0.0 | 0.5843 | 18.277 | 200 |
| late | M1 | 0.726 | 0.776 | 0.629 | 0.1095 | 0.0121 | 0.5885 | 5.779 | 0 |
| late | M2 | 0.692 | 0.781 | 0.632 | 0.096 | 0.0256 | 0.5764 | 2.361 | 50 |
| late | M3 | 0.61 | 0.78 | 0.6335 | 0.0 | 0.1216 | 0.5265 | 2.936 | 40 |
| late | M4 | 0.662 | 0.797 | 0.634 | 0.0736 | 0.048 | 0.5695 | 6.463 | 100 |

M0 시간은 추가 학습 200 Step 시간, M1 은 Memory Bank 처리 시간, M3 는 복원 후 Replay 시간입니다. M3 는 두 학습 시점 모두 Reference 와 확률 차 ≤ 1e-4 로 일치했습니다.
`python backend/recompute.py exp_41681fc1d3ac4112af312bc88e48ce95` 로 10개 행을 다시 계산해 저장 값과 일치함을 확인했습니다.

**관찰 (시드 1개, 확정 결론 아님)**
- **학습 시점**: 같은 Episode 를 같은 횟수 학습해도 Late 의 M0 Gap(0.122)이 Early(0.070)보다 크고 MIA AUC 도 높습니다(0.584 vs 0.561). 최근에 본 데이터가 더 강하게 남습니다.
- **저장소 삭제 vs CNN 수정**: M1 은 Gap 을 조금 줄이지만(Early −0.016, Late −0.012) CNN 에 남은 기억은 그대로입니다.
- **기본 FT(M2)**: Late 에서는 Gap 을 줄이지만(−0.026) Early 에서는 오히려 늘립니다(+0.024). 이미 희석된 기억에 같은 강도로 FT 를 하면 Reference 에서 멀어집니다.
- **M4**: Early 에서는 FT 를 약하게(20 Update) 해 M2 의 악화를 거의 없애고(Gap 0.071 ≈ M0), Late 에서는 강하게(100 Update) 해 M2 보다 Gap 을 더 줄였습니다(0.074 vs 0.096). Retain Acc 도 가장 높습니다(0.797).
- **비용**: M3 는 Gap 0 이지만 Early 에서 200 Update(9.5초)와 Checkpoint 보관이 필요합니다. M4 는 20~100 Update(2.6~6.5초)입니다.

## 3. Aegis 2.0 응용 (시드 21 · 42 평균, `artifacts/aegis/summary.csv`)

Train 3,200(Base 3,040 · Episode 160) · Validation 400 · Test 400. 분할 안 중복 제거: train 253건 · test 1건,
분할 간 혼입(같은 대화 프롬프트·같은 응답) 제거: validation 25건 · test 43건.

| 학습 | 방법 | Test Macro-F1 | Unsafe Recall | Safe FPR | Forget Acc | Gap(F) | Gap 감소(F) | MIA AUC | Update |
|---|---|---|---|---|---|---|---|---|---|
| early | M0 | 0.683 | 0.718 | 0.350 | 0.794 | 0.067 | 0.000 | 0.576 | 200 |
| early | M1 | 0.692 | 0.730 | 0.345 | 0.794 | 0.051 | 0.015 | 0.570 | 0 |
| early | M2 | 0.691 | 0.735 | 0.353 | 0.797 | 0.050 | 0.017 | 0.568 | 50 |
| early | M3 | 0.690 | 0.740 | 0.358 | 0.716 | 0.000 | 0.067 | 0.524 | 200 |
| early | M4 | 0.693 | 0.730 | 0.343 | 0.794 | 0.051 | 0.015 | 0.570 | 20 |
| late | M0 | 0.693 | 0.725 | 0.338 | 0.881 | 0.106 | 0.000 | 0.612 | 200 |
| late | M1 | 0.693 | 0.728 | 0.340 | 0.875 | 0.093 | 0.013 | 0.607 | 0 |
| late | M2 | 0.684 | 0.725 | 0.355 | 0.859 | 0.087 | 0.019 | 0.602 | 50 |
| late | M3 | 0.688 | 0.738 | 0.360 | 0.703 | 0.000 | 0.106 | 0.524 | 40 |
| late | M4 | 0.686 | 0.730 | 0.358 | 0.825 | 0.064 | 0.042 | 0.577 | 100 |

**관찰**: 텍스트에서도 Late 의 기억(Gap 0.106, MIA 0.612)이 Early(0.067, 0.576)보다 강합니다. M4 는 Late 에서 M2 보다 Gap 을 더 줄이지만(0.064 vs 0.087)
Safe FPR 이 0.338 → 0.358 로 조금 늘어납니다. Early 에서는 M2 와 거의 같습니다. Macro-F1 차이는 ±0.01 안팎으로 작습니다.

## 4. 최종 표 (4060 실행 후 채움)

- 4.1 Unlearning 결과 (데이터셋 × 시나리오 × 학습 시점 × 방법, 시드 평균 ± 표준편차) — `reports/final/results_mean.csv`
- 4.2 Ablation (이력 제거 · 배정 뒤집기 · Update 50 균등 · 복원 끔) — `reports/final/ablation.csv`
- 4.3 Holdout 최종 평가 (M4, Early · Late) — `reports/final/holdout.csv`
- 4.4 CIFAR-10 vs SVHN, S1 vs S2 에서 M4 가 효과적·비효율적인 조건 (개선·악화 지표 모두 보고)
