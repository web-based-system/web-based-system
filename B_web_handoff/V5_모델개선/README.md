# V5 · 모델 개선과 Ablation

STEP 4는 [B 모델 실험](../../B_reports/step4/B_STEP4_B_전체실험기록.xlsx), [가중치 감쇠 고정 비교](../../B_reports/step4/B_STEP4_B_가중치감쇠_고정_4조합_비교.xlsx), [미세조정 단일 항목](../../B_reports/step4/B_STEP4_C_미세조정_5항목_실험기록.xlsx), [학습률과 스텝 수 조합](../../B_reports/step4/B_STEP4_C_학습률_스텝수_조합비교.xlsx)에서 볼 수 있다. B2는 채널 64·128과 Base 가중치 감쇠 0.0001을 사용한다. STEP 4 B3의 Validation 선정값은 같은 B2에서 미세조정 학습률 0.0001과 100스텝이다.

STEP 5 최종 방법은 `M4_20on_100off`다. 마지막 노출이 100스텝 이내이면 학습률 0.000025로 20스텝을 실행하고 10·20스텝 중 점검 손실이 작은 모델을 고른다. 마지막 노출이 100스텝을 넘으면 학습률 0.0003으로 100스텝을 실행한다. [비교 엑셀](../../B_reports/step5/STEP5_01_M4_비교결과.xlsx) · [실행별 설정](../../B_reports/step5/followup/method_config.json) · [Ablation·동일 계산 예산 비교](../../B_reports/step5/followup/ablation_results.csv)

[확정 가중치표](final_models.csv)에는 `V5_M4v2_models.zip` 안의 추론용 모델 16개와 해시가 있다. `research_checkpoint_sha256`은 V6에서 고정한 원 실험 파일, `sha256`은 팀 CNN 로더에 맞춰 저장한 추론용 파일의 해시다. [묶음 재실행 검증](packaged_replay_verification.csv)에서 조건별 결과를 대조할 수 있다. Aegis 2.0은 텍스트 M2 실험이다. [Aegis·Holdout 인계](../V6_Holdout/README.md)
