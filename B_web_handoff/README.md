# B 담당 모델·Unlearning 자료

웹에서 같은 실험을 조회하려면 데이터셋, 시드, 삭제 요청, Early/Late가 모두 같은 `case_id`를 사용한다. 예를 들어 `cifar10_seed21_S1_early`는 CIFAR-10·시드 21·클래스별 균등 삭제·Early 이력이다. 이미지의 확정 조합은 채널 확대·가중치 감쇠를 적용한 B2와 학습 이력에 따라 미세조정하는 M4 v2다. Aegis 2.0 텍스트에는 M2를 사용했다.

| 화면 | 먼저 열 파일 | 해당 Release 자산 |
|---|---|---|
| V1 데이터·삭제 요청 | [프로필별 삭제 대상과 ID](V1_삭제요청/deletion_samples.csv) | 기존 STEP 2 데이터와 연결 |
| V2 학습 이력 | [실행 입력](V2_학습이력/run_inputs.csv) · [5개 스텝 체크포인트](V2_학습이력/checkpoints.csv) | `V2_B2_history_데이터셋_seed시드_요청.zip` 8개 중 해당 조건 |
| V3 방법 비교 | [M0~M4 지표와 시간](V3_방법비교/M0_M4_metrics.csv) · [ROC 파일](V3_방법비교/roc_files.csv) | `V3_MIA_ROC.zip` |
| V4 개별 이미지 | [이미지별 예측 96개 파일](V4_개별이미지/prediction_files.csv) | `V4_image_predictions.zip` |
| V5 모델 개선 | [실험 기록과 엑셀 6개](../B_reports/README.md) · [확정 모델 16개](V5_모델개선/final_models.csv) | `V5_M4v2_models.zip` |
| V6 최종 평가 | [최종 이미지·텍스트 예측 색인](V6_Holdout/holdout_files.csv) · [Holdout 실험 결과](../B_reports/step5/STEP5_02_Holdout_실험결과.xlsx) | `V6_image_M4v2_holdout.zip` · `V6_Aegis_M2_and_first_holdout.zip` |

[Release 자산 목록](release_assets.csv)에 ZIP별 용량과 SHA-256이 있다. [ZIP 내부 파일 목록](release_files.csv)에서 각 파일의 경로와 해시를 찾을 수 있다. 파일을 프로그램에서 읽을 때는 각 화면 색인의 `archive`와 ZIP 내부 경로를 사용한다. 기존 연구 기록의 `path`는 당시 작업 폴더를 기준으로 한다.

M4 함수와 검증 이미지 분할 파일은 팀 저장소의 `backend/`에 함께 둔다. 앱의 실행·저장 연결은 백엔드 담당자가 맡는다. 순수 모델 함수의 입력 및 출력 예시는 `V5_M4v2_models.zip` 안의 `B_M4v2_인계.md`에 있다. [확인한 M4 소스](https://github.com/web-based-system/web-based-system/tree/b0c945dbdbfd5e5b4f82c449e15633f4eb4cf94f/backend) · [팀 저장소 Releases](https://github.com/web-based-system/web-based-system/releases)

검증에는 패키지에 넣은 삭제 전 체크포인트, 실제 배치 일정, 최종 가중치를 사용했다. 16조건 모두 최종 가중치와 조건별 채점용 검증 이미지 1,000장의 예측이 원 실험 기록과 같았다. [조건별 재실행 검증](V5_모델개선/packaged_replay_verification.csv)
