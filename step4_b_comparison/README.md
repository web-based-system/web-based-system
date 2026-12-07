# STEP4 B 모델 개선 비교

이 폴더에는 B1 기본 CNN과 B2 후보 다섯 개를 비교한 로컬 연구 실행이 들어 있다. 기존 `B_Step4`와 `step4_results`는 처음 실행한 B0~B3의 근거 자료다.

## 실행 기준

- 데이터셋은 CIFAR-10과 SVHN, 시드는 21과 42, 삭제 시나리오는 S1과 S2다. 각 조합에서 같은 분할·삭제 요청·학습 배치를 사용한다.
- 기존 B1과 기존 B2의 weight decay 0.0001 결과는 파일 해시를 확인해서 재사용한다. 채널 확대, 학습률 조정, 증강, 학습 중단은 각기 B1 설정에서 출발한다. 후보별 정확한 설정은 `results/protocol.json`에 있다.
- 대표 조건인 CIFAR-10·21·S1의 선택 체크포인트에서 Validation 정확도가 가장 높은 후보를 고른다. 동률이면 Validation Loss 순이다. `results/validation_selection.json`은 Public Test 정식 평가 전 고정한 기록이다.
- 모든 새 후보에서 Early, Late, R_early, R_late를 생성하고 M0~M3와 두 M2 Reference 정책을 평가한다. 각 조건의 `formal/<후보>/indexes/*.json`이 실제 작업 ID, 샘플별 예측, 체크포인트 및 검증 기록을 연결한다.

## 재실행

상위 작업 폴더에서 기존 STEP4 CUDA 가상환경, `B_Step2`, `raw`, `step4_results`를 사용한다. 실행 중 끊긴 경우 같은 환경과 코드로 같은 명령을 다시 실행하면 완료된 작업은 해시를 대조하여 이어간다.

```powershell
.\.venv\Scripts\python.exe -u .\step4_b_comparison\run.py
.\.venv\Scripts\python.exe .\step4_b_comparison\collect.py
```

전체 완료 상태는 `results/formal_completion.json`, 시간순 진행 기록은 `results/events.log`와 `execution.log`에 남는다. 표 A, B, B-2, C 및 학습 곡선은 `report`에 있다. 해당 그룹의 M0~M3 공통 비교는 `paired_original`, 같은 FT를 받은 Reference와의 M2 보조 비교는 `paired_finetuned`를 쓴다.

결합 MIA는 팀 기본 CNN MIA와 같은 표본 및 점수 정의를 결합 예측에 적용한 보조값이다. 표 B 비용은 실제 삭제 작업을 기준으로 기록하고, 표 B-2는 같은 실험 묶음에서 발생한 추가 학습·메모리 처리·예측·평가·체크포인트 비용을 집계한다.

## 두 항목 조합 실험

대표 조건의 단일 실험 학습·검증 기록을 바탕으로 채널 확대와 가중치 감쇠, 채널 확대와 데이터 증강을 각각 결합한다. 기존 8개 데이터 조건과 기본 M2를 사용한다. 조합별 설정과 근거는 `results/pairs/protocol.json`, 정식 평가 전에 확정한 Validation 순위는 `results/pairs/validation_selection.json`에 있다.

프로젝트 CUDA Python으로 `step4_b_comparison/run_pairs.py`를 실행하고, 모든 조건이 완료되면 `step4_b_comparison/collect.py --pairs`로 원래 표에 조합 기록을 추가한 데이터를 `report/pairs`에 만든다. 기존 엑셀 양식은 번들 Node의 `reporting/build_workbook.mjs --pairs`로 생성한다. 번들 Python의 `reporting/verify_outputs.py --install-pairs`는 기존 기록, 새 행, 요약 수식을 대조한 뒤 엑셀을 교체한다. 다섯 단일 항목을 설명하는 기존 PDF의 자료는 `report`에 있다.
