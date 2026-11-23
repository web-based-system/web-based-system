# A Step3 최신 브랜치 호환 검증 기록

검토일은2026-11-15다. KIMJUNHYUK의 마지막 공개 Step2 `bf6ebda`와 이미 로컬에 있던 미커밋 Step3를 보존해 격리 복사본에서 수정했다. 검토 중 새 `B-STEP2@dac2b0b`와 `b-step2-v1.0` 태그를 받아 범위를 갱신했다. **commit·push는 수행하지 않았다.** 새 clone에는 이 문서에 적힌 raw·모델·대용량 결과·검토 환경이 포함되지 않는다.

## 최종 결과와 증거 범위

| 검사 | 결과 | 의미와 한계 |
|---|---|---|
| A 전체 단위·CLI 테스트 | **204 PASS**, 실패/오류/skip0 | 기존 Step2 114개와 최초 Step3 53개를 포함. 이전 검사 수를 별도 합산하지 않음 |
| 최신 main + 최종 A 격리 통합 | **204 PASS**, 웹5경로HTTP200, A6모듈import | main backend4개·Step1원본6개 SHA 불변. 실제 학습/브라우저 전체 시연 아님 |
| 원격15브랜치 기본 구동 | **13 PASS**, aran/LSY 실패 | 준비된 검토 의존성 환경의 컴파일·시작·HTTP/API·실제CSV/이미지 읽기. 새 PC의 requirements만으로 설치됨을 보장하지 않음 |
| 원격15개 전체 텍스트 병합 | **105쌍 중81 clean /24 conflict** | merge-tree만 사용. 실제 브랜치·index 병합 없음. 텍스트 clean은 런타임 호환 보장이 아님 |
| 팀 NumPy 일정·5열 로그 | 실제 준비8조건 모두 일치 | CIFAR-10/SVHN × seed21/42 × S1/S2, 실제 backend 함수의 각 배치와4조건40,000행 로그 대조 |
| 기존 A 일정 회귀 | 8조건 바이트 불변 | 기본 a_python_v1을 NumPy 방식으로 바꾸지 않음 |
| 실제 main90키 NPZ writer | 변환·부분 평가 PASS | 원본 함수에서 학습/예측 계산을 작은 합성 값으로 대체한 형식 검사. 실제 학습 결과 아님 |
| 실제 CIFAR 전체 추론 CLI | export→MIA→evaluate PASS | Forget500+Retain9500+Validation2000+Public Test2000. **학습하지 않은 mock CNN**이며 성능 검증 아님 |
| B-STEP2 실제 클래스·체크포인트 | import·안전 추출·출력 일치 PASS | 실제 BaseCNN과 B RNG 형식으로 만든 untrained 체크포인트. Colab 학습 파일 재검증 아님 |
| B 검색 규칙 | 자기 제외·동률·영벡터3사례 일치 | 실제 B NeighborIndex와 A 공통 거리 규격 대조 |
| B Parquet writer→A reader/evaluate | 3파일×14행 손실 없음, 평가 PASS | 실제 pyarrow26.0.1을 사용한 mock 확률. 단순 확장자 위장 파일이 아님 |

전체 코호트 추론은 main의 실제 `history.save_checkpoint`가 쓴 NumPy RNG 포함 파일을 `weights_only=True` 경로로 읽었다. 각 분류 상태와 별개의 고정 Base CNN으로 query 특징을 추출하고 source/preparation/bank/checkpoint 해시가 변하지 않은 것을 확인했다. 저장된 step200은 이 형식 검사의 선언 metadata이며 실제200회 업데이트를 수행했다는 뜻이 아니다.

## 수정한 호환 경계

1. 기존 A의 목적별 Python RNG 일정과 팀의 단일 NumPy RNG 일정을 명시적으로 구분한다. source ID 별칭·NPZ retain→FT·r_early/r_late 이름을 준비 매핑으로 검사한다.
2. 팀 노출 CSV의5열과4조건을 모두 대조한다. 현재 main은 학습 전에 이 로그를 계획에서 쓰므로 training_execution_provenance_verified는false다.
3. 팀 저장 NPZ의 Retain1000은 지표에 retain_bank로 표시한다. 전체9500 평가를 우회하거나 없는Validation을 채우지 않는다. 반올림된 API 지표 대신 원시 확률을 재계산한다.
4. M2의 paired_original/paired_finetuned를 분리하고 같은 Reference에 대한 before/after Gap을 뺀다. A의 고정 MIA 명단·기본model 확률이 팀 화면의 기본 결합 확률/자체 표본과 다를 수 있음을 기록한다.
5. 체크포인트는 weights_only=True로만 읽는다. 명시적 history 프로필의 NumPy 타입을 제한하고 알 수 없는 global/NaN/누락 상태를 거부한다. 모델·Optimizer·난수 복원은 수행하지 않는다.
6. 교차 검토에서 찾은 Early/Late 혼입을 수정했다. rich 파일의 after, FT Reference, 추가 Reference도 각각 history/r_history와 대조하며 반대 이력3사례는 실패하고 올바른Late FT는 통과한다.
7. B 독립 모듈의 model_state_dict/BaseCNN/공통 JSON bank 경로를 추가했다. NPZ/SpecCNN의 기존 기본값을 유지하고 B Step2 결과를 Step3 학습 결과로 바꾸어 설명하지 않는다.

## 알려진 브랜치 문제

- aran: datasets/deletions/splits 등의 누락 import로 앱을 시작하지 못한다.
- LSY: requirements에 Flask-SQLAlchemy가 없으며 신규 DB 테이블 초기화가 없어 split 생성이500으로 실패한다. 읽기 어댑터가 이 서버 결함을 고치지는 않는다.
- main/jinu/aran 계열의 옛 재현성 스크립트에는 str/Path 결합 오류가 남아 있다. KIM의 기존 Step2 보완은 보존했다.
- 웹 main의 M1 bank 저장 후 실패/재시도 문제와 M2/M3 가중치 미저장은 B/C 서버의 별도 수정 사항이다. 이번에는 다른 브랜치를 수정하지 않았다.
- 원격 KIM과 main의 직접 텍스트 병합은 frontend/README.md에서 add/add 충돌이 난다. 이번 로컬 문서는 기존 Step1 본문을 보존하고 main 설명을 별도 파일로 연결했다. 원격 병합 충돌이 자동 해결되었다는 뜻은 아니다.

## 실행 환경과 재현

Windows의 기존 Python3.14.6·torch/torchvision 환경을 사용했다. Flask 계열과 scikit-learn 전이 의존성, pyarrow26.0.1은 **검토 전용 폴더**에 설치/참조했다. 사용자 프로젝트 가상환경과 requirements를 이 설치로 변경하지 않았다. pyarrow는 canonical Parquet를 직접 읽을 PC에 별도 설치해야 한다.

```powershell
& $pythonExe -B -X utf8 -m unittest discover -s tests -v
& $pythonExe scripts/a_step3.py --help
```

공개 실행 명령과 필요한 파일은 [Step3 연결 절차](A_STEP3_BRANCH_COMPATIBILITY.md), 브랜치별 실행법·정확한 SHA는 [브랜치 README](branches/README.md), 충돌 전체 표는 [105조합 표](branches/MERGE_MATRIX.md)를 따른다. 2026-11-14의167개 기록은 [최초 Step3 검증](A_STEP3_VALIDATION.md)에 보존했다.

작성자 PC의 검토 디렉터리는 `C:\Users\User\.codex\visualizations\2026\11\09\01a1bfbb-6503-7563-8510-06cbdefa1894\a_step3_compat_20261115`다. 주요 증거는 unit_tests_latest.log, branch_manifest_latest.json, results/*/smoke.json, audit/merge_pairs105.json, evidence/integrated_result_latest.json, evidence/schedule/results.json, evidence/artifacts_source_writer_final/result.json, evidence/full_cifar_step3/result.json, evidence/new_b_step2/result.json에 있다. 이 경로의 검토 산출물은 Git에 포함하지 않는다.

## 공동 개발에서 남은 입력

정식 성능·학습·복원 완료를 판정하려면 B의 실제 같은 초기화·배치·업데이트 로그, M2/M3 최종 after와 M2 FT Reference 가중치, Optimizer/전체 RNG 복원 기록, C의 자원 등록·작업·비용, D의 실제 화면 대조가 필요하다. B-STEP2의8조건 학습/예측 결과 ZIP은 Git에 없어 이 작업에서 재검증하지 못했다. 코드 호환 검사와 전달 요약의 PASS를 실제 파일 재검증으로 합산하지 않는다. Holdout 정답과 최종 Holdout 평가는 이 Step3 경로에서 읽지 않았다.
