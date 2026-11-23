# 팀 Step3 산출물에 연결하는 설정

이 JSON은 CIFAR-10/v1, seed21, S1의 **research 형식 예제**다. 실행 자료를 선택하기 전에 dataset/version/seed/scenario/run_mode와 출처 프로필을 실제 A 준비 폴더에 맞춘다. 실제 실험이 mock이면 JSON도 mock으로 바꾼다. `replace`가 들어간 ID는 B/C의 실제 기록을 확인해 바꾼다. 예제 ID만으로 DB 등록·학습 출처가 검증되지는 않는다.

| 파일 | 용도 | 함께 쓰는 명령 |
|---|---|---|
| `data_backend.json` | 팀 메모리 선정 + NumPy 학습 일정 + 5열 노출 형식 | Step2 `prepare`, Step3 `build-schedule`, `import-backend-schedule`, `validate-exposure`, `prepare-mia` |
| `saved_experiment.json` | 저장된 M2 Early와 FT Reference의 원시 확률 비교 | Step3 `import-backend`, `evaluate-backend` |
| `export_m1.json` | 실제 팀 CNN·Base bank·Early/Reference 체크포인트로 전체 표본 M1 추론 | Step3 `export-backend` → 생성된 `comparison_config.json`으로 `evaluate` |

`memory_selection_policy`는 메모리 표본 선정, `schedule_profile`은 학습 배치의 난수 순서, `exposure_profile`은 로그 열 형식이다. 서로 다른 역할이므로 한 값을 바꿔 다른 차이를 해결하지 않는다. 기존 `configs/a_step3`의 A 기본 일정도 계속 지원한다.

1. [연결 절차](../../docs/A_STEP3_BRANCH_COMPATIBILITY.md)에서 필요한 입력을 준비한다.
2. JSON을 복사해 실제 조건·ID·방법을 적는다. M1/M3은 `paired_original`, M2는 요청한 정책을 명시한다.
3. 새 출력 폴더로 실행한다. 저장된 NPZ의 Retain1000은 전체 Retain9500과 구분된다.
4. M2/M3 전체 추론에는 **해당 실행의 실제 after 체크포인트**가 필요하다. M2 FT Reference도 그 실제 가중치가 있어야 한다. 현재 main의 저장 파일만으로 누락 가중치를 복구할 수 없다.

이전 `before_context` 등을 가진 비교 설정을 `export-backend`에 넣지 않는다. 내보내기는 읽은 파일 해시로 문맥을 만들고 이후 사용할 `comparison_config.json`을 생성한다. 순수 tensor 체크포인트만 읽을 때는 `checkpoint_profile=tensor_only`를 사용한다. 팀 history 체크포인트는 명시적인 `backend_history_v1` 경로로만 읽는다.
