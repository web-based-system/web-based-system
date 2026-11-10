# Project 6 — 갱신된 main 기준 B Step 1

2026-11-11, main `769292d` 기준 B Step 1 변경이다. 현재 `backend_api/`의 데이터셋·분할·삭제 요청 API와 B 입력 검증을 연결했다. 기존 B 공개 예제 증거를 보존하면서 KIMJUNHYUK 브랜치에서 사용할 수 있도록 구성했다.

## 실행

Python 3.10 이상과 별도 가상 환경에서 실행한다.

```console
python -m pip install -r backend_api/requirements-step1.txt
python scripts/verify_b_step1_all.py
```

전체 검증에는 전달 ZIP에 포함된 `artifacts/b_step1_public_baseline/` 원본 증거가 필요하다. 코드 패치만 적용한 환경에서는 해당 자료를 같은 경로에 별도 보관한다. 증거 자료 없이 실행할 수 있는 검증:

```console
python scripts/verify_b_step1.py
python scripts/verify_b_step1_backend.py
python -m unittest discover -s tests
```

검증은 합성 레이블·입력과 임시 SQLite DB를 사용한다. 실제 데이터 다운로드·모델 학습을 하지 않는다. 새 비교 기준과 원본 노트북 대조는 `python scripts/compare_cnn_reference.py`, 원본 증거 감사는 `python scripts/audit_handoff.py`로 따로 실행할 수 있다.

실제 backend를 실행할 때는 먼저 테이블을 생성한다.

```console
python -m flask --app backend_api/app.py init-db
python -m flask --app backend_api/app.py run
```

`init-db`는 기존 행을 지우지 않으며 기존 스키마를 변경하는 migration은 아니다. 실제 데이터 API 호출에는 `torch`·`torchvision` 및 데이터셋이 추가로 필요하다. 가벼운 Step 1 검증용 requirements에는 학습 패키지를 포함하지 않았다.

## 확인 결과와 범위

| 항목 | 결과 |
|---|---|
| 저장된 공개 예제 증거 감사 | 19개 검사 PASS |
| B 합성 예측 계약 | 13개 검사 PASS |
| 새 backend 여섯 API | 99개 검사 PASS, 합성 입력 8개 경우 |
| 단위 테스트 | 34개 PASS, 계약 테스트 23개 포함 |

S1-01은 저장된 실행 증거 기준 PASS다. CNN 최초 사용 버전·C 공동 확인(S1-02), 실제 A·B·C·D 공동 연결(S1-10)은 BLOCKED다. 예측·이력·모델 API는 이 main에 없다. 상세 상태는 [verification_results.csv](verification_results.csv)를 따른다.

## 안내 문서

- [내가 한 일과 팀원 설명](B_STEP1_WORK_SUMMARY.md)
- [공개 예제 실행·증거 안내](ml/docs/B_STEP1_RUNBOOK.md)
- [공개 코드 출처 및 새 CNN 비교 기준](ml/docs/PUBLIC_CODE_SOURCES.md)
- [현재 API와 B 입력 연결](ml/docs/BACKEND_CONTRACT_ALIGNMENT.md)
- [B 합성 예제 설명](fixtures/README.md)

기존 B 브랜치에서 추적하던 공개 예제 증거는 그대로 보존한다. `artifacts/`의 ignore 규칙은 새 산출물에 적용되며 이미 추적 중인 파일을 제거하지 않는다. 공개 예제 증거와 앞으로 생성할 팀 연구 결과는 별도로 관리한다.

공개 예제 증거와 `ml/provenance/`는 `.gitattributes`의 `-text`로 원본 바이트를 보존한다. 원본 증거의 해시가 다르면 내용이나 해시 명세를 임의로 바꾸지 말고 인계 자료와 대조한다.
