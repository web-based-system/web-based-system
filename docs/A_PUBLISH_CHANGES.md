# aran 기반 A Step 1 개선 내역

기준: `aran` commit `70721a52e4cfa360a14eb04846ce0af9517f1fc2`. 기존 `KIMJUNHYUK`의 `b4880ba` 이력을 함께 보존하는 변경이다.

## 수정한 문제

1. 독립 재현 실행기의 `str(project_dir) / "data_pipeline"` 표현식이 TypeError를 내던 문제를 올바른 Path 결합으로 수정했다.
2. 저장된 manifest의 seed를 검증하고 하위 프로세스에 전달한다. seed 42 결과를 코드 상수 21로 재생성하던 문제를 막았다.
3. `split_dataset.py --seed 21|42`를 추가했다. torchvision은 실제 데이터 로딩 시 import하므로 함수 검사와 `--help`에는 모델 라이브러리가 필요하지 않다.
4. `validate_requests`의 패키지 import와 기존 스크립트 직접 실행을 모두 지원한다.
5. 팀원의 선택 함수를 재사용하는 공통 실행기에 명시적 provider·selector 설정, canonical ID·원본 대응표, 무결성·분포·Holdout 픽셀 검증을 연결했다.

최신 aran에는 원본 경로 통일 수정(`9b834f3`)이 이미 포함되어 있다. 이전 검토에서 발견한 경로 차이를 이번에 새로 고친 것으로 기록하지 않는다. 분할·Episode 선택의 핵심 여섯 함수는 원본 archive와 AST로 대조한다.

## 보존과 범위

- 기존 KIMJUNHYUK의 공개 예제 증거·모델·출처·B 코드와 과거 검증 기록을 보존한다.
- aran에서 삭제한 구형 `backend_api`는 되살리지 않는다. C·D 코드의 main 병합과 API·화면 검증은 별도 단계다.
- 원본 코드는 `data_pipeline/contrib/aran/ORIGINAL_SOURCE.zip`, commit·해시는 `UPSTREAM.json`으로 보존한다.
- 원본의 버전 없는 ID는 대응표를 남겨 공통 ID로 정규화한다. 선택 결과가 다르면 새 split/deletion ID를 부여한다.
- 기존 결과를 덮어쓰지 않고 새 작업 폴더를 사용한다.

## 검증

```console
python -m pip install -r requirements-a-step1.txt
python scripts/verify_a_step1_aran.py
python scripts/audit_handoff.py
```

최신 [A 검증 보고서](../reports/a_step1_aran_validation.json)는 합성 8개 조건의 정확한 재생성과 전체 단위 테스트를 기록한다. 재현 실행기는 실제 별도 Python 프로세스에서 import 경로·seed 전달·출력 격리·실패 전파를 검사한다. 공개 예제 증거 감사는 모델을 실행하지 않고 저장 파일을 대조한다.

공식 CIFAR-10·SVHN 데이터의 새 실행은 수행하지 않았다. S1-03~08 정식 데이터 완료와 S1-07·10의 C/D 공동 확인은 이 합성 검증으로 대체하지 않는다. [공식 체크 상태](../reports/a_step1_verification_results.csv)를 따른다.
