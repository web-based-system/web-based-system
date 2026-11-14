# 문서화 검토와 검증 기록

## 대상과 변경 범위

2026-11-13, `KIMJUNHYUK`의 `8582a529795a557682333cc2956db77196c6c458`을 기준으로 전체 소스를 검토했다. Python 8개 파일과 단일 HTML 화면에 설명 주석을 추가하고 전체·파이프라인·백엔드·프런트엔드 README, AI 재구현 안내, 현재 제약 문서를 작성했다. requirements와 ignore 규칙에는 설명을 추가했으며 유효한 패키지 이름·버전과 제외 규칙은 유지했다.

이 작업은 데이터 선택 알고리즘, Python 실행문, API 모델/라우트, DOM·CSS·JavaScript 실행문을 바꾸지 않는다. [현재 제약](KNOWN_LIMITATIONS.md)에 기록한 문제를 해결하는 변경도 포함하지 않는다. 실제 코드를 기준으로 기존 설명 중 Train CSV의 Base/Episode 컬럼, Git 데이터 관리, API 다운로드 안내 등의 부정확한 부분을 정정했다.

## 정적 확인

| 확인 | 방법 | 결과 |
| --- | --- | --- |
| Python 8개 파일 | 원본/변경본 `ast.dump(..., include_attributes=False)` 비교 및 compile | 모두 동일, 문법 정상 |
| HTML/CSS/JavaScript | 설명 주석과 빈 줄을 제외한 원본/변경본 내용 비교 | 동일 |
| 브라우저 JavaScript | 추출한 inline script에 `node --check` | 통과 |
| requirements | 주석/빈 줄을 제외한 고정 의존성 38개를 순서까지 비교 | 동일 |
| .gitignore | 주석/빈 줄을 제외한 규칙 비교 | 동일 |
| Markdown | 문서 내부의 상대 파일 링크 대상 존재 검사 | 통과 |
| 변경 패치 | `git diff --check` | 통과 |

Python AST 검사는 줄 번호와 주석은 제외하지만 함수/상수/문자열/실행 구조는 포함한다. docstring도 AST의 일부이므로 이번에 실행 구조처럼 변경하지 않았다. HTML 비교와 JS 문법 검사는 실제 브라우저에서의 상호작용 확인을 대신하지 않는다.

## 실제 데이터 확인

기존 데이터가 준비된 Desktop 작업본의 가상환경에서 다음을 실행했다:

```text
validate_labels.py           통과
validate_requests.py         통과
record_dataset.py            별도 후보 Manifest 생성
기존/후보 Manifest 비교       코드/requirements 그룹 외 모든 내용 동일
verify_reproducibility.py    독립 프로세스 재생성·비교 통과
```

검증 대상은 **seed 21**이다. 원본 파일을 재다운로드하거나 기존 분할/정답/삭제 요청을 재작성하지 않았다. 임시 디렉터리의 재생성 결과와 **CSV 7개, Holdout PNG 1,000개**가 바이트 단위로 모두 일치했다.

설명 주석으로 SHA-256이 달라진 소스 6개와 requirements의 레코드 1개만 갱신했다. 기존 Manifest는 외부 백업에 보관했다. 새 기록의 raw/data/holdout_images 그룹뿐 아니라 configuration, datasets, environment와 나머지 모든 필드가 기존 기록과 같은지 비교한 후 원자적으로 교체했다. 임의로 해시 검사를 생략하지 않았다. 새 기록으로 실제 독립 검증을 다시 수행했다.

| 환경 항목 | 실제 데이터 검증 환경 |
| --- | --- |
| Python | 3.14.6 |
| torch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |
| scipy | 1.18.1 |
| Pillow | 13.0.0 |

설치된 실제 패키지 정보는 해당 작업본 `data/manifests/dataset_manifest.json`에도 기록되어 있다. 요구 파일의 문자열과 실제 wheel의 `+cpu` 표기가 다를 수 있다.

## 검증하지 않은 범위

- 이 가상환경에는 Flask, flask-restx, Flask-SQLAlchemy가 설치되어 있지 않아 API 서버를 시작하거나 HTTP 통합 검사를 수행하지 않았다. API 설명은 실행 코드 검토에 근거하며, 이전과 AST가 같다는 것은 확인했다.
- 브라우저를 띄운 시각적/상호작용 테스트, 동시 요청 부하 테스트, 신규 환경에서 requirements 전체 설치는 수행하지 않았다.
- seed 42의 일반 독립 검증은 실행하지 않았다. 현재 verifier가 저장된 seed를 자식 분할 모듈에 전달하지 않는 한계는 별도로 명시했다.
- 백엔드 문서의 실제 Split ID와 요청 해시는 기존 CSV를 표준 라이브러리로 읽어 계산한 비교 예시다. 서버 DB에 등록한 HTTP 실행 결과라는 의미가 아니다.

이 범위를 넘어 API 운영·모델 학습·Unlearning·Holdout 예측까지 검증되었다고 해석하지 않는다. 코드와 문서는 두 PC 작업 폴더에 동일하게 반영했고, 가상환경과 데이터는 보존했다. Git commit/push는 이 문서화 작업에서 수행하지 않았다.
