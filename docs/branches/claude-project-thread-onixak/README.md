# claude/project-thread-onixak 브랜치 사용 안내

검토 기준 commit: `c9d08379e8ab9788288be55d833112faacacbcbc`. [해당 소스 트리](https://github.com/web-based-system/web-based-system/tree/c9d08379e8ab9788288be55d833112faacacbcbc). 검토일:2026-11-15.

## 역할과 구동 판정

**Step3 학습 이력·M2/M3·조회 API**. history.py가 추가된 기준 분기다. /experiments 화면은 있고 /predictions 화면 route는 없다.

기본 검사: **PASS — 준비된 검토 환경의 해당 기본 시작·API 경로**. 이 판정은 전체 CNN 학습·모델 품질·브라우저 클릭 전체의 완료를 뜻하지 않는다. 선언된 화면: `/`, `/experiments`.

## 동작 원리

Step3 학습/API와 /experiments는 있지만 Step2 개별 이미지 화면은 없다. Base 학습·M1은 API로 실행하고 Step3는 실험 화면에서 조회한다.

## 기존 문서에 기반한 설명

- [backend/README.md](https://github.com/web-based-system/web-based-system/blob/c9d08379e8ab9788288be55d833112faacacbcbc/backend/README.md): Backend (Flask + flask-restx)
- [backend/STEP1_BACKEND_README.md](https://github.com/web-based-system/web-based-system/blob/c9d08379e8ab9788288be55d833112faacacbcbc/backend/STEP1_BACKEND_README.md): Step 1 백엔드 (처음부터 다시, 작게)
- [data_pipeline/README.md](https://github.com/web-based-system/web-based-system/blob/c9d08379e8ab9788288be55d833112faacacbcbc/data_pipeline/README.md): Project 6 — 데이터 준비 및 검증

이 문서는 위 commit의 기존 설명을 요약·보완했다. 문서 분기의 기능을 별도 모델 알고리즘으로 취급하지 않으며, 원래 설명과 실제 적용 범위를 함께 기록한다.

## 단계별 실행

1. 공통 준비 절차로 raw·requirements를 준비하고 python backend/app.py를 실행한다.
2. /에서 split/deletion ID를 만들고 /api/docs의 models/train·jobs로 Base 모델을 준비한다.
3. Step2 M1·개별 예측은 Swagger의 unlearning/predictions API를 사용한다. /predictions 화면은 없다.
4. /experiments에서 동일 Base의 Early/Late/Reference 실험을 실행하고 jobs 성공 후 이력·지표·샘플을 확인한다.
5. 원본 NPZ와 checkpoint를 보존해 A로 전달한다. Retain1000·after checkpoint 미저장 등 공통 Step3 제약을 확인한다.

환경 준비는 [브랜치 공통 절차](../README.md#공통-환경과-데이터-준비)를 먼저 따른다. 현재 로컬 A 연결은 [Step3 안내](../../A_STEP3_GUIDE.md)와 [입출력 계약](../../../contracts/STEP3.md)을 사용한다.

## 호환·운영 제약

Step3의 Retain1000·Validation 부재·after 모델 미저장·계획 기반 로그 제약은 최신 main과 같다. 개별 예측 화면 부재는 API 계산 부재를 뜻하지 않는다.

같은 seed라도 분할·선정·배치·MIA ID와 파일 해시를 대조한다. 현재 로컬 A의 파일 연결이 이 브랜치의 서버 코드를 자동 수정하거나 A 지표를 웹에 등록하는 것은 아니다. 원본 checkpoint/NPZ는 덮어쓰지 않는다.

전체105조합의 텍스트 병합은 [병합 표](../MERGE_MATRIX.md)를 본다. 원격 KIM과 main의 문서 충돌과 로컬 A worker의 실행 호환을 별도로 판단한다.

[브랜치 전체 지도](../README.md)
