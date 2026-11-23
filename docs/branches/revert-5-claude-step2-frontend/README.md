# revert-5-claude/step2-frontend 브랜치 사용 안내

검토 기준 commit: `5a21d9b3bd6333eca5190ffd613caa5f96c2d425`. [해당 소스 트리](https://github.com/web-based-system/web-based-system/tree/5a21d9b3bd6333eca5190ffd613caa5f96c2d425). 검토일:2026-11-15.

## 역할과 구동 판정

**Step2 화면 되돌리기 분기**. Step2 계산/API는 남지만 /predictions 화면은 제거됐다. Step3 화면도 없다.

기본 검사: **PASS — 준비된 검토 환경의 해당 기본 시작·API 경로**. 이 판정은 전체 CNN 학습·모델 품질·브라우저 클릭 전체의 완료를 뜻하지 않는다. 선언된 화면: `/`.

## 동작 원리

Step2의 CNN·메모리·M1 계산 API는 있지만 개별 이미지 화면 route는 없다. 계산 결과는 Swagger나 API 호출로 조회한다.

## 기존 문서에 기반한 설명

- [backend/README.md](https://github.com/web-based-system/web-based-system/blob/5a21d9b3bd6333eca5190ffd613caa5f96c2d425/backend/README.md): Backend (Flask + flask-restx)
- [backend/STEP1_BACKEND_README.md](https://github.com/web-based-system/web-based-system/blob/5a21d9b3bd6333eca5190ffd613caa5f96c2d425/backend/STEP1_BACKEND_README.md): Step 1 백엔드 (처음부터 다시, 작게)
- [data_pipeline/README.md](https://github.com/web-based-system/web-based-system/blob/5a21d9b3bd6333eca5190ffd613caa5f96c2d425/data_pipeline/README.md): Project 6 — 데이터 준비 및 검증

이 문서는 위 commit의 기존 설명을 요약·보완했다. 문서 분기의 기능을 별도 모델 알고리즘으로 취급하지 않으며, 원래 설명과 실제 적용 범위를 함께 기록한다.

## 단계별 실행

1. 공통 준비 절차 후 python backend/app.py를 실행하고 /에서 split/deletion ID를 얻는다.
2. /api/docs의 models/train으로 Base 모델·메모리를 만들고 jobs에서 성공을 확인한다.
3. predictions API에 sample_id와 model_id를 전달해 세 종류 확률을 확인한다.
4. unlearning API에 M1을 요청하고 jobs 성공 뒤 다시 예측을 조회한다.
5. /predictions와 /experiments 화면은 없다. 같은 이름의 파일을 다른 브랜치에서 덮어 넣어 실행 상태를 바꾸지 않는다.

환경 준비는 [브랜치 공통 절차](../README.md#공통-환경과-데이터-준비)를 먼저 따른다. 현재 로컬 A 연결은 [Step3 안내](../../A_STEP3_GUIDE.md)와 [입출력 계약](../../../contracts/STEP3.md)을 사용한다.

## 호환·운영 제약

Step2 계산 범위만 제공한다. 제거된 화면·Step3를 현재 지원한다고 표시하지 않는다.

같은 seed라도 분할·선정·배치·MIA ID와 파일 해시를 대조한다. 현재 로컬 A의 파일 연결이 이 브랜치의 서버 코드를 자동 수정하거나 A 지표를 웹에 등록하는 것은 아니다. 원본 checkpoint/NPZ는 덮어쓰지 않는다.

전체105조합의 텍스트 병합은 [병합 표](../MERGE_MATRIX.md)를 본다. 원격 KIM과 main의 문서 충돌과 로컬 A worker의 실행 호환을 별도로 판단한다.

[브랜치 전체 지도](../README.md)
