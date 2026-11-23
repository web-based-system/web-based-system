# main 브랜치 사용 안내

검토 기준 commit: `133094c24a0a1fd64e3d141b65ea35c91cd0cfb6`. [해당 소스 트리](https://github.com/web-based-system/web-based-system/tree/133094c24a0a1fd64e3d141b65ea35c91cd0cfb6). 검토일:2026-11-15.

## 역할과 구동 판정

**통합 Step1~3 웹/API**. 현재 웹 실행 기준이다. A의 별도 검증 worker가 이 서버에 자동으로 연결된 상태는 아니다.

기본 검사: **PASS — 준비된 검토 환경의 해당 기본 시작·API 경로**. 이 판정은 전체 CNN 학습·모델 품질·브라우저 클릭 전체의 완료를 뜻하지 않는다. 선언된 화면: `/`, `/predictions`, `/experiments`.

## 동작 원리

Step1/2 위에서 같은 Base로 Early/Late와 두 Reference를 학습한다. M1/M2/M3의 저장 결과를 history/metrics/samples API가 읽고 세 HTML 화면에 표시한다.

## 기존 문서에 기반한 설명

- [backend/README.md](https://github.com/web-based-system/web-based-system/blob/133094c24a0a1fd64e3d141b65ea35c91cd0cfb6/backend/README.md): Backend (Flask + flask-restx)
- [backend/RUN_GUIDE.md](https://github.com/web-based-system/web-based-system/blob/133094c24a0a1fd64e3d141b65ea35c91cd0cfb6/backend/RUN_GUIDE.md): 실행 방법
- [data_pipeline/README.md](https://github.com/web-based-system/web-based-system/blob/133094c24a0a1fd64e3d141b65ea35c91cd0cfb6/data_pipeline/README.md): Project 6 — 데이터 준비 및 검증
- [frontend/experiment.md](https://github.com/web-based-system/web-based-system/blob/133094c24a0a1fd64e3d141b65ea35c91cd0cfb6/frontend/experiment.md): 학습 이력과 Unlearning 결과 비교 화면 설명
- [frontend/prediction.md](https://github.com/web-based-system/web-based-system/blob/133094c24a0a1fd64e3d141b65ea35c91cd0cfb6/frontend/prediction.md): 개별 이미지 예측 화면 설명
- [frontend/README.md](https://github.com/web-based-system/web-based-system/blob/133094c24a0a1fd64e3d141b65ea35c91cd0cfb6/frontend/README.md): 프론트엔드 (Flask render_template 화면)

이 문서는 위 commit의 기존 설명을 요약·보완했다. 문서 분기의 기능을 별도 모델 알고리즘으로 취급하지 않으며, 원래 설명과 실제 적용 범위를 함께 기록한다.

## 단계별 실행

1. 공통 준비 절차로 raw·requirements를 준비하고 python backend/app.py를 실행한다.
2. /에서 split/deletion ID를 만들고 /predictions에서 Base 학습·이미지·M1 전후를 확인한다.
3. /experiments에 split/deletion과 완료된 Base model_id를 넣어 실험을 요청한다. Base ID를 생략하면 서버가 먼저 Base 학습을 만든다.
4. jobs 성공 뒤 학습 타임라인, 방법별 metrics, samples를 조회한다. mock도 실제 CNN 학습을 수행하며 정식 결과가 아니다.
5. artifacts/experiments/<id>의 batches/exposure/predictions/history/metrics를 보존하고 A의 명시적 연결 경로로 읽는다. 화면 반올림값을 A 계산 입력으로 재사용하지 않는다.

환경 준비는 [브랜치 공통 절차](../README.md#공통-환경과-데이터-준비)를 먼저 따른다. 현재 로컬 A 연결은 [Step3 안내](../../A_STEP3_GUIDE.md)와 [입출력 계약](../../../contracts/STEP3.md)을 사용한다.

## 호환·운영 제약

Retain은 bank의Base1000이며 전체9500이 아니다. Validation은 기본 실험 NPZ에 없다. M2/M3 after 및 M2 FT Reference checkpoint가 기본적으로 저장되지 않는다. 노출 CSV는 학습 전 계획으로 생성된다.

같은 seed라도 분할·선정·배치·MIA ID와 파일 해시를 대조한다. 현재 로컬 A의 파일 연결이 이 브랜치의 서버 코드를 자동 수정하거나 A 지표를 웹에 등록하는 것은 아니다. 원본 checkpoint/NPZ는 덮어쓰지 않는다.

전체105조합의 텍스트 병합은 [병합 표](../MERGE_MATRIX.md)를 본다. 원격 KIM과 main의 문서 충돌과 로컬 A worker의 실행 호환을 별도로 판단한다.

[브랜치 전체 지도](../README.md)

## 상류 파트의 상세 README

[Backend 원리·API·파일](backend/README.md) · [Frontend 화면·사용 순서](frontend/README.md)
