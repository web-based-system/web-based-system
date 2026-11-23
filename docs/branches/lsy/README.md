# LSY 브랜치 사용 안내

검토 기준 commit: `30d92a7c13e9c86ff2b875a7adfa0d89ccdce872`. [해당 소스 트리](https://github.com/web-based-system/web-based-system/tree/30d92a7c13e9c86ff2b875a7adfa0d89ccdce872). 검토일:2026-11-15.

## 역할과 구동 판정

**옛 Step1 API·공개 예제 증거**. 정수 split ID와 하이픈 image_id를 사용한다. 현재 main의 ID·난수·폴더 구조와 직접 교환하지 않는다.

기본 검사: **FAIL — 새 DB 분할 API/의존성 준비 누락**. 이 판정은 전체 CNN 학습·모델 품질·브라우저 클릭 전체의 완료를 뜻하지 않는다. 선언된 화면: 선언된 앱 화면 없음.

## 동작 원리

이전 backend_api가 NumPy RNG로 분할·Episode를 만들고 정수 DB ID로 저장한다. 첫 원본 조회가 torchvision 다운로드를 수행할 수 있다. 현재 A는 이 export를 별도 source_profile로 읽는다.

## 기존 문서에 기반한 설명

- [artifacts/b_step1_colab_runs/README.md](https://github.com/web-based-system/web-based-system/blob/30d92a7c13e9c86ff2b875a7adfa0d89ccdce872/artifacts/b_step1_colab_runs/README.md): B의 Step 1 Colab 실행 기록

이 문서는 위 commit의 기존 설명을 요약·보완했다. 문서 분기의 기능을 별도 모델 알고리즘으로 취급하지 않으며, 원래 설명과 실제 적용 범위를 함께 기록한다.

## 단계별 실행

1. 별도 과거 프로젝트 폴더에서 이 분기의 requirements와 추가 DB 의존성을 점검한다.
2. backend_api/app.py가 사용하는 Flask-SQLAlchemy 선언과 새 DB 초기화가 빠져 있으므로 수정 없이 전체 API가 준비됐다고 판단하지 않는다.
3. 이미 생성된 split export가 있다면 image_id/label CSV와 선택 시나리오의 base.csv/episode.csv를 함께 보관한다.
4. 현재 A에서 source_profile=lsy_step1과 개별 split 폴더를 지정해 읽는다.
5. 현재 main의 RNG로 다시 골라 같은 실험이라고 주장하지 않는다. 공개 예제 기록과 현재 팀 모델을 구분한다.

환경 준비는 [브랜치 공통 절차](../README.md#공통-환경과-데이터-준비)를 먼저 따른다. 현재 로컬 A 연결은 [Step3 안내](../../A_STEP3_GUIDE.md)와 [입출력 계약](../../../contracts/STEP3.md)을 사용한다.

## 호환·운영 제약

새 DB 분할 API는 초기화 없이 실패한다. 정수 split ID·하이픈 image_id·NumPy 분할과 현재 main 계약은 다르다.

같은 seed라도 분할·선정·배치·MIA ID와 파일 해시를 대조한다. 현재 로컬 A의 파일 연결이 이 브랜치의 서버 코드를 자동 수정하거나 A 지표를 웹에 등록하는 것은 아니다. 원본 checkpoint/NPZ는 덮어쓰지 않는다.

전체105조합의 텍스트 병합은 [병합 표](../MERGE_MATRIX.md)를 본다. 원격 KIM과 main의 문서 충돌과 로컬 A worker의 실행 호환을 별도로 판단한다.

[브랜치 전체 지도](../README.md)
