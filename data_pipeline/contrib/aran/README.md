# aran 브랜치 A 코드 보존·호출 경계

원본: `web-based-system/web-based-system`, `aran`, commit `70721a52e4cfa360a14eb04846ce0af9517f1fc2` (2026-11-11 확인).

- `ORIGINAL_SOURCE.zip`은 해당 commit의 `data_pipeline/`, `requirements.txt`, `.gitignore`를 보관한 원본 Git archive다. 가져온 ZIP 바이트를 다시 압축하거나 수정하지 않았다.
- `UPSTREAM.json`에는 원본 ZIP SHA-256과 원본 각 파일의 SHA-256·Git blob SHA-1을 기록한다. 이 값은 옆의 import용 수정본 해시와 구분한다.
- `split_dataset.py`, `create_episode.py`는 원본의 순수 선택 함수를 호출하기 위한 복사본이다. `split_dataset.py`의 torchvision import만 `main()` 안으로 이동해, 모델 패키지 없이 선택 알고리즘을 검증할 수 있게 한다.
- 실행 설정은 `data_pipeline.contrib.aran_selector:create_selector`를 선택한다. 원본 스크립트의 `main()`은 실행하지 않는다. 데이터 로딩·출력·ID·해시·공통 검증은 상위 A 파이프라인이 담당한다.

원본 README의 명령을 이 폴더에서 그대로 실행하지 않는다. 원본에는 다운로드/분할의 데이터 루트 차이와 전역 시드·경로 설정이 있으며, 원본 명령을 실행하면 이 코드 보관 폴더 안에 별도 데이터가 생길 수 있다. 상세 내용과 실행 명령은 [통합 안내](../../../docs/A_ARAN_INTEGRATION.md)에 있다.

이 보관 기록은 원본 코드의 출처를 식별한다. 공식 데이터 실행 완료, 팀원의 실제 산출물 보존, API·DB·화면 통합 완료를 인증하지 않는다. 사용자 요청에 따라 이번 작업은 commit·GitHub push 없이 로컬에서 수행한다.
