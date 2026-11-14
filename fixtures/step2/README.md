# Step 2 합성 계약 예제 — 연구 결과 아님

모든 설정·bank·예측은 `run_mode=mock`이다. Base10개(클래스당1), Episode2개, 검증예측2개, 작은 tensor 체크포인트를 사용한다. 실제 CNN을 학습하거나 공식 이미지 특징을 추출한 결과가 아니다. 샘플 ID의 모양은 canonical 형식이지만 라벨·특징·확률은 합성이다.

- `config.json`: mock 크기와 validation cohort 설정.
- `preparation/`: 작은 선정 명단·정답·평가 ID·해시 metadata.
- `before_bank.json`, `after_bank.json`: full12개와 Base전용10개.
- `before_predictions.jsonl`, `after_predictions.jsonl`: 클래스별 one-hot 특징으로 손계산 가능한 이웃·확률.
- `query_features.json`: 같은 feat ID의 두 쿼리 벡터.
- `before_checkpoint.pt`, `after_checkpoint.pt`: metadata는 다르고 실제 작은 weight/buffer tensor는 같음. 모델 구조/학습 checkpoint가 아님.

다른 빈 폴더에 재생성하려면 `python scripts/make_step2_mock_fixture.py --output-dir <새폴더>`를 실행한다. 기존 파일은 덮어쓰지 않는다. fixture를 research로 바꿔 정식 수량 검사를 약화시키지 않는다.

예제 실행 명령은 [A 안내](../../docs/A_STEP2_GUIDE.md)에 있다. bank/예측/M1 PASS라도 mock 계약 테스트이며 실제 B의 연구 산출물은 별도로 받아야 한다.
