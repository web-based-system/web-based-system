# A Step 1 공통 입력 샘플

이 폴더는 A의 데이터 입력 계약을 확인하는 작은 합성 예제다. 모든 JSON에 `schema_version="1.1"`, `run_mode="mock"`을 명시한다.

| 파일 | 내용 |
|---|---|
| `datasets.json` | CIFAR-10·SVHN의 ID, 내부 버전, 클래스 순서와 입력 형태 |
| `samples.json` | CIFAR-10 합성 원본에서 클래스당 두 개씩 선택한 20개 ID·레이블·역할·이미지 경로·해시 |
| `images/` | 각 sample ID의 실제 합성 RGB 32×32 PNG |

샘플은 `data_pipeline.providers.SyntheticProvider`의 train 원본을 사용한다. 클래스 c마다 source index c를 base, c+10을 episode로 정한다. ID·정답·이미지 픽셀은 같은 provider의 원본 index에 대응한다. 버전 `v1`은 내부 식별자이고, 이미지와 레이블은 공식 CIFAR-10·SVHN 데이터가 아니다.

이 20개 입력은 연결 개발용으로 클래스당 base 1개와 episode 1개를 제공한다. 정식 Train 10,000 / Base 9,500 / Episode 500 조건이나 실제 삭제 효과를 검증한 결과는 아니다.

저장소 루트에서 다시 생성한다.

```console
python scripts/generate_a_fixtures.py
python -m unittest discover -s tests -p test_a_fixtures.py
```

검증은 클래스당 두 개, 원본 ID·정답·이미지·SHA-256 일치와 빈 출력 루트에서의 결정적 재생성을 확인한다. 다른 역할의 모델·예측·학습 이력 파일에 의존하지 않는다. 생성기는 예측 확률과 성능 지표를 만들지 않는다.

예측 지표는 모델 담당이 제공할 출력과 정답을 연결해 이후 평가 단계에서 계산한다. 현재 샘플 통과만으로 S1-10 공동 계약이나 실제 데이터 Step 1을 완료 처리하지 않는다. 데이터 준비와 전체 완료 판단은 [A 실행 안내](../docs/A_STEP1_GUIDE.md)를 따른다.
