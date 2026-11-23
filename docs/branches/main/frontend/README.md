# main Frontend 화면 원리·단계별 사용법

**상류 main 전용 설명이다.** 기준 commit은 `133094c24a0a1fd64e3d141b65ea35c91cd0cfb6`이며, 현재 로컬 KIM의 Step1 서버에 이 파일의 Step2/3 기능이 이미 들어 있다는 뜻이 아니다. [검토한 원래 README](https://github.com/web-based-system/web-based-system/blob/133094c24a0a1fd64e3d141b65ea35c91cd0cfb6/frontend/README.md).

화면은 같은 Flask 서버의 API를 호출한다. 먼저 /에서 split/deletion을 만들고, /predictions에서 Base·메모리·M1을 확인한 뒤, /experiments에서 학습 이력·방법 비교를 확인한다. 화면 설명의 Retain/Base라는 이름만으로 전체9500 평가라고 판단하지 않는다. 현재 backend 실험 Retain은1000개다. 이 검토는 HTTP 응답과 코드/계약 검사이며 브라우저 클릭 전체 검증은 아니다.

[Step2 화면·버튼·예시 그림](https://github.com/web-based-system/web-based-system/blob/133094c24a0a1fd64e3d141b65ea35c91cd0cfb6/frontend/prediction.md) · [Step3 화면·지표·예시 그림](https://github.com/web-based-system/web-based-system/blob/133094c24a0a1fd64e3d141b65ea35c91cd0cfb6/frontend/experiment.md) · [Step2 HTML](https://github.com/web-based-system/web-based-system/blob/133094c24a0a1fd64e3d141b65ea35c91cd0cfb6/frontend/templates/predictions.html) · [Step3 HTML](https://github.com/web-based-system/web-based-system/blob/133094c24a0a1fd64e3d141b65ea35c91cd0cfb6/frontend/templates/experiments.html)

## 기존 README 본문

아래는 해당 commit의 기존 README 설명이다. 본문은 보존하고 상대 링크만 source SHA의 절대 링크로 바꿨다. 위의 검토 범위와 아래의 source 설명을 함께 읽는다.

화면은 `backend/app.py`가 `render_template(...)`으로 보여 줍니다. 따로 켤 서버나 설치, 빌드가 없습니다.
각 화면은 `templates/` 안의 HTML 파일 하나에 HTML, CSS, 자바스크립트가 모두 들어 있고, 자바스크립트가 같은 서버의 `/api`를 부릅니다.
그래프 라이브러리도 쓰지 않아서(막대는 CSS로 그림) 인터넷 없이 동작합니다.

| 주소 | 파일 | 화면 |
|---|---|---|
| `/` | `templates/index.html` | Step 1 · 데이터 및 삭제 요청 (데이터셋 → 분할 → 삭제 요청) |
| `/predictions` | `templates/predictions.html` | Step 2 · 개별 이미지 예측 (CNN / Memory Bank / 결합 예측, M1 삭제 전후 비교) |
| `/experiments` | `templates/experiments.html` | Step 3 · 학습 이력과 Unlearning 결과 비교 |

Step 1 화면 위쪽에 다른 화면으로 가는 링크가 있습니다.

## Step 2 화면 (`/predictions`)

명세서 11장 Step 2의 완료 기준 **"웹에서 이미지를 선택해 CNN·Memory Bank·결합 예측을 확인하고 삭제 전후 차이를 볼 수 있다"** 를 화면으로 만든 것입니다.
14장 V4(개별 이미지)의 Image Grid, Probability Bar Chart, Prediction Difference, Nearest-neighbor Gallery를 담았습니다.

### 사용 순서

1. **Step 1 화면(`/`)** 에서 분할과 삭제 요청을 만들고, 삭제 요청 ID(예: `cifar10_seed21_S1`)를 확인합니다.
2. **① 모델과 Memory Bank**: 삭제 요청 ID와 epochs를 넣고 "M0 학습 시작"
   → 진행 막대가 1.5초마다 올라가고, 끝나면 Base 1000 / Episode 500 / 전체 1500 카드가 나옵니다.
   이미 학습한 모델은 "모델 ID"에 넣고 "불러오기"로 다시 볼 수 있습니다.
3. **② 이미지 고르기**: "Episode (삭제 대상)" 또는 "Base (남는 데이터)" 썸네일을 누릅니다. 40장씩 "더 보기".
   Memory Bank 밖의 이미지(예: public_test)는 sample_id(예: `cifar10_test_000012`)를 직접 넣고 "예측 보기".
4. **③ 예측 결과**: 큰 이미지, 정답, Base/Episode 여부, 그리고 CNN / k-NN / 결합 예측의 클래스별 확률 막대 (★ = 정답 클래스)
5. **④ 최근접 이웃 5개**: Memory Bank에서 가장 가까운 이미지 5장 (빨간 테두리 = Episode 항목)
6. **⑤ M1 실행**: Memory Bank에서 Episode 500개를 지웁니다. 끝나면
   - 남은 항목 수와 필수 검증(`episode_items_after_is_0`, `cnn_unchanged` 등)
   - Episode / Public Test 정확도의 삭제 전후 표
   - ③에 삭제 전(회색)/후(파랑) 막대와 변화(%p), ④에 삭제 전/후 이웃 갤러리가 나란히 나옵니다.

M1은 모델마다 한 번만 실행됩니다. 이미 M1을 한 모델을 불러오면 처음부터 삭제 전후가 함께 보입니다.
마지막에 본 모델 ID는 브라우저에 기억돼서 다음에 열면 자동으로 불러옵니다.

### 코드 읽는 법 (`predictions.html`의 `<script>`)

위에서 아래로, 화면 순서와 같은 순서로 쓰여 있습니다. `api()`, `setMsg()`, `run()`, `card()`는 `index.html`과 같은 함수입니다.

| 화면 | 함수 | 부르는 API | 하는 일 |
|---|---|---|---|
| 공통 | `api(method, url, body)` | – | `fetch`로 서버 호출. 실패하면 서버의 `message`를 에러로 던짐 |
|   | `waitJob(jobId, ...)` | `GET /api/jobs/<id>` | 학습·M1이 끝날 때까지 1.5초마다 진행률 확인 |
| ① | `btn-train` 클릭 | `GET /api/deletion-requests/<id>`, `POST /api/models/train` | 삭제 요청의 분할로 M0 학습 + Memory Bank 생성 |
|   | `loadModel(id)` | `GET /api/models/<id>`, `GET /api/deletion-requests/<id>` | Memory Bank 개수, Base 목록, 삭제 대상 목록 |
| ② | `selectTab()`, `showMore()` | `GET /api/samples/<sample_id>/image` | 썸네일 그리드 (이미지 주소를 `<img>`에 넣기만 함) |
| ③④ | `predict()` | `GET /api/predictions/<sample_id>?model_id=...` | 예측 받아오기 |
|   | `drawPrediction(p)`, `probBars()` | – | 3가지 예측의 확률 막대 (삭제 후가 있으면 전/후 둘 다) |
|   | `drawNeighbors(p)` | – | 최근접 이웃 5개 갤러리 |
| ⑤ | `btn-m1` 클릭 | `POST /api/unlearning {"method": "M1"}` | M1 시작 (202 + job_id) |
|   | `drawM1Result(r)` | – | 남은 개수, 검증, 정확도 전후 표 |

`GET /api/predictions/...` 응답에서 화면이 쓰는 부분은 이것뿐입니다.

```json
{ "sample_id": "cifar10_train_000327", "label": 9, "role": "episode",
  "class_names": ["airplane", "..."],
  "before": { "cnn": {"probs": [10개], "pred": 9},
              "knn": {"probs": [10개], "pred": 9, "neighbors": [{"sample_id", "label", "role", "distance"} x5]},
              "combined": {"probs": [10개], "pred": 9} },
  "after": null }
```
`after`는 M1 전에는 `null`, M1 뒤에는 `before`와 같은 모양입니다.

### 화면을 하나 더 만들 때

1. `templates/새화면.html`을 만들고 (`predictions.html`을 복사해서 시작하면 편함)
2. `backend/app.py`의 화면 부분에 함수 하나를 추가합니다.

```python
@app.route("/새주소")
def new_page():
    return render_template("새화면.html")
```

[main 브랜치 요약](../README.md) · [전체 브랜치 지도](../../README.md)
