# 프런트엔드 동작 및 재구현 명세

이 문서는 `templates/index.html`의 현재 동작을 설명한다. 기준은 `8582a52`의 프로그램에 설명 주석을 추가한 코드다. 새로운 화면이나 수정안을 구현한 문서가 아니다. 아래의 “현재 제약”도 현재 구현을 이해하는 데 필요한 사실이며, 개선해야 할 동작과 이미 구현된 동작을 혼동하지 않는다.

전체 실행 순서는 [프로젝트 README](../README.md), 서버의 전체 응답·저장 구조는 [Backend README](../backend/README.md), 데이터 생성 규칙은 [데이터 파이프라인 README](../data_pipeline/README.md)를 함께 읽는다.

## 파일과 실행 환경

| 파일 | 역할 |
| --- | --- |
| `templates/index.html` | HTML 구조, `<style>`의 전체 CSS, `<script>`의 전체 JavaScript를 포함한 단일 페이지 |
| `README.md` | 화면 구조, API 연결, 상태 전이, 재구현 조건을 설명하는 이 문서 |

Flask의 `GET /`가 이 템플릿을 반환한다. 별도 `npm install`, 번들러, Node 서버, React, 외부 차트 라이브러리, 프런트엔드 정적 자산은 없다. 브라우저의 `fetch`, DOM, 템플릿 문자열, `async/await`를 사용한다. `<script>`가 `<body>` 끝에 있어 요소 생성 이후 이벤트를 연결하고 초기 조회를 실행한다. 템플릿 안에 Jinja 변수나 서버 렌더링 데이터 주입은 없다.

저장소 루트에서 서버를 실행한 후 같은 서버의 `/`에 접속한다.

```powershell
python backend/app.py
# 기본 개발 서버: http://127.0.0.1:5000/
# API 문서: http://127.0.0.1:5000/api/docs
```

API 경로는 전부 `/api/...` 형태의 상대 URL이므로 페이지를 파일로 직접 열거나 다른 포트의 정적 서버에서 열면 현재 연결 방식이 성립하지 않는다. 프런트엔드는 CSV, 원본 데이터, DB 파일을 직접 읽거나 쓰지 않는다. 목록 API는 메타데이터만 반환하고, 원본 다운로드는 별도로 `python data_pipeline/load_dataset.py`를 실행해야 한다. 요약 대기 메시지에는 다운로드 표현이 남아 있지만, 현재 Backend의 조회는 자동 다운로드하지 않는다.

## 화면 구성과 DOM 계약

화면 제목은 “데이터 및 삭제 요청”이며 1. 데이터셋 선택·요약, 2. 데이터 분할, 3. 삭제 요청의 순서로 세 개의 `<section>`을 배치한다. 아래 ID는 JavaScript에서 직접 조회하므로 이름을 바꾸면 연결 코드도 바꿔야 한다.

| 구역 | 요소 ID | 종류·초기값 | 사용처 |
| --- | --- | --- | --- |
| 데이터셋 | `dataset` | 빈 `<select>` | 초기 목록으로 채움; 브라우저가 첫 항목을 선택 |
| 데이터셋 | `btn-summary` | 조회 버튼 | 선택 데이터셋의 공식 원본 요약 조회 |
| 데이터셋 | `dataset-info` | 메시지 `<div>` | 목적, `32×32×3`, 클래스 수 |
| 데이터셋 | `summary` | `.hidden` 결과 구역 | 요약 성공 때 표시 |
| 데이터셋 | `summary-cards` | `.cards` | 전체·공식 Train·공식 Test·클래스 수 |
| 데이터셋 | `bars-train`, `bars-test` | `.bars` | 공식 원본의 클래스별 개수 |
| 데이터셋 | `msg-summary` | `.msg` | 시작/실패 메시지 |
| 분할 | `split-seed` | 숫자 입력, `21` | 생성 요청의 `Number(value)` |
| 분할 | `btn-split` | 생성 버튼 | POST 분할 생성·등록 |
| 분할 | `split-id` | 텍스트 입력 | 조회 입력이며 성공한 분할 ID의 출력 위치 |
| 분할 | `btn-split-get` | 조회 버튼 | ID로 분할 조회 |
| 분할 | `split` | `.hidden` 결과 구역 | 분할 성공 때 표시 |
| 분할 | `split-cards` | `.cards` | ID, 데이터셋·버전, 시드, 중복 ID 수, 수량 검증 |
| 분할 | `split-table` | `<tbody>` | 각 분할의 원본, 개수, 클래스 0~9 개수 |
| 분할 | `msg-split` | `.msg` | 생성/조회 결과, manifest 해시 앞 12자리, 오류 |
| 삭제 | `scenario` | `<select>`, 첫 항목 `S1` | `S1` 균형 추출 / `S2` 단일 클래스 추출 |
| 삭제 | `del-seed` | 숫자 입력, `21` | 삭제 생성 요청의 `Number(value)` |
| 삭제 | `target-wrap` | `.hidden`인 `<label>` | 시나리오가 `S2`일 때만 표시 |
| 삭제 | `target-class` | 빈 `<select>` | 선택 데이터셋의 0~9 클래스; 기본 선택은 3 |
| 삭제 | `btn-del` | 생성 버튼 | 현재 메모리 분할을 사용해 삭제 요청 등록 |
| 삭제 | `del-id` | 텍스트 입력 | 직접 조회 입력이며 성공한 삭제 ID의 출력 위치 |
| 삭제 | `btn-del-get` | 조회 버튼 | 삭제 요청 상세 조회 |
| 삭제 | `msg-del` | `.msg` | 진행/성공/오류와 검증 수치 |
| 삭제 | `deletion` | `.hidden` 결과 구역 | 삭제 상세 성공 때 표시 |
| 삭제 | `del-cards` | `.cards` | Episode·Base 수, 시나리오·시드, S2 대상 클래스, 검사 결과 |
| 삭제 | `bars-deletion` | `.bars` | 클래스별 Base/Episode 누적 막대 |
| 삭제 | `grid-count` | `<span>` | `현재 표시 수 / 필터 결과 수` |
| 삭제 | `grid-filter` | `<select>`, 기본 빈 문자열 | 전체 또는 라벨 0~9로 클라이언트 필터링 |
| 삭제 | `grid` | `.grid` | 삭제 대상 이미지 목록 |
| 삭제 | `btn-more` | `.ghost.hidden` 버튼 | 표시 한도를 100씩 증가 |

분할 ID 입력의 예시는 `split_20835ba5092846d1`이다. 삭제 ID 입력에는 예전 `del_b82078ff561eaf12` 예시가 남아 있지만, 현재 서버의 실제 삭제 ID 형식은 `cifar10_seed21_S1` 또는 `svhn_seed42_S2`처럼 `{dataset}_seed{seed}_{scenario}`이다. 입력 예시를 실제 데이터나 존재가 보장된 ID로 해석하지 않는다.

## 스타일 계약

스타일의 전체 숫자·선언 순서는 템플릿의 `<style>`이 기준이다. 같은 외형이 필요하면 해당 블록을 그대로 보존한다. 주요 규칙은 다음과 같다.

| 대상 | 현재 규칙 |
| --- | --- |
| 색 | 배경 `#f6f7f9`, 카드 `#fff`, 본문 `#1d2330`, 보조 글 `#677085`, 경계 `#dfe3ea` |
| 의미 색 | accent `#2f6fde`, Base `#8fb3ef`, Episode `#e2574c`, 검증 성공 `#1f8a4c`, 실패 `#c62f2f` |
| 글꼴 | `system-ui`, `-apple-system`, `Segoe UI`, `Malgun Gothic`, `sans-serif`; 기본 14px |
| 큰 구조 | `main` 최대 폭 1100px, 가운데 정렬, 세로 grid와 16px 간격 |
| 섹션 | 흰 배경, 1px 경계, 10px 둥근 모서리, 16px 18px 안쪽 여백 |
| 입력 행 | flex, wrap, gap 10px, 아래 정렬; 입력 최소 폭 110px |
| 결과 숨김 | `.hidden { display: none; }` |
| 요약 카드 | flex wrap, gap 10px, 최소 폭 120px; 값 20px/굵기 600 |
| 막대 | 이름 90px / 남은 폭 / 수치 60px의 grid; 트랙 높이 16px, 세그먼트 flex 배치 |
| 공식 분포 | Train/Test 두 열; 뷰포트 760px 이하에서 한 열 |
| 분할 표 | 폭 100%, 경계 병합, 행 하단 1px 경계, 수치 tabular-nums |
| 이미지 그리드 | `repeat(auto-fill, minmax(76px, 1fr))`, gap 8px |
| 이미지 | 표시 크기 64×64px, `image-rendering: pixelated`; 원본 PNG 크기는 API 기준 32×32 |
| 비활성 버튼 | opacity 0.5, cursor wait; 클릭한 버튼만 대상 |

## 메모리 상태

| 변수 | 초기값 | 갱신 시점 | 의미 |
| --- | --- | --- | --- |
| `datasets` | `[]` | `loadDatasets()` 성공 | 데이터셋 목록 응답 전체 |
| `currentSplit` | `null` | `showSplit()` | 마지막 분할 응답 전체; 삭제 생성의 `split_id` 출처 |
| `episodeSamples` | `[]` | `getDeletion()` 성공 | 마지막 삭제 상세의 표본 전체 배열 |
| `gridLimit` | `100` | 삭제 상세/필터 시 100으로 초기화, 더 보기 시 +100 | 현재 필터 결과에서 표시할 앞부분 길이 |

로컬 스토리지, 쿠키 기반 상태 저장, URL 라우팅, 뒤로 가기 상태, 자동 목록 복원은 없다. 새로고침하면 위 네 값이 초기화되고 다시 데이터셋 목록만 가져온다. 서버 DB에 남은 분할·삭제 요청은 ID 조회로 다시 불러올 수 있지만 UI가 저장 목록을 자동 조회하는 기능은 없다.

`split-seed` 요소의 `dataset.posted`는 별도의 안내 상태다. 생성 직전에 문자열 `"1"`을 설정하고 ID 조회 직전에 삭제한다. 생성 오류가 나도 지우지 않는다. 분할 결과의 HTTP 200을 “기존 결과 재사용” 또는 “조회 성공” 중 어느 문구로 표시할지 결정하며 데이터 생성 자체에는 관여하지 않는다.

## API 계약과 프런트엔드가 읽는 필드

모든 JSON 호출은 `api(method, url, body)`를 거친다. 본문이 truthy일 때 `Content-Type: application/json`과 `JSON.stringify(body)`를 사용하고, 없으면 별도 본문이나 Content-Type을 보내지 않는다. 네트워크 호출 후 `res.json()`이 실패하면 `{}`로 대체한다. HTTP 상태가 실패이면 다음 형태의 메시지로 `Error`를 던진다.

```text
{status} · {data.message 또는 "요청 실패"}{errors가 있으면 " " + JSON.stringify(data.errors)}
```

HTTP 성공은 `{status: res.status, data}`로 반환한다. `api()`는 JSON 필드의 타입이나 스키마를 검증하지 않는다. 따라서 성공 상태인데 JSON이 없거나 필드가 잘못되면 렌더러에서 TypeError 등이 발생할 수 있으며 같은 구역의 오류 메시지로 표시된다. 이미지 `<img>` 요청은 이 함수와 `run()`을 거치지 않는다.

| 조작 | 메서드·경로 | 요청 본문 | 응답에서 사용하는 값 |
| --- | --- | --- | --- |
| 최초 목록 | `GET /api/datasets/` | 없음 | 배열의 `dataset_id`, `name`, `purpose`, `image_shape`, `num_classes`, `class_names` |
| 원본 요약 | `GET /api/datasets/{선택값}/summary` | 없음 | `total`, `num_classes`, `train/test.count`, `train/test.class_counts` |
| 분할 생성 | `POST /api/splits/generate` | `dataset_id`, `dataset_version: "v1"`, 숫자 `seed` | 아래 분할 응답과 HTTP 201/200 |
| 분할 조회 | `GET /api/splits/{split-id 입력값}` | 없음 | 아래 분할 응답 |
| 삭제 등록 | `POST /api/deletion-requests/` | `split_id: currentSplit.split_id`, `scenario`, 숫자 `seed`; S2일 때만 숫자 `target_class` | `deletion_request_id`와 HTTP 201/200 |
| 삭제 상세 | `GET /api/deletion-requests/{id}` | 없음 | 아래 삭제 상세 응답 |
| 이미지 | `GET /api/samples/{sample_id}/image` | 없음 | PNG; 브라우저 이미지 로딩으로 표시 |

목록은 객체로 감싼 `{datasets: [...]}`가 아닌 **배열 자체**다. 클래스 배열의 순서는 0~9 라벨과 대응한다. 요약 `class_counts`의 각 원소는 `{class_id: number, class_name: string, count: number}`다. 분할·삭제의 `class_counts` 계열은 이 객체 배열과 다르게 **숫자 배열**이다.

분할 렌더러에 필요한 최소 형태는 다음과 같다. 해시·ID 예시는 실제 실행 결과가 아니라 형식 설명이다.

```json
{
  "split_id": "split_<해시 앞 16자리>",
  "dataset_id": "cifar10",
  "dataset_version": "v1",
  "seed": 21,
  "manifest_sha256": "<64자리 SHA-256>",
  "checks": {"duplicate_ids": 0, "sizes_ok": true},
  "splits": [
    {"split": "train", "source_split": "train", "count": 10000, "class_counts": [1000,1000,1000,1000,1000,1000,1000,1000,1000,1000]},
    {"split": "validation", "source_split": "train", "count": 2000, "class_counts": [200,200,200,200,200,200,200,200,200,200]},
    {"split": "public_test", "source_split": "test", "count": 2000, "class_counts": [200,200,200,200,200,200,200,200,200,200]},
    {"split": "holdout", "source_split": "test", "count": 500, "class_counts": [50,50,50,50,50,50,50,50,50,50]}
  ]
}
```

삭제 상세에서 읽는 값은 다음과 같다. `episode_samples` 예시는 첫 표본의 형식만 보여 주며 실제 정상 응답은 500개다. S1의 `target_class`는 필드가 존재하는 `null`이어야 현재 조건식과 맞는다.

```json
{
  "deletion_request_id": "cifar10_seed21_S1",
  "dataset_id": "cifar10",
  "split_id": "split_<해시 앞 16자리>",
  "scenario": "S1",
  "scenario_name": "Balanced Random",
  "seed": 21,
  "target_class": null,
  "base_count": 9500,
  "episode_count": 500,
  "base_class_counts": [950,950,950,950,950,950,950,950,950,950],
  "episode_class_counts": [50,50,50,50,50,50,50,50,50,50],
  "checks": {"overlap_ids": 0, "union_equals_train": true, "episode_count_ok": true, "reproduced": true},
  "episode_samples": [{"sample_id": "cifar10_train_000123", "label": 3}]
}
```

현재 서버는 시드 21/42를 지원하고 삭제 시드는 분할 시드와 같아야 하며 S2 대상 클래스는 3만 지원한다. 화면의 숫자 입력에는 범위/정수 제한이 없고 S2 클래스 선택에도 0~9가 모두 표시된다. 화면이 미리 차단하는 조건은 `currentSplit`이 없다는 것뿐이다. 그 밖의 거절은 서버 오류로 표시한다. 실제 서버의 세부 상태 코드와 형식은 Backend README가 기준이다.

## 함수별 처리 순서

| 함수 | 입력 | 처리·반환·부작용 |
| --- | --- | --- |
| `$` | 요소 ID | `document.getElementById(id)` 반환; 요소가 반드시 존재한다는 전제 |
| `api` | 메서드, URL, 선택 본문 | fetch → JSON 파싱 → 실패 시 Error, 성공 시 `{status, data}` |
| `setMsg` | ID, 문자열, 오류 여부 | `textContent` 설정 후 클래스를 `msg` 또는 `msg error`로 교체 |
| `run` | 클릭 버튼, 메시지 ID, 비동기 작업 | 버튼 비활성 → await 작업 → 오류 메시지 → finally 버튼 활성 |
| `className` | 클래스 번호 | **현재 선택 데이터셋**의 `class_names[c]`; 데이터셋을 못 찾으면 `String(c)` |
| `card` | 제목, 값, 선택 값 클래스 | 공통 카드 HTML 문자열 반환; 값에 별도 HTML escaping 없음 |
| `fmt` | 숫자 | `n.toLocaleString("ko-KR")` 문자열 반환 |
| `drawBars` | 대상 요소, 행 배열 | 아래 공통 막대 알고리즘으로 innerHTML 교체 |
| `loadDatasets` | 없음 | 목록 GET → `datasets` 저장 → 선택 option 생성 → `showDatasetInfo()` |
| `showDatasetInfo` | 없음 | 선택 메타데이터 표시 → 대상 클래스 옵션 재생성(3 선택) → 그리드 필터 옵션 재생성 → 요약 숨김 |
| `loadSummary` | 없음 | 대기 메시지 → 선택 데이터셋 GET → 수량 카드와 두 원본 분포 렌더링 → 요약 표시 → 메시지 지움 |
| `showSplit` | 분할 응답, HTTP 상태 | `currentSplit` 저장 → ID 입력 갱신 → 필요 시 선택 데이터셋 맞춤 → 카드·표 렌더링 → 결과 표시 → 상태별 메시지 |
| `createSplit` | 없음 | 진행 메시지 → data-posted 설정 → 선택 데이터셋/v1/숫자 시드 POST → `showSplit()` |
| `getSplit` | 없음 | data-posted 삭제 → ID 입력값 GET → `showSplit()` |
| `createDeletion` | 없음 | 분할 존재 확인 → 본문 구성 → POST → 반환 ID로 `getDeletion()` await |
| `getDeletion` | ID, 선택 안내 문구 | 상세 GET → ID/데이터셋 맞춤 → 카드·분포 생성 → 전체 표본 저장 → 필터와 100장 제한 초기화 → 그리드 생성 → 삭제 결과 표시 |
| `drawGrid` | 없음 | 전체 표본 필터 → 표시 수/버튼 갱신 → 앞 `gridLimit`개 figure를 생성 |

### 카드와 검증 결과

분할 카드의 통과 판단은 `duplicate_ids === 0 && sizes_ok`다. 중복 카드의 색은 중복 수가 0인지로 결정한다. “개수 확인” 문구 자체는 `sizes_ok`만 보지만 색은 앞의 AND 결과를 사용한다. 검사 실패여도 `currentSplit`은 저장되고 후속 삭제 요청 버튼은 그대로 작동한다.

삭제 “필수 데이터 검증” 카드의 통과 판단은 `overlap_ids === 0 && union_equals_train && episode_count_ok`다. 서버의 `checks.reproduced`는 현재 화면에서 이 통과 여부에 포함하지 않고 따로 표시하지도 않는다. Episode 수 카드는 검사 실패 여부와 관계없이 항상 `bad` 색으로 표현한다. S1의 `target_class === null`이면 대상 클래스 카드를 생략한다.

### 공통 막대 알고리즘

`drawBars(el, rows)`의 행 형식은 `{name, values: [{n, color}, ...]}`이다.

1. 각 행의 `values` 합계를 구한다.
2. 모든 행 합계의 최댓값과 1 중 큰 값을 `max`로 둔다.
3. 각 값의 세그먼트 폭을 `n / max * 100`%로 만든다. **각 행을 무조건 100%로 정규화하지 않는다.**
4. 단일 값이면 합계만, 복수 값이면 배열 순서대로 `값 / 값`을 오른쪽 수치로 표시한다.
5. 행마다 이름·트랙·수치의 세 요소를 이어 붙여 대상의 `innerHTML`을 교체한다.

공식 원본 분포는 클래스의 개수 하나와 accent 색을 사용한다. 삭제 분포는 클래스 0~9마다 Base를 첫 세그먼트, Episode를 두 번째 세그먼트로 사용한다. Base/Episode 클래스 배열은 같은 순서·길이라는 전제다.

### 이미지 필터와 더 보기

`episodeSamples` 전체를 서버 상세 응답에서 한 번 받는다. `grid-filter.value === ""`이면 전체를 사용하고, 아니면 `im.label === Number(filter)`로 필터링한다. 따라서 API `label`은 숫자여야 하며 문자열 `"3"`은 숫자 3 필터와 일치하지 않는다.

필터링한 배열을 `shown`이라고 할 때 개수는 `min(gridLimit, shown.length) / shown.length`다. `shown.length <= gridLimit`이면 더 보기 버튼을 숨긴다. `shown.slice(0, gridLimit)`만 원래 응답 순서대로 렌더링한다. 더 보기는 네트워크 목록 요청 없이 `gridLimit += 100` 후 전체 그리드 HTML을 다시 만든다. 필터 변경은 제한을 100으로 되돌린다.

각 표본은 `<figure>` 안의 `<img loading="lazy">`와 `<figcaption>`이다. 이미지 URL은 `/api/samples/${sample_id}/image`, alt는 sample_id, 캡션은 `label · 현재 데이터셋 클래스명`, 줄바꿈, sample_id다. lazy loading은 브라우저가 각 이미지 로드 시점을 결정하며 정확히 100장 모두가 즉시 다운로드된다는 뜻은 아니다. 이미지 오류 전용 대체 요소나 JavaScript 오류 처리는 없다.

## 이벤트와 상태 전이

| 이벤트 | 호출 | 메시지 영역·상태 변화 |
| --- | --- | --- |
| 스크립트 시작 | `loadDatasets()` | 초기 오류는 `msg-summary` |
| `dataset` change | `showDatasetInfo()` | 메타데이터·클래스 옵션 갱신, 요약만 숨김 |
| `btn-summary` click | `run(button, "msg-summary", loadSummary)` | 클릭한 버튼만 잠금 |
| `btn-split` click | `run(button, "msg-split", createSplit)` | 성공하면 현재 분할 저장 |
| `btn-split-get` click | `run(button, "msg-split", getSplit)` | 성공하면 현재 분할 저장 |
| `btn-del` click | `run(button, "msg-del", createDeletion)` | 등록 POST 뒤 상세 GET까지 같은 버튼 잠금 |
| `btn-del-get` click | `run(button, "msg-del", () => getDeletion(del-id))` | 기존 삭제 상세 표시 |
| `scenario` change | `target-wrap`의 hidden 토글 | S2일 때 대상 클래스 표시; 이미 표시된 결과는 유지 |
| `grid-filter` change | `gridLimit=100`, `drawGrid()` | 새 목록 API 호출 없음 |
| `btn-more` click | `gridLimit+=100`, `drawGrid()` | 새 목록 API 호출 없음 |

정상 사용 흐름은 목록 로드 → 필요하면 공식 요약 조회 → 시드 21 또는 42 분할 만들기 → 동일한 삭제 시드로 S1 또는 클래스 3의 S2 등록 → 카드/분포/삭제 표본 확인이다. 기존 분할 ID 조회는 생성 단계를 대체할 수 있다. 삭제 ID 직접 조회는 그 분할을 `currentSplit`으로 설정하는 단계를 대체하지 않는다.

POST의 201은 새 등록 메시지, 200은 같은 설정 결과 재사용 메시지로 구분한다. 생성 후 삭제 상세 GET이 실패하면 서버에는 이미 등록됐더라도 화면에는 오류가 표시될 수 있다. UI가 서버 트랜잭션을 취소하는 기능은 없다.

## 현재 제약과 재구현 시 구분할 사항

이 항목은 이번 주석·문서 작업에서 동작을 수정하지 않고 기록한 내용이다.

1. 데이터셋을 바꿔도 `currentSplit`, `episodeSamples`, 기존 분할·삭제 결과는 초기화하지 않는다. 예를 들어 CIFAR-10 분할 조회 후 SVHN을 선택해도 삭제 생성은 여전히 메모리의 CIFAR-10 분할 ID를 보낸다. 클래스명 표시도 현재 선택값에 의존하므로 이전 표본과 어긋날 수 있다.
2. API 작업 중에는 해당 버튼만 잠근다. 데이터셋 변경이나 다른 버튼 클릭을 막지 않고 AbortController/요청 번호/응답 데이터셋 검사가 없어 늦게 도착한 응답이 현재 화면을 덮을 수 있다. 원본 요약 조회 중 데이터셋을 바꾸는 경우가 한 예다.
3. 조회 결과를 표시해도 시드·시나리오·대상 클래스 입력을 응답 값으로 모두 동기화하지 않는다. 다른 시드의 분할을 불러온 뒤 삭제 시드 입력이 21로 남아 있으면 현재 서버에서 시드 불일치 오류가 날 수 있다.
4. 삭제 상세 조회는 `currentSplit` 또는 분할 ID 입력을 변경하지 않는다. 직접 불러온 삭제 요청의 분할과 이후 생성에 쓰이는 분할이 다를 수 있다.
5. 프런트엔드에는 ID 존재 여부·숫자 범위·정수 여부 사전 검증이 없다. 숫자 입력은 `Number()`로 바꾸며 빈 문자열은 0, 유효하지 않은 수는 JSON 직렬화에서 null이 될 수 있다. GET ID를 trim하거나 URL 인코딩하지 않는다.
6. 기존 성공 결과는 후속 오류가 나도 자동으로 숨기지 않는다. 메시지만 오류로 바뀌어 이전 결과가 함께 남을 수 있다. 새 분할 성공도 이전 삭제 결과를 숨기지 않는다.
7. 화면의 S2 대상 클래스 선택은 0~9를 제공하지만 Backend는 3만 허용한다. 자동 다운로드 안내와 삭제 ID placeholder에도 현재 서버와 다른 이전 표현이 남아 있다.
8. `card()`, 옵션, 표, 막대, 그리드 등에서 `innerHTML`과 템플릿 문자열을 사용하고 별도 escape를 수행하지 않는다. 현재 서버의 제어된 메타데이터·ID·수치 형식을 전제로 하며 임의 외부 문자열을 넣는 용도로 확장한 구현은 아니다.
9. 서버 응답의 `schema_version`, `reproduced`, 파일 해시 전체, DB 저장 시각은 화면에서 모두 표시하지 않는다. 숨겨진 필드가 없다고 가정하여 API 스키마를 축소하지 않는다.

“동일 구현”이 목표라면 현재 상태 전이와 API 계약을 기준으로 재현하고, 위 제약을 고치는 작업은 별도의 변경으로 구분한다. 예를 들어 데이터셋 변경 시 결과를 지우는 편이 사용성에는 도움이 되더라도 현재 코드와 같은 상태 전이는 아니다.

## 재구현 확인 절차

자동화 검사를 새로 추가한 목록이 아니라 현재 화면의 수동 확인 기준이다. 실제 원본과 서버가 준비된 환경에서 수행한다.

1. `/`를 열면 세 단계가 나타나고 데이터셋 옵션이 CIFAR-10/SVHN 순서로 채워지는지 확인한다. 요약·분할·삭제 결과와 S2 클래스 입력은 처음에 숨겨져 있어야 한다.
2. 요약을 누르면 공식 원본의 전체 수와 Train/Test 분포가 나오고, 분할 수량인 10,000/2,000/2,000/500과 혼동되지 않는지 확인한다.
3. 시드 21의 분할을 생성해 ID가 표시되고 각 클래스 수량이 서버 응답과 같은지 확인한다. 같은 설정을 다시 보내면 200 재사용 안내가 나타나야 한다.
4. S1과 동일 시드로 등록하면 Episode 500, Base 9,500, 클래스별 50/950을 표시해야 한다. S2 클래스 3은 Episode 클래스 3에 500, Base 클래스 3에 500, 나머지 Base에 각 1,000을 표시해야 한다.
5. 상세 첫 표시가 100/500이며, 더 보기 후 200/500, 필터 변경 후 100 한도로 초기화되는지 확인한다. S1 특정 클래스는 50/50이므로 더 보기 버튼이 없어야 한다.
6. 존재하는 분할·삭제 ID를 직접 조회하고 해당 결과가 렌더링되는지 확인한다. 존재하지 않는 ID는 해당 구역에 오류를 표시하며 이미 보이는 성공 결과는 유지된다.
7. 원본이 없는 서버, 시드 불일치, S2 대상 클래스 3 이외 입력의 오류가 `run()`을 통해 표시되고 클릭 버튼이 다시 활성화되는지 확인한다.
8. 코드 주석만 바꾼 작업은 HTML 속성·텍스트·CSS 선언·JS 실행문이 달라지면 안 된다. 화면의 새 기능을 구현하거나 위 제약을 고치려면 별도의 동작 변경으로 검토한다.
