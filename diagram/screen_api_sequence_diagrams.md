# 화면별 API 연동 시퀀스 다이어그램

웹 시스템의 9개 화면(및 요소별 검증 Ablation)이 Flask 백엔드 API, 백그라운드 워커, SQLite DB·파일 저장소와 어떻게 통신하는지 정리한 시퀀스 다이어그램입니다.

---

## 화면별 주요 API 요약

| # | 화면 (경로) | 템플릿 | 핵심 API 엔드포인트 |
| :-: | :--- | :--- | :--- |
| 1 | 데이터 준비 (`/`) | `index.html` | `GET /api/datasets/`, `POST /api/splits/generate`, `POST /api/deletion-requests/`, `PUT /api/library/split-nickname/{id}` |
| 2 | 삭제 실험 (`/experiments`) | `experiments.html`, `_ablation.html` | `POST /api/experiments/`, `GET /api/jobs/{id}`, `GET /api/experiments/{id}/{history,metrics,samples}`, `POST /api/ablations/` |
| 3 | 결과 비교 (`/compare`) | `compare.html` | `GET /api/library/?kind=experiment`, `GET /api/experiments/{id}/{history,metrics}`, `GET /api/improvements/compare` |
| 4 | 이미지별 결과 · 실패 사례 (`/cases`) | `cases.html` | `GET /api/cases/criteria`, `GET /api/cases/{exp_id}`, `GET /api/cases/{exp_id}/{sample_id}`, `GET /api/samples/{id}/image` |
| 5 | 모델 개선 (`/improve`) | `improve.html` | `POST /api/models/train`, `GET /api/jobs/{id}`, `GET /api/models/{id}`, `GET /api/model-links/`, `GET /api/baselines/`, `GET /api/improvements/compare` |
| 6 | Unlearning 개선 (`/unlearning-improve`) | `unlearning_improve.html` | `GET /api/unlearning-methods/presets`, `POST /api/unlearning-methods/`, `POST /api/unlearning`, `GET /api/experiments/{id}/metrics` |
| 7 | 최종 평가 (`/holdout`) | `holdout.html` | `GET /api/holdout/options`, `POST /api/holdout/finalize`, `POST /api/holdout/predict`, `POST /api/holdout/evaluate`, `POST /api/holdout/evaluations/{id}/mia` |
| 8 | 내보내기 (`/export`) | `export.html` | `GET /api/export/options`, `POST /api/export/`, `GET /api/export/{export_id}` |
| 9 | 저장소 (`/library`) | `library.html` | `GET /api/library/`, `PATCH /api/library/{item_id}`, `DELETE /api/{splits,deletion-requests,models,experiments}/{id}` |

---

## 1. 데이터 준비 (`/`)

```mermaid
sequenceDiagram
    actor User as 사용자
    participant UI as 데이터 준비 (index.html)
    participant API as Flask API (app.py)
    participant DB as SQLite / 파일

    User->>UI: 페이지 접속
    UI->>API: GET /api/datasets/
    API-->>UI: 데이터셋 목록 (CIFAR-10, SVHN)

    rect rgb(245, 249, 255)
        Note over User,DB: 1단계 · 데이터 나누기
        User->>UI: 데이터셋·시드·별명 입력 후 분할 생성
        UI->>API: POST /api/splits/generate
        API->>DB: Train / Val / Test / Holdout 분할 저장
        API-->>UI: 201 { split_id, counts }
        opt 별명 입력 시
            UI->>API: PUT /api/library/split-nickname/{split_id}
            API->>DB: 분할 닉네임 저장
            API-->>UI: 200 OK
        end
    end

    rect rgb(255, 250, 242)
        Note over User,DB: 2단계 · 지울 데이터 고르기
        User->>UI: 삭제 방식(고르게 / 한 종류 집중) 선택 후 생성
        UI->>API: POST /api/deletion-requests/
        API->>DB: Episode / Base 인덱스 저장
        API-->>UI: 201 { deletion_request_id, summary }
        UI->>API: GET /api/samples/{sample_id}/image
        API-->>UI: 지울 이미지 미리보기 (PNG)
    end
```

---

## 2. 삭제 실험 (`/experiments`) + 요소별 검증 (Ablation)

```mermaid
sequenceDiagram
    actor User as 사용자
    participant UI as 삭제 실험 (experiments.html)
    participant API as Flask API (app.py / ablation_api.py)
    participant Worker as 백그라운드 스레드
    participant DB as SQLite / artifacts

    rect rgb(245, 249, 255)
        Note over User,DB: 새 실험 실행 (비동기 작업)
        User->>UI: 분할·삭제 요청·(Base 모델·맞춤 삭제 방법) 선택 후 [실험 실행]
        UI->>API: POST /api/experiments/
        API->>DB: Experiment & Job(queued) 생성
        API->>Worker: 실험 스레드 시작 (Early/Late + 삭제 방법 실행)
        API-->>UI: 202 { experiment_id, job_id }
        Note right of UI: localStorage에 실행 중 ID 저장 + 오른쪽 진행률 카드 표시

        loop 1.5초 간격 폴링 (다른 화면 다녀와도 이어서 폴링)
            UI->>API: GET /api/jobs/{job_id}
            API-->>UI: { status, progress: { stage, percent, message } }
            UI-->>User: 진행률 바·단계 메시지 갱신
        end
        Worker->>DB: metrics.json, history.json, predictions.npz 저장 및 Job succeeded
    end

    rect rgb(244, 251, 246)
        Note over User,DB: 결과 로딩 (학습 이력 · 삭제 결과 비교 · 이미지별 변화)
        UI->>API: GET /api/experiments/{exp_id}
        UI->>API: GET /api/experiments/{exp_id}/history
        UI->>API: GET /api/experiments/{exp_id}/metrics
        API-->>UI: 실험 정보 · Step별 학습 이력 · 성능/비용 지표
        UI-->>User: 학습 이력 차트 + 2×3 성능/비용 그룹 차트 렌더링

        User->>UI: [이미지별 변화] 탭 또는 필터 변경
        UI->>API: GET /api/experiments/{exp_id}/samples?history=...&method=...
        API-->>UI: 샘플별 예측 변화 목록
        UI->>API: GET /api/samples/{sample_id}/image
        API-->>UI: 이미지 표시
    end

    opt 맞춤 삭제 방법 ID가 있는 실험 — 요소별 검증 (Ablation)
        User->>UI: [요소별 검증] 탭 → [Ablation 실행]
        UI->>API: POST /api/ablations/
        API->>Worker: 전체 적용 vs 이력 제거 비교 실행
        API-->>UI: 202 { ablation_id, job_id }
        loop 완료까지 폴링
            UI->>API: GET /api/jobs/{job_id}
            API-->>UI: 진행률 반환
        end
        UI->>API: GET /api/ablations/{ablation_id}
        API-->>UI: 전체 적용 vs 이력 제거 지표·차이표 반환
    end
```

---

## 3. 결과 비교 (`/compare`)

```mermaid
sequenceDiagram
    actor User as 사용자
    participant UI as 결과 비교 (compare.html)
    participant API as Flask API (app.py / library_api.py)

    User->>UI: 페이지 접속
    UI->>API: GET /api/library/?kind=experiment
    API-->>UI: 실험 목록 및 표시 이름(닉네임/자동 이름)

    loop 비교할 실험 여러 개 담기
        User->>UI: 실험 선택 후 [실험 추가]
        UI->>API: GET /api/experiments/{exp_id}
        UI->>API: GET /api/experiments/{exp_id}/metrics
        UI->>API: GET /api/experiments/{exp_id}/history
        API-->>UI: 실험 설정 · 성능/비용 지표 · Step별 이력
        UI-->>User: 2×3 그룹 차트 · 지표 표 · 기준 실험 대비 Δ 증감표 즉시 갱신
    end

    User->>UI: 학습 시점 / 삭제 방법 / 기준 실험 / 기준 집합 필터 변경
    UI-->>User: 브라우저 내 데이터로 차트·증감표·클래스별/Step별 추이 즉시 재계산
```

---

## 4. 이미지별 결과 · 실패 사례 (`/cases`)

```mermaid
sequenceDiagram
    actor User as 사용자
    participant UI as 이미지별 결과 (cases.html)
    participant API as Flask API (cases_api.py)

    User->>UI: 페이지 접속
    UI->>API: GET /api/cases/criteria
    API-->>UI: 실패/성공 판정 기준 및 정렬 옵션

    User->>UI: 실험 · 학습 시점 · 삭제 방법 · 필터 선택 후 [불러오기]
    UI->>API: GET /api/experiments/{exp_id}/metrics
    UI->>API: GET /api/cases/{exp_id}?history=...&method=...&subset=...
    API-->>UI: 판정 요약(성공/실패/부작용) 및 이미지 목록
    UI->>API: GET /api/samples/{sample_id}/image
    API-->>UI: 썸네일 이미지 렌더링

    User->>UI: 특정 이미지 클릭 (4. 이미지 자세히 보기)
    UI->>API: GET /api/cases/{exp_id}/{sample_id}?history=...&method=...
    API-->>UI: 클래스별 확률 · 삭제 방법별 비교 · 학습 이력 · 메모리 유사 이미지
    UI-->>User: 2×2 그리드로 상세 분석 표시
```

---

## 5. 모델 개선 (`/improve`)

```mermaid
sequenceDiagram
    actor User as 사용자
    participant UI as 모델 개선 (improve.html)
    participant API as Flask API (improve_api.py / library_api.py)
    participant Worker as 백그라운드 스레드

    User->>UI: 페이지 접속
    UI->>API: GET /api/library/?kind=model
    API-->>UI: 전체 학습 모델 목록 (전체 모델 비교 표 + 검색/정렬)

    rect rgb(245, 249, 255)
        Note over User,Worker: 새 모델 학습
        User->>UI: CNN 구조·Optimizer·lr·증강·조기 종료 설정 후 [학습 시작]
        UI->>API: POST /api/models/train
        API->>Worker: CNN 학습 스레드 시작
        API-->>UI: 202 { model_id, job_id }
        loop 1.5초 간격 폴링
            UI->>API: GET /api/jobs/{job_id}
            API-->>UI: 에폭별 진행률 반환
        end
        UI->>API: GET /api/library/?kind=model
        API-->>UI: 전체 모델 비교 표 갱신
    end

    rect rgb(244, 251, 246)
        Note over User,API: 모델끼리 비교 & Gap · MIA 보기
        User->>UI: 전체 모델 표에서 [담기] 또는 사이드바에서 모델 추가
        UI->>API: GET /api/models/{model_id}
        UI->>API: GET /api/models/?split_id={split_id}
        UI->>API: GET /api/model-links/?model_ids=...
        UI->>API: GET /api/baselines/
        API-->>UI: 에폭별 학습 곡선 · 연결된 실험 · 공개 기준 결과
        UI-->>User: 모델 지표 표 · Accuracy 막대 · 학습 곡선 · 학습 시간 대비 성능 표시

        opt 연결된 삭제 실험이 있을 때 [Gap · MIA 보기] 클릭
            UI->>API: GET /api/improvements/compare?experiment_ids=...
            API-->>UI: 모델별 삭제 실험 Gap · MIA 비교 데이터
        end
    end
```

---

## 6. Unlearning 개선 (`/unlearning-improve`)

```mermaid
sequenceDiagram
    actor User as 사용자
    participant UI as Unlearning 개선 (unlearning_improve.html)
    participant API as Flask API (m4_api.py / app.py)
    participant Worker as 백그라운드 스레드

    User->>UI: 페이지 접속
    UI->>API: GET /api/unlearning-methods/presets
    UI->>API: GET /api/unlearning-methods/
    API-->>UI: 기본 프리셋 목록 · 만든 맞춤 삭제 방법 목록

    rect rgb(245, 249, 255)
        Note over User,API: 1. 맞춤 삭제 방법 만들기
        User->>UI: 앞쪽 노출 / 뒤쪽 노출(lr, steps, 복원) 설정 후 [만들기]
        UI->>API: POST /api/unlearning-methods/
        API-->>UI: 201 { unlearning_method_id }
        UI->>API: GET /api/unlearning-methods/
        API-->>UI: 갱신된 방법 목록 (자동으로 [만든 방법 목록] 탭 전환)
    end

    rect rgb(255, 250, 242)
        Note over User,Worker: 2. 끝난 실험에 맞춤 삭제 시험 실행
        User->>UI: 실험 ID · 맞춤 삭제 방법 ID · 학습 시점 선택 후 [시험 실행]
        UI->>API: POST /api/unlearning
        API->>Worker: M4 Unlearning 백그라운드 실행
        API-->>UI: 202 { unlearning_id, job_id }
        loop 1.5초 간격 폴링
            UI->>API: GET /api/jobs/{job_id}
            API-->>UI: 진행률 반환
        end
        UI->>API: GET /api/experiments/{exp_id}/metrics
        API-->>UI: 삭제 전 · 기본 재학습 · 맞춤 삭제 지표
        UI-->>User: 분기 배지 · Delta KPI 4종 · 2×3 그룹 차트 · Baseline 대비 차이 표 렌더링
    end
```

---

## 7. 최종 평가 (`/holdout`)

```mermaid
sequenceDiagram
    actor User as 사용자
    participant UI as 최종 평가 (holdout.html)
    participant API as Flask API (holdout_api.py)
    participant Worker as 백그라운드 스레드

    User->>UI: 페이지 접속
    UI->>API: GET /api/holdout/options
    UI->>API: GET /api/holdout/evaluations
    API-->>UI: 평가 가능한 실험 목록 · 이전 최종 평가 기록

    User->>UI: 실험 · 학습 시점 · 방법 선택
    UI->>API: GET /api/holdout/files/{split_id}
    API-->>UI: Holdout 이미지·정답 파일 무결성 상태 (정답 비공개)

    rect rgb(245, 249, 255)
        Note over User,Worker: 3단계 격리 최종 평가 실행
        User->>UI: 경고 동의 체크 후 [최종 평가 실행]
        UI->>API: POST /api/holdout/finalize
        API->>Worker: ① 모델 재현 확정 및 해시 저장
        API-->>UI: 202 { finalization_id, job_id }
        loop 확정 완료까지 폴링
            UI->>API: GET /api/jobs/{job_id}
            API-->>UI: 진행 상태 반환
        end

        UI->>API: POST /api/holdout/predict
        API-->>UI: 201 { predictions_id } (② 정답 없이 예측 CSV 생성)

        UI->>API: POST /api/holdout/evaluate
        API-->>UI: 201 { evaluation_id, result } (③ 해시 검증 후 정답 대조)

        UI->>API: GET /api/experiments/{exp_id}/metrics
        UI->>API: POST /api/holdout/evaluations/{evaluation_id}/mia
        API-->>UI: 실험 비용 지표 + Holdout 기준 MIA ROC-AUC
        UI-->>User: Holdout KPI + 2×3 성능/비용 그룹 차트 + 상세 표 표시
    end
```

---

## 8. 내보내기 (`/export`)

```mermaid
sequenceDiagram
    actor User as 사용자
    participant UI as 내보내기 (export.html)
    participant API as Flask API (export_api.py)

    User->>UI: 페이지 접속
    UI->>API: GET /api/export/options
    API-->>UI: 내보낼 수 있는 분할·삭제 요청·실험 목록

    User->>UI: 대상 및 포함 항목 선택 후 [ZIP 만들기]
    UI->>API: POST /api/export/
    API-->>UI: 201 { export_id, files, size }

    User->>UI: [내려받기] 클릭
    UI->>API: GET /api/export/{export_id}
    API-->>User: 분할·정답·예측·설정 ZIP 파일 다운로드
```

---

## 9. 저장소 (`/library`)

```mermaid
sequenceDiagram
    actor User as 사용자
    participant UI as 저장소 (library.html)
    participant API as Flask API (library_api.py / app.py)
    participant DB as SQLite / artifacts

    User->>UI: 페이지 접속
    UI->>API: GET /api/library/
    API->>DB: DB 자동 동기화 + 항목별 요약·자동 이름 계산
    API-->>UI: 분할+삭제 / 모델 / 실험 / 맞춤 삭제 방법 전체 목록

    opt 별명(닉네임) 저장
        User->>UI: 이름 수정 후 [저장]
        UI->>API: PATCH /api/library/{item_id}
        API->>DB: nickname 업데이트
        API-->>UI: 200 OK
    end

    opt 모델 학습 곡선 비교 (체크박스 선택)
        User->>UI: 모델 탭에서 모델 여러 개 체크
        UI->>API: GET /api/models/{model_id}
        API-->>UI: 에폭별 Train/Val Accuracy·Loss 곡선 데이터
        UI-->>User: 하단 학습 곡선 차트 렌더링
    end

    opt 항목 및 파일 안전 삭제
        User->>UI: [삭제] 클릭 및 확인
        UI->>API: DELETE /api/{splits | deletion-requests | models | experiments}/{id}
        API->>DB: DB 레코드 및 연결된 체크포인트·결과 파일 정리
        API-->>UI: 200 { deleted, cleanup }
        UI->>API: GET /api/library/
        API-->>UI: 갱신된 목록 재표시
    end
```
