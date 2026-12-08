# 현재 코드의 시퀀스 다이어그램 (Step 1~3)

기준: GitHub `web-based-system/web-based-system` main (PR #13까지 머지, 2026-11-16).
참여자: 사용자 / 화면(`frontend/templates/*.html`) / API(`backend/app.py`, flask-restx) / Job(백그라운드 스레드) / 저장소(SQLite DB, `data/`, `artifacts/`).

## seq1 · ① Step 1 (화면 /): 데이터셋 확인 → 분할 생성 → 삭제 요청 저장

```mermaid
sequenceDiagram
    autonumber
    actor U as 사용자
    participant S as 화면 /
    participant A as API (app.py)
    participant P as data_pipeline
    participant D as 저장소 (DB · data/)
    U->>S: 화면 열기
    S->>A: GET /api/datasets/
    A-->>S: 데이터셋 목록 (cifar10, svhn)
    U->>S: [요약 보기]
    S->>A: GET /api/datasets/{id}/summary
    A->>D: data/raw 읽기
    A-->>S: Train/Test 개수, 클래스별 개수 (원본 없으면 503)
    U->>S: 시드 입력 + [분할 만들기]
    S->>A: POST /api/splits/generate
    alt 같은 데이터셋·시드 분할이 이미 있음
        A-->>S: 200 기존 분할
    else 처음
        A->>P: split_dataset.py → create_episode.py 실행
        P->>D: 분할 파일 저장 (data/ 또는 data/api_runs/seed{n}/)
        A->>D: Split 행 저장
        A-->>S: 201 split_id, 집합별 개수
    end
    U->>S: 시나리오(S1/S2), 삭제 시드 + [삭제 요청 저장]
    S->>A: POST /api/deletion-requests/
    A->>D: DeletionRequest 저장
    A-->>S: deletion_request_id (예: cifar10_seed21_S1)
    S->>A: GET /api/deletion-requests/{id}
    A-->>S: Base 9,500 / Episode 500, 클래스별 개수, 대상 목록
    U->>S: [더 보기]
    loop 이미지마다
        S->>A: GET /api/samples/{sample_id}/image
        A-->>S: PNG
    end
```

> 2026-12: 따로 있던 화면 `/predictions` 는 없앴습니다. seq2(M0 학습)·seq4(M1)는 `/experiments` 의 "실험 실행" 안에서 함께 일어나고 (seq5), seq3 은 `/experiments` ② "실험 전 미리 보기"에서 같은 API 로 일어납니다. 아래 그림의 "화면 /predictions"는 그렇게 읽으면 됩니다.

## seq2 · ② Step 2 (화면 /predictions): M0 CNN 학습 → Memory Bank 생성

```mermaid
sequenceDiagram
    autonumber
    actor U as 사용자
    participant S as 화면 /predictions
    participant A as API (app.py)
    participant J as Job 스레드
    participant D as 저장소 (DB · artifacts/)
    U->>S: 삭제 요청 ID + epochs + [M0 학습 시작]
    S->>A: GET /api/deletion-requests/{id}
    A-->>S: split_id
    S->>A: POST /api/models/train
    A->>D: TrainedModel, Job 행 저장
    A->>J: start_job(train_work)
    A-->>S: 202 model_id, job_id
    J->>D: loading_data: Base 9,500장 읽기
    J->>J: training: cnn.train_m0 (epoch마다 진행률)
    J->>D: artifacts/models/{id}/base.pt
    J->>J: memory_bank: Base 1,000 + Episode 500 특징 추출
    J->>D: artifacts/models/{id}/bank.npz, Job=succeeded
    loop 1.5초마다, 끝날 때까지
        S->>A: GET /api/jobs/{job_id}
        A-->>S: status, progress {stage, percent}
    end
    S->>A: GET /api/models/{model_id}
    A-->>S: 정확도, Memory Bank 개수 카드
```

## seq3 · ③ Step 2 (화면 /predictions): 이미지 하나를 골라 CNN · k-NN · 결합 예측 보기

```mermaid
sequenceDiagram
    autonumber
    actor U as 사용자
    participant S as 화면 /predictions
    participant A as API (app.py)
    participant D as 저장소 (artifacts/)
    U->>S: Episode/Base 탭
    loop 격자 이미지마다
        S->>A: GET /api/samples/{id}/image
    end
    U->>S: 이미지 클릭 (또는 sample_id 입력 + [예측 보기])
    S->>A: GET /api/predictions/{sample_id}?model_id=
    A->>D: base.pt, bank.npz (M1 후면 bank_after_m1.npz도)
    A->>A: CNN 확률 + k-NN 확률 → 결합 0.8×CNN + 0.2×k-NN
    A-->>S: before {cnn, knn+neighbors, combined}, after (M1 전이면 null)
    S->>S: 클래스별 확률 막대, 최근접 이웃 5개 표시
    loop 이웃 5개
        S->>A: GET /api/samples/{id}/image
    end
```

## seq4 · ④ Step 2 (화면 /predictions): M1 실행으로 Memory Bank에서 Episode 삭제 → 삭제 전후 비교

```mermaid
sequenceDiagram
    autonumber
    actor U as 사용자
    participant S as 화면 /predictions
    participant A as API (app.py)
    participant J as Job 스레드
    participant D as 저장소 (DB · artifacts/)
    U->>S: [M1 실행 (Episode 삭제)]
    S->>A: POST /api/unlearning {model_id, method: M1}
    alt 이미 M1 했거나 학습 미완료
        A-->>S: 409
    else
        A->>D: UnlearningRun, Job 저장
        A->>J: start_job(m1_work)
        A-->>S: 202 unlearning_id, job_id
    end
    J->>D: delete: bank.npz에서 Episode 삭제 → bank_after_m1.npz
    J->>J: predict: Episode 500 + Public Test 2,000 삭제 전후 예측
    J->>D: artifacts/unlearning/{id}/predictions.npz, CNN sha256 그대로인지 확인
    loop 1.5초마다
        S->>A: GET /api/jobs/{job_id}
    end
    S->>A: GET /api/models/{model_id}
    A-->>S: Bank Base 1,000 / Episode 0, 전후 정확도, 검증 결과
    S->>A: GET /api/predictions/{골라둔 sample_id}?model_id=
    A-->>S: before / after 비교
```

## seq5 · ⑤ Step 3 (화면 /experiments): 실험 실행 (Early/Late/Reference 학습 → 체크포인트 → M1~M3 → Gap · MIA)

```mermaid
sequenceDiagram
    autonumber
    actor U as 사용자
    participant S as 화면 /experiments
    participant A as API (app.py)
    participant J as Job 스레드 (history.py)
    participant D as 저장소 (DB · artifacts/)
    U->>S: split_id, 삭제 요청 ID, (선택) model_id, 시드, mock/research + [실험 실행]
    S->>A: POST /api/experiments/
    opt model_id 없음
        A->>J: Base 학습 Job 먼저 (②와 같음, mock=1 epoch)
    end
    A->>D: Experiment, Job 저장
    A->>J: start_job(experiment_work)
    A-->>S: 202 experiment_id, job_id
    J->>D: loading_data: 배치 일정 batches.npz
    loop early, late, r_early, r_late
        J->>J: training: base.pt에서 200 Step
        J->>D: Step 0/40/100/160/200 체크포인트
    end
    J->>J: evaluate: Step별 Loss·Accuracy·Gap
    loop Early, Late × M1, M2, M3
        J->>J: unlearning: 방법 실행 → Gap, MIA, 비용
    end
    J->>D: predictions.npz, history.json, metrics.json, Job=succeeded
    loop 1.5초마다
        S->>A: GET /api/jobs/{job_id}
        A-->>S: progress (training → evaluate → unlearning)
    end
    S->>A: GET /api/experiments/{id}
    A-->>S: 실험 정보 (이어서 ⑥)
```

## seq6 · ⑥ Step 3 (화면 /experiments): 끝난 실험의 학습 이력 · 지표 · 이미지별 변화 조회

```mermaid
sequenceDiagram
    autonumber
    actor U as 사용자
    participant S as 화면 /experiments
    participant A as API (app.py)
    participant D as 저장소 (artifacts/experiments/{id})
    Note over U,S: ⑤가 끝났거나 실험 ID + [ID로 불러오기]
    par
        S->>A: GET /api/experiments/{id}/history
        A->>D: history.json
        A-->>S: runs[], checkpoints (끝나기 전이면 409)
    and
        S->>A: GET /api/experiments/{id}/metrics
        A->>D: metrics.json
        A-->>S: rows[] (accuracy, gap, mia, cost)
    end
    S->>S: 학습 이력 그래프, Accuracy 막대, 비용-Gap 산점도, MIA ROC, 비교표
    U->>S: 체크박스·슬라이더·행 클릭·[비교표 CSV 저장]
    S->>S: API 호출 없이 다시 그림 / CSV 내려받기
    U->>S: history, method, subset, sort + [불러오기] / [이전]·[다음]
    S->>A: GET /api/experiments/{id}/samples?history=&method=&subset=&sort=&offset=
    A->>D: predictions.npz
    A-->>S: items[], total
    loop 행마다
        S->>A: GET /api/samples/{id}/image
    end
```

## seq7 · ⑦ Step 3 (Swagger /api/docs): 끝난 실험에 M1~M3를 설정만 바꿔 다시 실행

```mermaid
sequenceDiagram
    autonumber
    actor U as 사용자
    participant W as Swagger /api/docs
    participant A as API (app.py)
    participant J as Job 스레드
    participant D as 저장소 (DB · artifacts/)
    U->>W: POST /api/unlearning {experiment_id, history, method, 설정}
    W->>A: 요청
    alt 실험 없음 / 미완료 / history가 early·late 아님
        A-->>W: 400 / 409
    else
        A->>D: ExperimentRun, Job 저장
        A->>J: start_job(experiment_method_work)
        A-->>W: 202 run_id (unl_...), job_id
    end
    J->>D: 실험의 predictions.npz, 체크포인트 읽기
    J->>J: 그 history에 method 다시 실행
    J->>D: row.json, predictions.npz
    U->>W: GET /api/jobs/{job_id} (succeeded 확인)
    U->>W: GET /api/experiments/{id}/samples?run_id=unl_...
    W->>A: 요청
    A-->>W: 그 실행의 이미지별 전후 예측
```
