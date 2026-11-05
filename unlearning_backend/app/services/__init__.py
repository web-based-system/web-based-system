"""서비스 계층.

API(app/api/*)는 이 모듈들의 함수만 호출합니다. 팀원이 실제 코드를 붙일 때는
API를 건드리지 않고 아래 파일의 함수 내용만 바꾸면 됩니다.

- data_service.py        (A) 데이터셋 로딩, 분할, 삭제 요청  ← 실제 구현 완료
- model_service.py       (B) CNN 학습, Early/Late 학습 이력, 예측  ← MOCK
- unlearning_service.py  (B) M0~M4 Unlearning, 지표 계산        ← MOCK
- holdout_service.py     (A/B) Holdout 예측(MOCK) / 정답 대조 평가(실제 구현)
- export_service.py      (C) 실험 결과 내보내기                  ← 실제 구현
- mock.py                결정적(같은 입력 → 같은 값) 가짜 값 생성기
"""
