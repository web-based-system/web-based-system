"""C worker가 사용할 A Step 2 진입점 모음. HTTP/DB 객체를 만들지 않는다."""

from .step2_metrics import evaluate, read_prediction_file
from .step2_validation import (
    compare_state_dicts, validate_m1, validate_memory_bank,
    validate_prediction_records,
)


def evaluate_backend(config, inputs, output_dir, on_progress=None):
    """팀 NPZ 확률의 제한 범위 평가. 추가 의존성은 호출 시 읽는다."""
    from .step2_backend import evaluate_backend as implementation
    return implementation(config, inputs, output_dir, on_progress)


def export_backend_predictions(config, inputs, output_dir, on_progress=None):
    """팀 CNN으로 A의 전체 명단과 이웃을 추론해 canonical 자료를 내보낸다."""
    from .step2_backend_export import export_backend_predictions as implementation
    return implementation(config, inputs, output_dir, on_progress)

__all__ = [
    "evaluate", "read_prediction_file", "compare_state_dicts", "validate_m1",
    "validate_memory_bank", "validate_prediction_records",
    "evaluate_backend", "export_backend_predictions",
]
