class ApiError(Exception):
    """API에서 JSON 에러로 변환되는 예외."""

    def __init__(self, message, status=400, code="bad_request", details=None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.details = details


def not_found(what, id_):
    return ApiError(f"{what} '{id_}'을(를) 찾을 수 없습니다.", 404, "not_found")


def require(body, *fields):
    missing = [f for f in fields if body.get(f) in (None, "")]
    if missing:
        raise ApiError(f"필수 필드가 없습니다: {', '.join(missing)}", 400, "missing_fields", {"missing": missing})
