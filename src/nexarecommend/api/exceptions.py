"""Public API errors with safe client-facing messages."""


class APIError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class BadRequestError(APIError):
    def __init__(self, detail: str) -> None:
        super().__init__(400, detail)


class ResourceNotFoundError(APIError):
    def __init__(self, detail: str) -> None:
        super().__init__(404, detail)


class ModelsUnavailableError(APIError):
    def __init__(self, detail: str = "Recommendation models are not available") -> None:
        super().__init__(503, detail)
