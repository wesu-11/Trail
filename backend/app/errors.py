from __future__ import annotations

from typing import Any


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"
    message: str = "An unexpected error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.message = message or self.message
        self.code = code or self.code
        self.status_code = status_code or self.status_code
        self.details = details or {}
        super().__init__(self.message)


class BadRequestError(AppError):
    status_code = 400
    code = "invalid_request"
    message = "The request is invalid."


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"
    message = "The requested resource was not found."


class PaperNotFoundError(NotFoundError):
    code = "paper_not_found"
    message = "Paper not found."


class AnswerNotFoundError(NotFoundError):
    code = "answer_not_found"
    message = "Answer not found."


class ConflictError(AppError):
    status_code = 409
    code = "conflict"
    message = "The resource is in a conflicting state."


class PaperProcessingError(ConflictError):
    code = "paper_processing"
    message = "Paper is already being processed."


class UnprocessableError(AppError):
    status_code = 422
    code = "unprocessable"
    message = "The resource cannot be used for this operation."


class PaperNotReadyError(UnprocessableError):
    code = "paper_not_ready"
    message = "Paper is not ready."


class IndexVersionMismatchError(UnprocessableError):
    code = "index_version_mismatch"
    message = "Paper is not indexed with the current index version."


class UpstreamError(AppError):
    status_code = 502
    code = "upstream_error"
    message = "An upstream service failed."


class UpstreamTimeoutError(AppError):
    status_code = 504
    code = "upstream_timeout"
    message = "An upstream service timed out."


class ServiceUnavailableError(AppError):
    status_code = 503
    code = "service_unavailable"
    message = "A required service is not configured."


def error_body(code: str, message: str, details: dict[str, Any] | None = None) -> dict:
    return {"error": {"code": code, "message": message, "details": details or {}}}
