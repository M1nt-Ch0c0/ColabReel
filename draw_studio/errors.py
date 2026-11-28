"""Errors exposed by the ColabReel services."""


class StateConflict(RuntimeError):
    """The current queue or workflow state prevents this operation."""


class LlmError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class LlmRefusal(LlmError):
    """The provider answered, and the answer is a refusal.

    Distinct from a transport failure on purpose: a refusal is a delivered
    response, so the retry ladder must be allowed to advance through its frames
    instead of re-raising on the first attempt.
    """
