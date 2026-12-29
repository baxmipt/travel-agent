"""Ограниченный повтор только при временном ограничении частоты запросов к GigaChat."""


def retry_throttled(runnable):
    from gigachat.exceptions import RateLimitError

    return runnable.with_retry(
        retry_if_exception_type=(RateLimitError,),
        exponential_jitter_params={"initial": 2, "max": 8},
        stop_after_attempt=3,
    )
