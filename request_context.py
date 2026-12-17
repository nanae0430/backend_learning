from contextvars import ContextVar


def get_request_id():
    request_id = ContextVar("request_id", default="-")
    return request_id
