from app.core.request_context import request_id, get_request_id


def test_get_request_id():

    token = request_id.set("abc123")

    assert get_request_id() == "abc123"

    request_id.reset(token)

    assert get_request_id() == "-"
