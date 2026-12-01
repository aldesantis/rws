import pytest

from readwise_scorer.readwise import ReadwiseClient, ReadwiseError


class Resp:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers, self.text = status, body, headers or {}, ""

    def json(self):
        return self._body


class Session:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def request(self, method, url, **kw):
        self.calls.append((method, kw.get("params"), kw.get("json")))
        return self.responses.pop(0)


def client(responses, tmp_path=None):
    s = Session(responses)
    c = ReadwiseClient("tok", cache_dir=tmp_path, session=s, min_interval=0, sleep=lambda _: None, log=lambda _: None)
    return c, s


def test_paginates_and_caches(tmp_path):
    pages = [Resp(200, {"results": [{"id": 1}], "nextPageCursor": "c"}), Resp(200, {"results": [{"id": 2}]})]
    c, s = client(pages, tmp_path)
    assert c.list_documents({"location": "later"}, "later") == [{"id": 1}, {"id": 2}]
    assert s.calls[1][1] == {"location": "later", "pageCursor": "c"}
    assert c.list_documents({"location": "later"}, "later") == [{"id": 1}, {"id": 2}]
    assert len(s.calls) == 2


def test_retries_rate_limits_and_server_errors():
    c, s = client([Resp(429, headers={"Retry-After": "1"}), Resp(502), Resp(200, {"results": []})])
    assert c.list_documents({}) == []
    assert len(s.calls) == 3


def test_bad_token_and_client_errors():
    with pytest.raises(ReadwiseError, match="401"):
        client([Resp(401)])[0].list_documents({})
    with pytest.raises(ReadwiseError, match="400"):
        client([Resp(400)])[0].list_documents({})
    with pytest.raises(ReadwiseError):
        ReadwiseClient("")


def test_set_tags_in_chunks_of_50():
    c, s = client([Resp(200, {}), Resp(200, {})])
    c.set_tags({"id": str(i), "tags": ["x"]} for i in range(60))
    assert [len(call[2]["updates"]) for call in s.calls] == [50, 10]
    assert all(call[0] == "PATCH" for call in s.calls)
