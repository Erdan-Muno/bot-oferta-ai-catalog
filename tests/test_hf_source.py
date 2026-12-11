"""Acesso ao Hugging Face com a rede simulada (R1-S2-02 §3)."""

from types import SimpleNamespace

import pytest
import requests

from hf_source import HfSource, call_with_retries


def http_error(status: int) -> requests.HTTPError:
    return requests.HTTPError(f"HTTP {status}", response=SimpleNamespace(status_code=status))


def test_retries_429_and_5xx_with_backoff():
    sleeps, attempts = [], iter([http_error(429), http_error(503), "ok"])

    def flaky():
        value = next(attempts)
        if isinstance(value, Exception):
            raise value
        return value

    assert call_with_retries(flaky, sleep=sleeps.append) == "ok"
    assert sleeps == [1, 2]


def test_gives_up_after_three_retries():
    sleeps = []

    def always():
        raise http_error(500)

    with pytest.raises(requests.HTTPError):
        call_with_retries(always, sleep=sleeps.append)
    assert sleeps == [1, 2, 4]


def test_does_not_retry_404():
    sleeps = []

    def missing():
        raise http_error(404)

    with pytest.raises(requests.HTTPError):
        call_with_retries(missing, sleep=sleeps.append)
    assert sleeps == []


class FakeApi:
    def __init__(self):
        self.calls = []

    def list_models(self, **kwargs):
        self.calls.append(kwargs)
        return [SimpleNamespace(id="Qwen/Qwen3-4B-GGUF", downloads=10, last_modified=None)]

    def model_info(self, repo_id, files_metadata=False):
        if repo_id == "gated/base":
            raise http_error(403)
        lfs = SimpleNamespace(size=5, sha256="f" * 64)
        return SimpleNamespace(
            sha="a" * 40, downloads=7, card_data={"license": "Apache-2.0"}, tags=[],
            siblings=[SimpleNamespace(rfilename="m-Q4_K_M.gguf", lfs=lfs),
                      SimpleNamespace(rfilename="README.md", lfs=None),
                      SimpleNamespace(rfilename="small.gguf", lfs=None)],
        )


def test_search_uses_gguf_filter_and_downloads_sort():
    api = FakeApi()
    found = HfSource(api=api, session=object()).search("Qwen", "text-generation")
    assert found[0].repo_id == "Qwen/Qwen3-4B-GGUF" and found[0].author == "Qwen"
    call = api.calls[0]
    assert call["author"] == "Qwen" and call["filter"] == "gguf" and call["sort"] == "downloads"
    assert call["pipeline_tag"] == "text-generation" and call["limit"] == 200


def test_repo_details_reads_lfs():
    details = HfSource(api=FakeApi(), session=object()).repo_details("Qwen/Qwen3-4B-GGUF")
    assert details.revision == "a" * 40
    assert details.license.id == "apache-2.0"
    assert [(f.name, f.size, f.sha256) for f in details.files] == [
        ("m-Q4_K_M.gguf", 5, "f" * 64), ("small.gguf", None, None)]


def test_inaccessible_base_model_has_no_license():
    assert HfSource(api=FakeApi(), session=object()).repo_license("gated/base").id is None


class FakeResponse:
    def __init__(self, status, content=b"", headers=None):
        self.status_code, self.content, self.headers = status, content, headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise http_error(self.status_code)

    def iter_content(self, chunk_size):
        for i in range(0, len(self.content), 3):
            yield self.content[i:i + 3]


class FakeSession:
    def __init__(self, response):
        self.response, self.calls = response, []

    def get(self, url, **kwargs):
        self.calls.append(kwargs)
        return self.response

    def head(self, url, **kwargs):
        self.calls.append(kwargs)
        return self.response


def test_fetch_range_partial_content():
    session = FakeSession(FakeResponse(206, b"abcd"))
    assert HfSource(api=object(), session=session).fetch_range("u", 0, 3) == b"abcd"
    assert session.calls[0]["headers"] == {"Range": "bytes=0-3"}


def test_fetch_range_when_server_ignores_range():
    session = FakeSession(FakeResponse(200, b"0123456789"))
    assert HfSource(api=object(), session=session).fetch_range("u", 2, 5) == b"2345"


def test_head_reads_linked_size_without_redirect():
    session = FakeSession(FakeResponse(302, headers={"X-Linked-Size": "1107409472", "Content-Length": "1"}))
    assert HfSource(api=object(), session=session).head("u") == (302, 1107409472)
    assert session.calls[0]["allow_redirects"] is False


def test_head_falls_back_to_content_length():
    session = FakeSession(FakeResponse(200, headers={"Content-Length": "42"}))
    assert HfSource(api=object(), session=session).head("u") == (200, 42)
