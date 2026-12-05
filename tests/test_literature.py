import pytest
import requests
from bioinsight import literature


def response(status=200):
    r = requests.Response()
    r.status_code = status
    r.url = literature.API
    r._content = b'{"resultList":{"result":[{"title":"Test","source":"MED","id":"123"}]}}'
    return r


def test_success_without_retry(monkeypatch):
    calls = []
    def get(url, **kwargs):
        calls.append(kwargs)
        return response()
    monkeypatch.setattr(literature.requests, 'get', get)
    assert literature.search_literature('Parkinson')[0]['url'] == 'https://europepmc.org/article/MED/123'
    assert len(calls) == 1 and calls[0]['timeout'] == (10,45)


def test_timeout_retry_recovers(monkeypatch):
    calls = []
    def get(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise requests.ReadTimeout('mock')
        return response()
    monkeypatch.setattr(literature.requests, 'get', get)
    monkeypatch.setattr(literature.time, 'sleep', lambda n: None)
    assert literature.search_literature('Parkinson')[0]['title'] == 'Test'
    assert len(calls) == 2 and calls[0] == calls[1]


def test_repeated_timeout_stops(monkeypatch):
    calls = []
    def get(*args, **kwargs):
        calls.append(1)
        raise requests.ReadTimeout('mock')
    monkeypatch.setattr(literature.requests, 'get', get)
    monkeypatch.setattr(literature.time, 'sleep', lambda n: None)
    with pytest.raises(RuntimeError, match='after two attempts'):
        literature.search_literature('Parkinson')
    assert len(calls) == 2


def test_service_error_retry(monkeypatch):
    responses = iter([response(503), response()])
    monkeypatch.setattr(literature.requests, 'get', lambda *a, **k: next(responses))
    monkeypatch.setattr(literature.time, 'sleep', lambda n: None)
    assert literature.search_literature('Parkinson')[0]['title'] == 'Test'


@pytest.mark.parametrize('status', [400, 403, 429])
def test_no_retry_for_nontransient_status(monkeypatch, status):
    calls = []
    def get(*a, **k):
        calls.append(1)
        return response(status)
    monkeypatch.setattr(literature.requests, 'get', get)
    with pytest.raises(requests.HTTPError):
        literature.search_literature('Parkinson')
    assert len(calls) == 1
