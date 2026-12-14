import json

import pytest
from fastapi.testclient import TestClient

from legal_assistant import api


@pytest.fixture
def client(assistant, monkeypatch):
    monkeypatch.setattr(api, "default_assistant", lambda: assistant)
    monkeypatch.setattr(api.settings, "api_key", "")
    return TestClient(api.app)


def test_models(client):
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids[0] == "lexfr" and "lexfr-baseline" in ids


def test_chat_non_stream(client):
    r = client.post("/v1/chat/completions", json={"model": "lexfr", "messages": [{"role": "user", "content": "préavis licenciement"}]})
    body = r.json()
    assert r.status_code == 200
    assert body["choices"][0]["message"]["content"]
    assert body["lexfr"]["sources"][0]["url"].startswith("https://www.legifrance.gouv.fr/")


def test_chat_stream_sse(client):
    payload = {"model": "lexfr", "stream": True, "messages": [{"role": "user", "content": "durée légale du travail"}]}
    with client.stream("POST", "/v1/chat/completions", json=payload) as r:
        lines = [line for line in r.iter_lines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    text = "".join(json.loads(x[6:])["choices"][0]["delta"].get("content", "") for x in lines[:-1])
    assert "pas un conseil juridique" in text


def test_bad_request(client):
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "assistant", "content": "x"}]})
    assert r.status_code == 400


def test_search_and_articles(client):
    r = client.post("/search", json={"query": "mariage âge", "rerank": False})
    assert any(x["number"] == "144" for x in r.json()["results"])
    r = client.get("/articles", params={"number": "L. 1234-1", "code": "code du travail"})
    assert r.json()["results"][0]["citation"] == "Code du travail, art. L1234-1"


def test_api_key_and_admin(client, monkeypatch):
    monkeypatch.setattr(api.settings, "api_key", "secret")
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert client.post("/admin/update", headers={"X-Admin-Token": "wrong"}).status_code == 403
