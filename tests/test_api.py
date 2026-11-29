import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from catalog_lens.serve.api import create_app
from catalog_lens.serve.engine import fixture_engine


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(fixture_engine)) as c:
        yield c


def jpeg(size=(60, 80), color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_happy_path(client):
    r = client.post("/predict", files={"image": ("a.jpg", jpeg(), "image/jpeg")}, data={"title": "Nike Men Running Shoes"})
    assert r.status_code == 200
    b = r.json()
    assert b["usage"]["label"] in {"Casual", "Ethnic", "Formal", "Smart Casual", "Sports"}
    assert len(b["top3"]) == 3 and abs(sum(x["confidence"] for x in b["top3"]) - 1) < 1.0
    assert b["top3"][0]["confidence"] >= b["top3"][1]["confidence"] >= b["top3"][2]["confidence"]
    assert b["model_version"] == "fixture-0" and b["latency_ms"] >= 0


def test_bad_file_type(client):
    r = client.post("/predict", files={"image": ("a.txt", b"hello", "text/plain")}, data={"title": "x"})
    assert r.status_code == 422 and "Unsupported file type" in r.json()["detail"]


def test_undecodable_image(client):
    r = client.post("/predict", files={"image": ("a.jpg", b"not really a jpeg", "image/jpeg")}, data={"title": "x"})
    assert r.status_code == 422 and "decoded" in r.json()["detail"]


def test_oversized_file(client):
    big = b"\xff" * (5 * 1024 * 1024 + 10)
    r = client.post("/predict", files={"image": ("a.jpg", big, "image/jpeg")}, data={"title": "x"})
    assert r.status_code == 422 and "5 MB" in r.json()["detail"]


def test_missing_title(client):
    r = client.post("/predict", files={"image": ("a.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 422 and "title" in r.json()["detail"]


def test_title_too_long(client):
    r = client.post("/predict", files={"image": ("a.jpg", jpeg(), "image/jpeg")}, data={"title": "x" * 301})
    assert r.status_code == 422


@pytest.mark.parametrize("k", [1, 5, 10])
def test_similar_returns_k(client, k):
    r = client.post("/similar", data={"text": "black formal shoes", "k": str(k)})
    assert r.status_code == 200 and len(r.json()["results"]) == k


def test_similar_image_and_combined(client):
    r1 = client.post("/similar", files={"image": ("a.jpg", jpeg(), "image/jpeg")}, data={"k": "3"})
    r2 = client.post("/similar", files={"image": ("a.jpg", jpeg(), "image/jpeg")}, data={"text": "red", "k": "3"})
    assert r1.status_code == r2.status_code == 200
    scores = [x["score"] for x in r1.json()["results"]]
    assert scores == sorted(scores, reverse=True)


def test_similar_needs_input(client):
    assert client.post("/similar", data={"k": "5"}).status_code == 422
    assert client.post("/similar", data={"text": "x", "k": "0"}).status_code == 422
