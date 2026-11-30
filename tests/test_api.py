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


# ---- POST /integrity ----
import zipfile  # noqa: E402

CAT_COLS = "id,title,image_path,gender,masterCategory,subCategory,articleType,baseColour"


def _zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def _patterned(seed: int) -> bytes:
    import numpy as np
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (80, 60, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_integrity_flags_same_photo_on_different_products(client):
    same = _patterned(1)
    csv = "\n".join([CAT_COLS,
                     "1,Maroon Silk Saree,imgs/a.png,Women,Apparel,Saree,Sarees,Maroon",
                     "2,Grey V-Neck T-shirt,imgs/b.png,Women,Apparel,Topwear,Tshirts,Grey",
                     "3,Black Running Shoes,imgs/c.png,Men,Footwear,Shoes,Sports Shoes,Black"])
    r = client.post("/integrity", files={"catalog": ("c.csv", csv, "text/csv"),
                                         "images": ("i.zip", _zip({"imgs/a.png": same, "imgs/b.png": same, "imgs/c.png": jpeg(color=(20, 40, 220))}), "application/zip")})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["summary"]["n_listings"] == 3 and b["summary"]["stage0"]["ran"] is False
    reused = [f for f in b["flags"] if f["detector"] == "reused_photo"]
    assert len(reused) == 1 and reused[0]["severity"] == "high" and reused[0]["status"] == "suspected"
    assert {l["id"] for l in reused[0]["listings"]} == {1, 2}
    assert b["flags"][0]["detector"] == "reused_photo"  # high-severity reused photos rank first


def test_integrity_missing_columns_422(client):
    r = client.post("/integrity", files={"catalog": ("c.csv", "id,title\n1,x", "text/csv"),
                                         "images": ("i.zip", _zip({"a.png": _patterned(1)}), "application/zip")})
    assert r.status_code == 422 and "missing columns" in r.json()["detail"]


def test_integrity_image_not_in_zip_422(client):
    csv = CAT_COLS + "\n1,x,missing.png,Men,Apparel,Topwear,Tshirts,Black"
    r = client.post("/integrity", files={"catalog": ("c.csv", csv, "text/csv"),
                                         "images": ("i.zip", _zip({"other.png": _patterned(1)}), "application/zip")})
    assert r.status_code == 422 and "not in the zip" in r.json()["detail"]


def test_integrity_bad_zip_422(client):
    csv = CAT_COLS + "\n1,x,a.png,Men,Apparel,Topwear,Tshirts,Black"
    r = client.post("/integrity", files={"catalog": ("c.csv", csv, "text/csv"), "images": ("i.zip", b"not a zip", "application/zip")})
    assert r.status_code == 422 and "valid zip" in r.json()["detail"]
