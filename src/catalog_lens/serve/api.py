"""FastAPI service. Run: uvicorn catalog_lens.serve.api:app --port 8000

POST /predict  multipart (image file + title)  -> usage label, confidence, top-3, model_version, latency_ms
POST /similar  multipart (image file and/or text, k) -> top-k similar train products
GET  /health
"""
import io
from contextlib import asynccontextmanager
import logging
import time

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

log = logging.getLogger("catalog_lens.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MAX_BYTES = 5 * 1024 * 1024
MAX_TITLE = 300
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_K = 50


async def read_image(file: UploadFile) -> Image.Image:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(422, f"Unsupported file type '{file.content_type}'. Use JPEG, PNG or WebP.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(422, "Image is larger than the 5 MB limit.")
    if not data:
        raise HTTPException(422, "Image file is empty.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "File could not be decoded as an image.")
    return img.convert("RGB")


def clean_title(title: str | None, required: bool) -> str | None:
    title = (title or "").strip()
    if not title:
        if required:
            raise HTTPException(422, "Field 'title' is required and must not be empty.")
        return None
    if len(title) > MAX_TITLE:
        raise HTTPException(422, f"Title is longer than {MAX_TITLE} characters.")
    return title


def create_app(engine_factory) -> FastAPI:
    state = {}

    @asynccontextmanager
    async def lifespan(app):
        t0 = time.perf_counter()
        state["engine"] = engine_factory()  # load model + index once at startup
        state["engine"].predict(Image.new("RGB", (60, 80)), "warm-up")  # first forward pass is slow (~1.4 s)
        log.info("engine %s loaded in %.1fs", state["engine"].version, time.perf_counter() - t0)
        yield
        state.clear()

    app = FastAPI(title="Catalog Lens", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def _latency(request: Request, call_next):
        t0 = time.perf_counter()
        resp = await call_next(request)
        log.info("%s %s %d %.1fms", request.method, request.url.path, resp.status_code, (time.perf_counter() - t0) * 1000)
        return resp

    @app.get("/health")
    def health():
        e = state.get("engine")
        return {"status": "ok" if e else "loading", "model_version": e.version if e else None}

    @app.post("/predict")
    async def predict(image: UploadFile = File(...), title: str | None = Form(None)):
        t0 = time.perf_counter()
        title = clean_title(title, required=True)
        img = await read_image(image)
        e = state["engine"]
        ranked = e.predict(img, title)
        return {"usage": {"label": ranked[0][0], "confidence": round(ranked[0][1], 4)},
                "top3": [{"label": l, "confidence": round(p, 4)} for l, p in ranked[:3]],
                "model_version": e.version, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}

    @app.post("/similar")
    async def similar(image: UploadFile | None = File(None), text: str | None = Form(None), k: int = Form(5)):
        t0 = time.perf_counter()
        if not 1 <= k <= MAX_K:
            raise HTTPException(422, f"k must be between 1 and {MAX_K}.")
        text = clean_title(text, required=False)
        img = await read_image(image) if image is not None and image.filename else None
        if img is None and not text:
            raise HTTPException(422, "Provide an image, text, or both.")
        e = state["engine"]
        return {"results": e.similar(img, text, k), "model_version": e.version,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}

    return app


def _real_engine():
    from catalog_lens.config import load_config
    from catalog_lens.serve.engine import load_engine
    return load_engine(load_config())


app = create_app(_real_engine)
