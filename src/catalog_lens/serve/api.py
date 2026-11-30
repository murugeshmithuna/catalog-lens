"""FastAPI service. Run: uvicorn catalog_lens.serve.api:app --port 8000

POST /predict  multipart (image file + title)  -> usage label, confidence, top-3, model_version, latency_ms
POST /similar  multipart (image file and/or text, k) -> top-k similar train products
POST /integrity multipart (catalog CSV + images zip) -> suspected listing-integrity flags (reused photo, contradiction)
GET  /health
"""
import io
import zipfile
from contextlib import asynccontextmanager
from pathlib import PurePosixPath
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
MAX_ROWS = 200
MAX_CSV_BYTES = 1024 * 1024
MAX_ZIP_BYTES = 25 * 1024 * 1024
MAX_UNZIPPED_BYTES = 100 * 1024 * 1024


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

    @app.post("/integrity")
    async def integrity(catalog: UploadFile = File(...), images: UploadFile = File(...)):
        """Small-catalog integrity check. CSV columns: id,title,image_path,gender,masterCategory,subCategory,
        articleType,baseColour. image_path is matched by file name inside the zip (nothing is extracted to disk)."""
        import numpy as np
        import pandas as pd

        from catalog_lens.config import ROOT
        from catalog_lens.integrity.contradiction import TextBank
        from catalog_lens.integrity.pipeline import REQUIRED, load_frozen, run_integrity
        t0 = time.perf_counter()
        raw_csv = await catalog.read(MAX_CSV_BYTES + 1)
        if len(raw_csv) > MAX_CSV_BYTES:
            raise HTTPException(422, "Catalog CSV is larger than 1 MB.")
        try:
            df = pd.read_csv(io.BytesIO(raw_csv), dtype=str).fillna("")
        except Exception:
            raise HTTPException(422, "Catalog could not be parsed as CSV.")
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise HTTPException(422, f"Catalog is missing columns: {', '.join(missing)}.")
        if not 1 <= len(df) <= MAX_ROWS:
            raise HTTPException(422, f"Catalog must have between 1 and {MAX_ROWS} rows.")
        if df.id.duplicated().any():
            raise HTTPException(422, "Catalog ids must be unique.")
        raw_zip = await images.read(MAX_ZIP_BYTES + 1)
        if len(raw_zip) > MAX_ZIP_BYTES:
            raise HTTPException(422, "Images zip is larger than 25 MB.")
        try:
            zf = zipfile.ZipFile(io.BytesIO(raw_zip))
            infos = {PurePosixPath(i.filename).name: i for i in zf.infolist() if not i.is_dir()}
        except zipfile.BadZipFile:
            raise HTTPException(422, "Images file is not a valid zip.")
        if sum(i.file_size for i in infos.values()) > MAX_UNZIPPED_BYTES:
            raise HTTPException(422, "Images zip expands to more than 100 MB.")
        imgs = {}
        for rid, path in zip(df.id, df.image_path):
            info = infos.get(PurePosixPath(path.replace("\\", "/")).name)
            if info is None:
                raise HTTPException(422, f"Image '{path}' for id {rid} is not in the zip.")
            if info.file_size > MAX_BYTES:
                raise HTTPException(422, f"Image '{path}' is larger than 5 MB.")
            try:
                im = Image.open(io.BytesIO(zf.read(info)))
                im.load()
            except (UnidentifiedImageError, OSError):
                raise HTTPException(422, f"Image '{path}' could not be decoded.")
            imgs[rid] = im.convert("RGB")
        e = state["engine"]
        if "bank" not in state:
            state["bank"] = TextBank(lambda ps: np.stack([e.embed_text(p) for p in ps]))
            state["frozen"] = load_frozen(ROOT / "results")
        vocab, thr = state["frozen"]
        X = np.stack([e.embed_image(imgs[i]) for i in df.id]).astype(np.float32)
        report = run_integrity(df, X, state["bank"], vocab, thr, lambda i: imgs[i])
        return {**report, "model_version": e.version, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}

    return app


def _real_engine():
    from catalog_lens.config import load_config
    from catalog_lens.serve.engine import load_engine
    return load_engine(load_config())


app = create_app(_real_engine)
