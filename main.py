from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from typing import Optional
from PIL import Image, UnidentifiedImageError
from io import BytesIO
import os, uuid

from backend.analyzer import analyze_image
from backend.lot_analyzer import analyze_lot
from backend.knowledge import get_knowledge, investigate, storage_advice
from backend.climate import climate_assessment
from database.database import init_db, save_analysis, list_history, get_analysis
from backend.report import create_pdf

BASE = Path(__file__).resolve().parent
UPLOADS, REPORTS = BASE / "uploads", BASE / "reports"
UPLOADS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)
app = FastAPI(title="GrainScan AI", version="1.1.0")

# Set GRAINSCAN_ALLOWED_ORIGINS to exact comma-separated frontend origins for cross-origin hosting.
origins = [x.strip() for x in os.getenv("GRAINSCAN_ALLOWED_ORIGINS", "").split(",") if x.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

app.mount("/static", StaticFiles(directory=str(BASE / "frontend")), name="static")
@app.get("/style.css")
async def frontend_css():
    return FileResponse(BASE / "frontend" / "style.css", media_type="text/css")

@app.get("/app.js")
async def frontend_js():
    return FileResponse(BASE / "frontend" / "app.js", media_type="application/javascript")

@app.get("/config.js")
async def frontend_config():
    return FileResponse(BASE / "frontend" / "config.js", media_type="application/javascript")

templates = Jinja2Templates(directory=str(BASE / "frontend"))

@app.on_event("startup")
def startup():
    init_db()

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

async def store_upload(upload: UploadFile) -> Path:
    if not upload.content_type or not upload.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload an image file.")
    data = await upload.read(12 * 1024 * 1024 + 1)
    if not data:
        raise HTTPException(400, "The uploaded image is empty.")
    if len(data) > 12 * 1024 * 1024:
        raise HTTPException(413, "Image must be smaller than 12 MB.")
    try:
        with Image.open(BytesIO(data)) as img:
            img.verify()
            fmt = (img.format or "").upper()
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "The uploaded file is not a valid image.")
    suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp"}.get(fmt)
    if not suffix:
        raise HTTPException(415, "Supported image formats are JPG, PNG, WEBP and BMP.")
    dest = UPLOADS / (uuid.uuid4().hex + suffix)
    dest.write_bytes(data)
    return dest

@app.post("/api/analyze")
async def standard_scan(image: UploadFile = File(...), grain: str = Form("Unknown"),
                        temperature: Optional[float] = Form(None), humidity: Optional[float] = Form(None),
                        location: str = Form("")):
    path = await store_upload(image)
    try:
        result = analyze_image(path, grain)
    except (ValueError, OSError) as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(422, str(exc))
    result["environment"] = climate_assessment(temperature, humidity, grain)
    result["storage"] = storage_advice(grain, result["visual_quality"], result["environment"])
    result["location"] = location[:200]
    result["image_name"] = Path(image.filename or "sample").name[:150]
    record_id = save_analysis(grain, "standard", result)
    result["id"] = record_id
    return JSONResponse(result)

@app.post("/api/lot")
async def lot_scan(top: UploadFile = File(...), middle: UploadFile = File(...), bottom: UploadFile = File(...),
                   grain: str = Form("Unknown"), temperature: Optional[float] = Form(None),
                   humidity: Optional[float] = Form(None)):
    paths = []
    try:
        for upload in (top, middle, bottom):
            paths.append(await store_upload(upload))
        result = analyze_lot(paths, grain)
    except (ValueError, OSError) as exc:
        for path in paths:
            path.unlink(missing_ok=True)
        raise HTTPException(422, str(exc))
    except Exception:
        for path in paths:
            path.unlink(missing_ok=True)
        raise
    result["environment"] = climate_assessment(temperature, humidity, grain)
    result["storage"] = storage_advice(grain, result["overall_visual_quality"], result["environment"])
    record_id = save_analysis(grain, "three-point", result)
    result["id"] = record_id
    return JSONResponse(result)

@app.get("/api/history")
async def history():
    return {"items": list_history()}

@app.get("/api/history/{record_id}")
async def history_item(record_id: int):
    item = get_analysis(record_id)
    if not item:
        raise HTTPException(404, "Analysis not found")
    return item

@app.get("/api/knowledge/{grain}")
async def knowledge(grain: str):
    return get_knowledge(grain)

@app.post("/api/investigate")
async def deterioration(payload: dict):
    return investigate(payload)

@app.post("/api/storage")
async def storage(payload: dict):
    try:
        quality = float(payload.get("quality", 80))
    except (TypeError, ValueError):
        raise HTTPException(422, "Quality must be a number from 0 to 100.")
    if not 0 <= quality <= 100:
        raise HTTPException(422, "Quality must be between 0 and 100.")
    return storage_advice(payload.get("grain", "Unknown"), quality, payload.get("environment", {}))

@app.post("/api/climate")
async def climate(payload: dict):
    return climate_assessment(payload.get("temperature"), payload.get("humidity"), payload.get("grain", "Unknown"))

@app.get("/api/report/{record_id}")
async def report(record_id: int):
    item = get_analysis(record_id)
    if not item:
        raise HTTPException(404, "Analysis not found")
    output = REPORTS / f"GrainScanAI_Report_{record_id}.pdf"
    create_pdf(item, output)
    return FileResponse(output, media_type="application/pdf", filename=output.name)

@app.get("/health")
async def health():
    return {"status": "ok", "service": "GrainScan AI"}
