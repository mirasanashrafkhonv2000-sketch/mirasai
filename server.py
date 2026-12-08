import os, time, uuid
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
JOBS: dict[str, dict] = {}

class GenerateRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = ""
    model: str = "veo-3"
    aspect_ratio: str = "16:9"
    duration_sec: int = 5
    camera_motion: str = "zoom-in"

def page(title: str, body: str):
    return HTMLResponse(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} - MirasAi</title>
    <style>body{{font-family:sans-serif;background:#09090b;color:#e4e4e7;max-width:760px;margin:40px auto;padding:0 20px;line-height:1.6}}a{{color:#a78bfa}}h1{{color:#fff}}footer{{margin-top:40px;padding-top:20px;border-top:1px solid #27272a;font-size:14px}}</style>
    </head><body><p><a href="/">← Back to MirasAi Studio</a></p><h1>{title}</h1>{body}
    <footer><a href="/pricing">Pricing</a> · <a href="/terms">Terms of Service</a> · <a href="/privacy">Privacy Policy</a> · <a href="/refunds">Refund Policy</a></footer></body></html>""")

@app.get("/")
async def home():
    return FileResponse("index.html")

@app.get("/pricing")
async def pricing():
    return page("Pricing", "<p>Prepaid credit packs for MirasAi Video Studio:</p><ul><li><b>Starter ($9)</b> — 100 credits</li><li><b>Pro ($29)</b> — 400 credits</li><li><b>Studio ($79)</b> — 1,200 credits</li></ul>")

@app.get("/terms")
async def terms():
    return page("Terms of Service", "<p>MirasAi provides a web-based AI video creation studio using prepaid credits. Users must not generate illegal, harmful, or infringing content. Contact: mirasanashrafkhonv2000@gmail.com</p>")

@app.get("/privacy")
async def privacy():
    return page("Privacy Policy", "<p>We collect only your email address and generation history required to provide the service. Payments are processed securely by Paddle. Contact: mirasanashrafkhonv2000@gmail.com</p>")

@app.get("/refunds")
async def refunds():
    return page("Refund Policy", "<p>Unused credit packs may be refunded within 14 days of purchase in accordance with Paddle Buyer Terms. Contact: mirasanashrafkhonv2000@gmail.com</p>")

def run_job(job_id: str, req: GenerateRequest):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        JOBS[job_id].update(status="failed", error="No GEMINI_API_KEY")
        return
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
        op = client.models.generate_videos(model="veo-3.0-generate-preview", prompt=req.prompt, config=types.GenerateVideosConfig(aspect_ratio=req.aspect_ratio))
        while not op.done:
            time.sleep(5)
            op = client.operations.get(op)
        vid = op.response.generated_videos[0]
        JOBS[job_id].update(status="completed", progress=100, video_url=getattr(vid.video, "uri", None))
    except Exception as e:
        JOBS[job_id].update(status="failed", error=str(e))

@app.post("/api/v1/generate")
async def generate(req: GenerateRequest, bg: BackgroundTasks):
    job_id = f"job_{uuid.uuid4().hex[:8]}"
    JOBS[job_id] = {"job_id": job_id, "status": "processing", "progress": 10, "video_url": None}
    bg.add_task(run_job, job_id, req)
    return JOBS[job_id]

@app.get("/api/v1/jobs/{job_id}")
async def job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Not found")
    return JOBS[job_id]
