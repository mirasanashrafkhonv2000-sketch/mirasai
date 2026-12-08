import os, time, uuid
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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

@app.get("/")
async def home():
    return FileResponse("index.html")

def run_job(job_id: str, req: GenerateRequest):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        JOBS[job_id].update(status="failed", error="No GEMINI_API_KEY")
        return
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
        op = client.models.generate_videos(
            model="veo-3.0-generate-preview",
            prompt=req.prompt,
            config=types.GenerateVideosConfig(aspect_ratio=req.aspect_ratio),
        )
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
