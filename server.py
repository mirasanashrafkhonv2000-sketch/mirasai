import os
import uuid
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="FrameAI Studio Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job store (replace with Redis / PostgreSQL in production)
JOBS: dict[str, dict] = {}


class GenerateRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = ""
    model: str = "veo-3"
    aspect_ratio: str = "16:9"
    duration_sec: int = 5
    camera_motion: str = "zoom-in"


def process_video_job(job_id: str, req: GenerateRequest):
    """
    Вызывает Google GenAI (Veo) или другую модель для генерации видео.
    Для запуска подключите GEMINI_API_KEY в файле .env.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = "GEMINI_API_KEY не задан в .env"
        return

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        operation = client.models.generate_videos(
            model="veo-3.0-generate-preview",
            prompt=req.prompt,
            config=types.GenerateVideosConfig(
                aspect_ratio=req.aspect_ratio,
                negative_prompt=req.negative_prompt or None,
            ),
        )
        # Ожидание завершения операции генерации
        while not operation.done:
            import time
            time.sleep(5)
            operation = client.operations.get(operation)

        if operation.response and operation.response.generated_videos:
            video = operation.response.generated_videos[0]
            JOBS[job_id]["status"] = "completed"
            JOBS[job_id]["progress"] = 100
            JOBS[job_id]["video_url"] = getattr(video.video, "uri", None)
        else:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["error"] = "Модель не вернула видеофайл"
    except Exception as exc:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = str(exc)


@app.post("/api/v1/generate")
async def create_generation_job(req: GenerateRequest, background_tasks: BackgroundTasks):
    job_id = f"job_{uuid.uuid4().hex[:8]}"
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "processing",
        "progress": 10,
        "video_url": None,
        "error": None,
    }
    background_tasks.add_task(process_video_job, job_id, req)
    return JOBS[job_id]


@app.get("/api/v1/jobs/{job_id}")
async def get_job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    return JOBS[job_id]
