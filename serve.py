"""Serve the model behind an OpenAI-compatible /v1/completions endpoint with FastAPI.

    CKPT=out/small/best.pt uvicorn serve:app --host 0.0.0.0 --port 8000
    curl localhost:8000/v1/completions -H 'Content-Type: application/json' \
         -d '{"prompt": "पुणे शहरात", "max_tokens": 60, "temperature": 0.8}'

Set QUANTIZE=int8 to serve the dynamically quantized model on CPU.
"""
from __future__ import annotations

import os
import time
import uuid

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from common import complete, load

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model, sp, ckpt = load(os.environ.get("CKPT", "out/small/best.pt"), os.environ.get("TOKENIZER"), DEVICE)
if os.environ.get("QUANTIZE") == "int8" and DEVICE == "cpu":
    model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
MODEL_ID = os.environ.get("MODEL_ID", "indic-nanogpt")

app = FastAPI(title="indic-nanogpt")


class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(64, ge=1, le=512)
    temperature: float = Field(0.8, ge=0.0, le=2.0)
    top_k: int = Field(50, ge=0)
    model: str | None = None


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID, "step": ckpt["step"], "device": DEVICE}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "local"}]}


@app.post("/v1/completions")
def completions(req: CompletionRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt must not be empty")
    t0 = time.time()
    text, n_new = complete(model, sp, req.prompt, req.max_tokens, req.temperature, req.top_k, DEVICE)
    n_prompt = len(sp.encode(req.prompt))
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{"index": 0, "text": text, "finish_reason": "length" if n_new >= req.max_tokens else "stop"}],
        "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_new, "total_tokens": n_prompt + n_new},
        "latency_ms": int((time.time() - t0) * 1000),
    }
