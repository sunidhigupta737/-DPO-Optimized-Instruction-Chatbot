"""
FastAPI Inference Server
Serves Base, SFT, and DPO models with reward scoring.
Powers the React dashboard UI.
"""

import os
import torch
import uvicorn
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

app = FastAPI(title="LLM RLHF Pipeline API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Model registry ───────────────────────────────────────────────────────────
MODELS: Dict[str, Dict] = {}


def load_model(name: str, path: str, is_reward: bool = False):
    """Load a model into the registry."""
    if not os.path.exists(path):
        print(f"[API] Model path not found: {path} — skipping {name}")
        return

    print(f"[API] Loading {name} from {path}")
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.pad_token = tokenizer.eos_token

    if is_reward:
        model = AutoModelForSequenceClassification.from_pretrained(
            path, num_labels=1, torch_dtype=torch.float16, device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float16, device_map="auto"
        )

    model.eval()
    MODELS[name] = {"model": model, "tokenizer": tokenizer, "is_reward": is_reward}
    print(f"[API] ✓ Loaded {name}")


@app.on_event("startup")
async def startup():
    """Load all models on server start."""
    base = os.environ.get("BASE_MODEL", "gpt2")  # Default to gpt2 for testing
    sft = os.environ.get("SFT_MODEL", "./outputs/sft_model")
    dpo = os.environ.get("DPO_MODEL", "./outputs/dpo_model")
    rm = os.environ.get("REWARD_MODEL", "./outputs/reward_model")

    load_model("base", base)
    load_model("sft", sft)
    load_model("dpo", dpo)
    load_model("reward", rm, is_reward=True)


# ─── Request / Response Schemas ───────────────────────────────────────────────

class GenerateRequest(BaseModel):
    prompt: str
    model: str = "dpo"                # base | sft | dpo
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9


class GenerateResponse(BaseModel):
    response: str
    reward_score: Optional[float] = None
    model: str
    tokens_generated: int


class CompareRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 200
    temperature: float = 0.7


class CompareResponse(BaseModel):
    prompt: str
    results: Dict[str, Dict]


class HealthResponse(BaseModel):
    status: str
    loaded_models: List[str]


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    return {
        "status": "ok",
        "loaded_models": list(MODELS.keys()),
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    if req.model not in MODELS:
        raise HTTPException(status_code=404, detail=f"Model '{req.model}' not loaded")

    model_info = MODELS[req.model]
    model = model_info["model"]
    tokenizer = model_info["tokenizer"]

    instruction = f"### Instruction:\n{req.prompt}\n\n### Response:\n"
    inputs = tokenizer(instruction, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            do_sample=True,
            top_p=req.top_p,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    # Optionally score with reward model
    reward_score = None
    if "reward" in MODELS:
        rm = MODELS["reward"]["model"]
        rt = MODELS["reward"]["tokenizer"]
        text = f"### Instruction:\n{req.prompt}\n\n### Response:\n{response_text}"
        ri = rt(text, return_tensors="pt", truncation=True, max_length=512).to(rm.device)
        with torch.no_grad():
            reward_score = rm(**ri).logits.squeeze().item()

    return {
        "response": response_text,
        "reward_score": reward_score,
        "model": req.model,
        "tokens_generated": len(new_tokens),
    }


@app.post("/compare", response_model=CompareResponse)
async def compare_models(req: CompareRequest):
    """Generate responses from all 3 models and return with reward scores."""
    results = {}
    for model_name in ["base", "sft", "dpo"]:
        if model_name not in MODELS:
            continue
        gen_req = GenerateRequest(
            prompt=req.prompt,
            model=model_name,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
        gen_resp = await generate(gen_req)
        results[model_name] = {
            "response": gen_resp.response,
            "reward_score": gen_resp.reward_score,
            "tokens_generated": gen_resp.tokens_generated,
        }

    return {"prompt": req.prompt, "results": results}


@app.get("/models")
async def list_models():
    return {
        "models": [
            {"name": k, "type": "reward" if v["is_reward"] else "causal_lm"}
            for k, v in MODELS.items()
        ]
    }


if __name__ == "__main__":
    uvicorn.run("serve:app", host="0.0.0.0", port=8000, reload=False)
