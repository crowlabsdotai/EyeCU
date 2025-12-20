#!/usr/bin/env python3
from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
import os
import threading

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

app = FastAPI()
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
processing_lock = threading.Lock()

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype="auto", device_map="auto")

class VLMRequest(BaseModel):
    messages: list
    max_tokens: int = 256

@app.post("/embed")
def embed(req: VLMRequest):
    with processing_lock:
        inputs = processor.apply_chat_template(
            req.messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs.pop("token_type_ids", None)
        inputs = inputs.to(device)
        
        with torch.no_grad():
            hidden_states = model(**inputs, output_hidden_states=True).hidden_states[-1]
            emb = hidden_states.mean(dim=1).squeeze()
            if emb.dtype == torch.bfloat16:
                emb = emb.float()
            emb = emb.cpu().numpy()
        
        result = emb.tolist()
        
        del inputs, hidden_states, emb
        if device.type == "cuda":
            torch.cuda.empty_cache()
        
        return {"embedding": result}

@app.post("/generate")
def generate(req: VLMRequest):
    with processing_lock:
        inputs = processor.apply_chat_template(
            req.messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        )
        inputs.pop("token_type_ids", None)
        inputs = inputs.to(device)
        
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=req.max_tokens, do_sample=False)
            generated_ids = out[:, inputs['input_ids'].shape[1]:]
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        
        del inputs, out, generated_ids
        if device.type == "cuda":
            torch.cuda.empty_cache()
        
        return {"text": text}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)