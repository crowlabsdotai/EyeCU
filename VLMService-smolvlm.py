#!/usr/bin/env python3
from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
import os

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

app = FastAPI()
#MODEL = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
MODEL = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
import threading
processing_lock = threading.Lock()

device = (
    #torch.device("mps") if torch.backends.mps.is_available()
    #else torch.device("cuda") if torch.cuda.is_available()
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("cpu")
)

processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForImageTextToText.from_pretrained(MODEL, 
                                                    torch_dtype=torch.float32
                                                    ).to(device)

class VLMRequest(BaseModel):
    messages: list
    max_tokens: int = 256

@app.post("/embed")
def embed(req: VLMRequest):
    with processing_lock:
        inputs = processor.apply_chat_template(req.messages, 
                                            add_generation_prompt=True, 
                                            tokenize=True,
                                            return_dict=True, 
                                            return_tensors="pt",
                                            do_pad=True
                                            ).to(device, dtype=torch.float32)
        with torch.no_grad():
            emb = model(**inputs, output_hidden_states=True).hidden_states[-1].mean(dim=1).squeeze().cpu().numpy()

        result = emb.tolist()
        
        del inputs, emb
        if device.type == "cuda":
            torch.cuda.empty_cache()
        
        return {"embedding": result}

@app.post("/generate")
def generate(req: VLMRequest):
    with processing_lock:
        inputs = processor.apply_chat_template(req.messages, 
                                            add_generation_prompt=True, 
                                            tokenize=True,
                                            return_dict=True, 
                                            return_tensors="pt",
                                            do_pad=True
                                            ).to(device, dtype=torch.float32)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=req.max_tokens, do_sample=False)
            text = processor.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()

        del inputs, out
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {"text": text}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)