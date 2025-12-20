#!/usr/bin/env python3
import sys
import os

VLM2VEC_PATH = os.path.expanduser('~/VLM2Vec')
if os.path.exists(VLM2VEC_PATH):
    sys.path.insert(0, VLM2VEC_PATH)

from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info
import threading
import gc

from src.arguments import ModelArguments, DataArguments
from src.model.model import MMEBModel
from src.model.processor import load_processor

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

app = FastAPI()
processing_lock = threading.Lock()

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

print("Loading VLM2Vec for embeddings...")
embed_model_args = ModelArguments(
    model_name='VLM2Vec/VLM2Vec-V2.0',
    pooling='last',
    normalize=True,
    model_backbone='qwen2_vl',
    lora=False
)
embed_data_args = DataArguments()
embed_processor = load_processor(embed_model_args, embed_data_args)
embed_model = MMEBModel.load(embed_model_args)
embed_model = embed_model.to(device, dtype=torch.bfloat16)
embed_model.eval()

print("Loading Qwen2-VL with 4-bit quantization for generation...")
GEN_MODEL = "Qwen/Qwen2-VL-2B-Instruct"
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)
gen_processor = AutoProcessor.from_pretrained(GEN_MODEL)
gen_model = Qwen2VLForConditionalGeneration.from_pretrained(
    GEN_MODEL,
    quantization_config=quantization_config,
    device_map="auto"
)
gen_model.eval()

class VLMRequest(BaseModel):
    messages: list
    max_tokens: int = 256

def normalize_messages(messages):
    normalized = []
    for msg in messages:
        if isinstance(msg, dict) and "content" in msg:
            new_content = []
            for item in msg["content"]:
                if isinstance(item, dict):
                    if item.get("type") == "image" and "path" in item:
                        item = {**item, "image": item.pop("path")}
                    elif item.get("type") == "video" and "path" in item:
                        item = {**item, "video": item.pop("path")}
                new_content.append(item)
            normalized.append({"role": msg.get("role", "user"), "content": new_content})
        else:
            normalized.append(msg)
    return normalized

def cleanup_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

@app.post("/embed")
def embed(req: VLMRequest):
    with processing_lock:
        inputs = None
        outputs = None
        emb = None
        try:
            messages = normalize_messages(req.messages)
            image_inputs, video_inputs = process_vision_info(messages)
            text = embed_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            inputs = embed_processor(
                text=text,
                images=image_inputs,
                videos=video_inputs,
                return_tensors="pt"
            )
            
            if 'pixel_values' in inputs and inputs['pixel_values'] is not None:
                inputs['pixel_values'] = inputs['pixel_values'].unsqueeze(0)
            
            if 'image_grid_thw' in inputs and inputs['image_grid_thw'] is not None:
                inputs['image_grid_thw'] = inputs['image_grid_thw'].unsqueeze(0)
            
            if 'pixel_values_videos' in inputs and inputs['pixel_values_videos'] is not None:
                inputs['pixel_values_videos'] = inputs['pixel_values_videos'].unsqueeze(0)
            
            if 'video_grid_thw' in inputs and inputs['video_grid_thw'] is not None:
                inputs['video_grid_thw'] = inputs['video_grid_thw'].unsqueeze(0)
            
            inputs = {key: value.to(device) for key, value in inputs.items()}
            
            with torch.no_grad():
                outputs = embed_model(qry=inputs)
                emb = outputs["qry_reps"].squeeze()
                
                if emb.dtype == torch.bfloat16:
                    emb = emb.float()
                emb = emb.cpu().numpy()
            
            result = emb.tolist()
            
            return {"embedding": result}
        except Exception as e:
            print(f"Embedding error: {e}")
            import traceback
            traceback.print_exc()
            raise e
        finally:
            del inputs, outputs, emb
            cleanup_memory()

@app.post("/generate")
def generate(req: VLMRequest):
    with processing_lock:
        inputs = None
        out = None
        try:
            cleanup_memory()
            
            messages = normalize_messages(req.messages)
            
            for msg in messages:
                if isinstance(msg, dict) and "content" in msg:
                    for item in msg["content"]:
                        if isinstance(item, dict) and item.get("type") == "video":
                            if "max_pixels" not in item:
                                item["max_pixels"] = 360 * 420
                            if "fps" not in item and "nframes" not in item:
                                item["nframes"] = 32
            
            text = gen_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            
            inputs = gen_processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
            
            for key in list(inputs.keys()):
                if isinstance(inputs[key], torch.Tensor):
                    inputs[key] = inputs[key].to(device)
            
            with torch.no_grad():
                out = gen_model.generate(
                    **inputs,
                    max_new_tokens=min(req.max_tokens, 128),
                    do_sample=False,
                    use_cache=True
                )
                text_output = gen_processor.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()
            
            return {"text": text_output}
        except torch.cuda.OutOfMemoryError as e:
            cleanup_memory()
            print(f"OOM Error: {e}")
            return {"text": "Error: Video too large, please use shorter video or lower resolution", "error": "OOM"}
        except Exception as e:
            print(f"Generation error: {e}")
            import traceback
            traceback.print_exc()
            raise e
        finally:
            del inputs, out
            cleanup_memory()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)