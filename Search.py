#!/usr/bin/env python3
#import torch
import chromadb
import cv2
import tempfile
import os
import requests
import json
#from transformers import AutoProcessor, AutoModelForImageTextToText
import numpy as np
#from transformers import AutoProcessor, AutoModelForCausalLM
from PIL import Image
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import time

clip_duration = 30
#model = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
#model = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"

import requests
VLM_API = "http://localhost:8000"
time_retries = 2
max_tokens = 256

def clean_qwen3_output(text: str) -> str:
    import re
    return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

def api_retry(url, json_data, retries=4):
    for i in range(retries):
        try: return requests.post(url, json=json_data, timeout=100)
        except: 
            if i == retries-1: raise
            time.sleep(time_retries)

class VideoSearchEngine:
    def __init__(self, db_path="./video_db" + "_" + str(clip_duration)):
        #print("Loading Florence2...")
        #self.florence_processor = AutoProcessor.from_pretrained("microsoft/Florence-2-base", trust_remote_code=True)
        #self.florence_model = AutoModelForCausalLM.from_pretrained("microsoft/Florence-2-base", 
        #                                                        torch_dtype=torch.float32, 
        #                                                        trust_remote_code=True,
        #                                                        attn_implementation="eager")
        #self.florence_model.eval() 

        # print("Loading VLM...")
        # self.device = (
        #     torch.device("mps") if torch.backends.mps.is_available() 
        #     else torch.device("cuda") if torch.cuda.is_available() 
        #     else torch.device("cpu")
        # )
        # self.processor = AutoProcessor.from_pretrained(model,
        #                                                force_download=True,
        #                                                resume_download=False)
        # self.model = AutoModelForImageTextToText.from_pretrained(
        #     model,
        #     torch_dtype=torch.float32,
        #     force_download=True,
        #     resume_download=False
        # )
        # self.model.to(self.device)
        # print(f"DEBUG: Model device: {self.model.device}")
        
        self.client = chromadb.PersistentClient(path=db_path)
        try:
            self.collection = self.client.get_collection("video_clips")
            #print(f"Connected to DB with {self.collection.count()} clips")
        except Exception as e:
            print(f"Database not found: {e}")
            print("Run video indexer first!")
            exit(1)

    def extract_single_frame(self, video_path, frame_sec):
        """Extract single frame at specific timestamp"""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_number = int(frame_sec * fps)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        cap.release()
        
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(frame_rgb)
        return None

    def analyze_frame_with_florence2(self, video_path, frame_sec, query):
        """Analyze single frame with Florence2"""
        frame = self.extract_single_frame(video_path, frame_sec)
        if frame is None:
            return "Could not extract frame"
        
        try:
            # prompt = "<CAPTION_TO_PHRASE_GROUNDING>" + query
            # inputs = self.florence_processor(text=prompt, images=frame, return_tensors="pt")
            
            # with torch.no_grad():
            #     if hasattr(self.florence_model, 'past_key_values'):
            #         self.florence_model.past_key_values = None
                    
            #     outputs = self.florence_model.generate(
            #         **inputs,
            #         max_new_tokens=128,
            #         do_sample=False,
            #         use_cache=False, 
            #         pad_token_id=self.florence_processor.tokenizer.pad_token_id
            #     )
                
            #     generated_text = self.florence_processor.batch_decode(outputs, skip_special_tokens=False)[0]
                
            #     parsed_answer = self.florence_processor.post_process_generation(
            #         generated_text, 
            #         task=prompt, 
            #         image_size=(frame.width, frame.height)
            #     )
                
            #     return f"Frame Analysis at {frame_sec}s:\nDetailed Caption: {parsed_answer}"

            temp_image_path = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False).name
            frame.save(temp_image_path)

            messages = [{
                "role": "user", 
                "content": [
                    {"type": "image", "path": temp_image_path},
                    {"type": "text", "text": query}
                ]
            }]

            # inputs = self.processor.apply_chat_template(
            #     messages,
            #     add_generation_prompt=True,
            #     tokenize=True,
            #     return_dict=True,
            #     return_tensors="pt"
            # ).to(self.model.device, dtype=torch.float32)

            # with torch.no_grad():
            #     if hasattr(self.model, 'past_key_values'):
            #         self.model.past_key_values = None
                    
            #     outputs = self.model.generate(
            #         **inputs,
            #         max_new_tokens=128,
            #         do_sample=False,
            #         use_cache=False,
            #         pad_token_id=self.processor.tokenizer.pad_token_id
            #     )
                
            #     generated_ids = outputs[:, inputs['input_ids'].shape[1]:]
            #     response = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

            response = api_retry(f"{VLM_API}/generate", {"messages": messages, "max_tokens": max_tokens}).json()["text"]

            os.unlink(temp_image_path)
            return f"Frame Analysis at {frame_sec}s:\nResponse: {response}"
                
        except Exception as e:
            return f"Florence2 error: {e}"

    def extract_clip(self, video_path, start_sec, duration=clip_duration):
        """Extract video clip for captioning"""
        #print(f"    DEBUG: Extracting clip for captioning: {video_path} at {start_sec}s")
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"    DEBUG: Cannot open video for captioning")
            return None
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        #print(f"    DEBUG: Captioning - FPS: {fps}, Total frames: {total_frames}")
        
        start_frame = int(start_sec * fps)
        end_frame = min(int((start_sec + duration) * fps), total_frames)
        
        if start_frame >= total_frames:
            cap.release()
            return None

        temp_path = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
        #print(f"    DEBUG: Creating temp clip for captioning: {temp_path}")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ret, frame = cap.read()
        if not ret:
            cap.release()
            return None
            
        height, width = frame.shape[:2]
        out = cv2.VideoWriter(temp_path, fourcc, fps, (width, height))

        if not out.isOpened():
            cap.release()
            print(f"    DEBUG: VideoWriter failed to open")
            return None  

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for _ in range(end_frame - start_frame):
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
             
        cap.release()
        out.release()
        return temp_path
    
    def get_caption(self, video_path, start_time, end_time, user_query, query_image_path=None, query_video_path=None, video_query_start_sec=0):
        """Generate caption for video clip using user's query"""
        #print(f"  DEBUG: Getting caption for {video_path} [{start_time}-{end_time}s]")
        #print(f"  DEBUG: Caption query: '{user_query}'")
        #print(f"  DEBUG: Query image path: {query_image_path}")
        #print(f"  DEBUG: Query video path: {query_video_path}")
        
        try:
            temp_clip = self.extract_clip(video_path, start_time, end_time - start_time)
            if temp_clip is None:
                print(f"  DEBUG: Failed to extract clip for captioning")
                return "Caption unavailable"
            
            content = []            

            if query_image_path:
                content.append({"type": "image", "path": str(query_image_path)})
                #print(f"  DEBUG: Added query image to captioning content")

            if query_video_path:
                query_clip = self.extract_clip(query_video_path, video_query_start_sec, clip_duration)
                if query_clip:
                    content.append({"type": "video", "path": str(query_clip)})
                else:
                    print("Failed to extract query video clip, skipping")
            
            content.append({"type": "video", "path": str(temp_clip)})
            #content.append({"type": "text", "text": user_query})  
            content.append({"type": "text", "text": f"Describe EXACTLY what you see in this video. Do NOT reference YouTube or external sources. Focus on: {user_query}"})
            #print(f"  DEBUG: Caption content structure: {[item['type'] for item in content]}")
            
            messages = [{
                "role": "user",
                "content": content
            }]
            
            #print(f"  DEBUG: Processing caption with VLM...")
            # inputs = self.processor.apply_chat_template(
            #     messages,
            #     add_generation_prompt=True,
            #     tokenize=True,
            #     return_dict=True,
            #     return_tensors="pt"
            # ).to(self.model.device, dtype=torch.float32)
            
            # print(f"  DEBUG: Caption input shape: {inputs['input_ids'].shape}")
            
            # with torch.no_grad():
            #     outputs = self.model.generate(**inputs, max_new_tokens=128, do_sample=True)

            #     generated_ids = outputs[:, inputs['input_ids'].shape[1]:]
            #     caption = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            #     print(f"  DEBUG: Final caption after prompt removal: '{caption}'")
            response = api_retry(f"{VLM_API}/generate", {"messages": messages, "max_tokens": 128})
            caption = response.json()["text"]
            
            os.unlink(temp_clip)
            if query_video_path and 'query_clip' in locals() and query_clip:
                os.unlink(query_clip)
            return caption
            
        except Exception as e:
            if 'temp_clip' in locals() and temp_clip and os.path.exists(temp_clip):
                os.unlink(temp_clip)
            if 'query_clip' in locals() and query_clip and os.path.exists(query_clip):
                os.unlink(query_clip)
            print(f"  DEBUG: Caption exception: {type(e).__name__}: {str(e)}")
            return f"Caption error: {e}"

    def get_all_embedding(self, text, image_path=None, video_path=None, video_query_start_sec=0):
        """Generate embedding using VLM"""
        #print(f"DEBUG: Generating text embedding for: '{text}'")

        if image_path:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "path": str(image_path)},
                    {"type": "text", "text": text}
                    ]
            }]
        elif video_path:
            temp_clip = self.extract_clip(video_path, video_query_start_sec, clip_duration)
            if temp_clip is None:
                print(f"DEBUG: Failed to extract clip for embedding generation")
            messages = [{
                "role": "user",
                "content": [
                    {"type": "video", "path": str(temp_clip)},
                    {"type": "text", "text": text}
                    ]
            }]
        else:
             messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": text}
                    ]
            }]           
        # inputs = self.processor.apply_chat_template(
        #     messages,
        #     add_generation_prompt=True,
        #     tokenize=True,
        #     return_dict=True,
        #     return_tensors="pt"
        # ).to(self.model.device, dtype=torch.float32)
        
        # print(f"DEBUG: Text embedding input shape: {inputs['input_ids'].shape}")
        
        # with torch.no_grad():
        #     outputs = self.model(**inputs, output_hidden_states=True)
        #     print(f"DEBUG: VLM text embedding raw output shape: {outputs.hidden_states[-1].shape}")
        #     embedding = outputs.hidden_states[-1].mean(dim=1).squeeze().cpu().numpy()
        #     #embedding += outputs.hidden_states[-1].amax(dim=1).squeeze().cpu().numpy()
        #     #hidden = outputs.hidden_states[-2]
        #     #mean_pool = hidden.mean(dim=1)
        #     #max_pool, _ = hidden.max(dim=1)
        #     #embedding = torch.cat([mean_pool, max_pool], dim=-1)
        #     #embedding = embedding.squeeze().cpu().numpy()
        #     #embedding = embedding / np.linalg.norm(embedding)
        #     print(f"DEBUG: Text embedding shape: {embedding.shape}")
        #     #print(f"DEBUG: Text embedding sample values: {embedding[:5]}")

        response = api_retry(f"{VLM_API}/embed", {"messages": messages})
        embedding = np.array(response.json()["embedding"])

        if 'temp_clip' in locals() and temp_clip and os.path.exists(temp_clip):
            os.unlink(temp_clip)   
        return embedding
    
    def caption_all(self, query, image_path=None, video_path=None, video_query_start_sec=0):
        """Generate caption for query image and video"""

        if image_path:
            #print(f"DEBUG: Captioning image: {image_path}")

            try:
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "path": str(image_path)},
                        #{"type": "text", "text": f"""Describe what you see in this image regarding: "{query}" """}
                        {"type": "text", "text": f"Describe EXACTLY what you see in this image/video. Do NOT reference YouTube or say 'you can find'. Focus on actual visual content: {query}"}
                    ]
                }]
                
                # inputs = self.processor.apply_chat_template(
                #     messages,
                #     add_generation_prompt=True,
                #     tokenize=True,
                #     return_dict=True,
                #     return_tensors="pt"
                # ).to(self.model.device, dtype=torch.float32)
                
                # with torch.no_grad():
                #     outputs = self.model.generate(**inputs, max_new_tokens=128, do_sample=True)

                #     generated_ids = outputs[:, inputs['input_ids'].shape[1]:]
                #     caption = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

                response = api_retry(f"{VLM_API}/generate", {"messages": messages, "max_tokens": max_tokens})
                caption = response.json()["text"]
                
                #print(f"DEBUG: Image caption: '{caption}'")
                return caption
                
            except Exception as e:
                print(f"DEBUG: Image caption error: {e}")
                return f"Image caption error: {e}"
        if video_path:
            query_clip = self.extract_clip(video_path, video_query_start_sec, clip_duration)
            if query_clip is None:
                print(f"DEBUG: Failed to extract clip for captioning")
            #else:    
            #    print(f"DEBUG: Captioning video: {video_path}")
            try:
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "video", "path": str(query_clip)},
                        {"type": "text", "text": f"""Describe what you see in this video regarding: "{query}" """}
                    ]
                }]
                
                # inputs = self.processor.apply_chat_template(
                #     messages,
                #     add_generation_prompt=True,
                #     tokenize=True,
                #     return_dict=True,
                #     return_tensors="pt"
                # ).to(self.model.device, dtype=torch.float32)
                
                # with torch.no_grad():
                #     outputs = self.model.generate(**inputs, max_new_tokens=128, do_sample=True)

                #     generated_ids = outputs[:, inputs['input_ids'].shape[1]:] 
                #     caption = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

                response = api_retry(f"{VLM_API}/generate", {"messages": messages, "max_tokens": max_tokens})
                caption = response.json()["text"]
                #print(f"DEBUG: Video caption: '{caption}'")
                if query_clip and os.path.exists(query_clip):
                    os.unlink(query_clip) 
                return caption
                
            except Exception as e:
                if 'query_clip' in locals() and query_clip and os.path.exists(query_clip):
                    os.unlink(query_clip) 
                print(f"DEBUG: Video caption error: {e}")
                return f"Video caption error: {e}"

    def enhance_query_with_llm(self, original_text, caption):
        """Use LLM to combine original text with image or video caption into enhanced query"""
        #print(f"DEBUG: Enhancing query with LLM")
        #print(f"DEBUG: Original text: '{original_text}'")
        #print(f"DEBUG: Image or Video caption: '{caption}'")
        
        try:
            enhance_prompt = f"""User query: "{original_text}"
Visual description: "{caption}"

Task: Rewrite the user query as ONE very short natural language sentence for comparing visual content.
Rules:
- Maximum length: One VERY VERY SHORT sentence like an INSTRUCTION.
- ALWAYS start with: "Comparing this with other videos ..."
- Preserve the main intent of the user query.

Enhanced query:"""

            #print(f"DEBUG: Sending enhancement prompt to LLM...")
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": enhance_prompt,
                    "stream": False,
                    "options": {"temperature": 0.1},
                    "max_tokens": 1000
                },
                timeout=5000
            )
            
            if response.status_code == 200:
                result = response.json()
                enhanced_query = result.get('response', original_text).strip()
                #print(f"DEBUG: Enhanced query: '{enhanced_query}'")
                return clean_qwen3_output(enhanced_query)
            else:
                print(f"DEBUG: LLM enhancement failed: {response.status_code}")
                return original_text
                
        except Exception as e:
            print(f"DEBUG: Query enhancement error: {e}")
            return original_text

    def search(self, query, image_path=None, video_path=None, video_query_start_sec=0, top_k=10):
        """Search for video clips - supports text-only or image+text or video+text queries"""

        if image_path:
            #print(f"Searching: '{query}' with image: {image_path}")
            
            #print("Captioning query image...")
            image_caption = self.caption_all(query, image_path=image_path)

            #print("Enhancing query...")
            enhanced_query = self.enhance_query_with_llm(query, image_caption)
            #print(f"Enhanced query: '{enhanced_query}'")
            
            query_embedding = self.get_all_embedding(enhanced_query, image_path)
        elif video_path:
            #print(f"Searching: '{query}' with video: {video_path}")
            
            #print("Captioning query video...")
            video_caption = self.caption_all(query, video_path=video_path, video_query_start_sec=video_query_start_sec)
            
            #print("Enhancing query...")
            enhanced_query = self.enhance_query_with_llm(query, video_caption)
            #print(f"Enhanced query: '{enhanced_query}'")
            
            query_embedding = self.get_all_embedding(enhanced_query, video_path=video_path, video_query_start_sec=video_query_start_sec)
        else:
            #print(f"Searching: '{query}'")
            query_embedding = self.get_all_embedding(query)
        
        #print(f"DEBUG: Querying ChromaDB for top {top_k} results...")
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
        
        #print(f"DEBUG: ChromaDB returned {len(results['ids'][0]) if results['ids'][0] else 0} results")
        
        matches = []
        if results['ids'][0]:
            for i in range(len(results['ids'][0])):
                meta = results['metadatas'][0][i]
                #print(f"DEBUG: Processing result {i+1}: {results['ids'][0][i]}")
                #print(f"DEBUG: Metadata keys: {list(meta.keys())}")
                #print(f"DEBUG: Distance: {results['distances'][0][i]}")

                # detected_objects = {}
                # if 'detected_objects' in meta and meta['detected_objects']:
                #     try:
                #         detected_objects = json.loads(meta['detected_objects'])
                #         print(f"DEBUG: Parsed {len(detected_objects)} object frames")
                #     except (json.JSONDecodeError, TypeError) as e:
                #         print(f"DEBUG: Object JSON parse error: {e}")
                #         detected_objects = {}
                
                # detected_poses = {}
                # if 'detected_poses' in meta and meta['detected_poses']:
                #     try:
                #         detected_poses = json.loads(meta['detected_poses'])
                #         print(f"DEBUG: Parsed {len(detected_poses)} pose frames")
                #     except (json.JSONDecodeError, TypeError) as e:
                #         print(f"DEBUG: Pose JSON parse error: {e}")
                #         detected_poses = {}
                
                # detected_audio = {}
                # if 'detected_audio' in meta and meta['detected_audio']:
                #     try:
                #         detected_audio = json.loads(meta['detected_audio'])
                #         print(f"DEBUG: Parsed audio data: {detected_audio}")
                #     except (json.JSONDecodeError, TypeError) as e:
                #         print(f"DEBUG: Audio JSON parse error: {e}")
                #         detected_audio = {}
                
                matches.append({
                    'video_id': meta['video_id'],
                    'start_time': meta['start_time'],
                    'end_time': meta['end_time'],
                    'video_path': meta['video_path'],
                    #'detected_objects': detected_objects,
                    #'detected_poses': detected_poses,
                    #'detected_audio': detected_audio,
                    'score': np.abs(results['distances'][0][i])
                })
                
        #print(f"DEBUG: Formatted {len(matches)} matches")
        if image_path or video_path:
            return matches, enhanced_query
        else:
            return matches, query

    def query_llm_ollama(self, user_query, evidence_data):
        """Send evidence to LLM via Ollama for final analysis"""
        #print(f"DEBUG: Preparing LLM analysis for {len(evidence_data)} evidence items")
        
        try:
            evidence_list = ""
            if evidence_data:
                for idx, item in enumerate(evidence_data):
                    #print(f"DEBUG: Processing evidence {idx+1}: {item['video_id']} [{item['start_time']}-{item['end_time']}s]")
                    #print(f"DEBUG: Caption: '{item['caption']}'")
                    
                    metadata_info = ""
                    
                    # if item.get('detected_objects'):
                    #     objects = [obj['object'] for frame_data in item['detected_objects'].values() for obj in frame_data]
                    #     unique_objects = ', '.join(set(objects))
                    #     metadata_info += f" | Objects: {unique_objects}"
                    #     print(f"DEBUG: Summarized objects: {unique_objects}")
                    
                    # if item.get('detected_poses'):
                    #     pose_frame_count = len(item['detected_poses'])
                    #     total_people = sum(len(frame_people) for frame_people in item['detected_poses'].values())
                    #     metadata_info += f" | Poses: {total_people} people detected across {pose_frame_count} frames"
                    #     print(f"DEBUG: Summarized poses: {total_people} people across {pose_frame_count} frames")
                    
                    # if item.get('detected_audio'):
                    #     audio_data = item['detected_audio']
                    #     if audio_data.get('caption'):
                    #         metadata_info += f" | Audio caption: {audio_data['caption']}"
                    #         print(f"DEBUG: Audio caption: {audio_data['caption']}")
                    
                    evidence_entry = f"{item['video_id']}, [{item['start_time']}-{item['end_time']}s], video caption: {item['caption']} {metadata_info}\n"
                    #print(f"DEBUG: Evidence entry length: {len(evidence_entry)}")
                    evidence_list += evidence_entry

            #print(f"DEBUG: Evidences:\n {evidence_list}")
            analysis_prompt = analysis_prompt = f"""Question: "{user_query}"

Videos analysis:
{evidence_list if evidence_list else "No relevant video clips found."}

You are a strict formatter. 
You MUST always answer in the following format:

ANSWER:
[Clearly summarize what ALL videos do or do not show in relation to the question.]

Instructions:
- Only use the evidences provided.
- The video file NAME alone is NOT evidence.
- Do NOT infer, guess, or add external knowledge.
- If no relevant clips are found, write this explicitly in ANSWER.
- Do NOT output anything before or after ANSWER.
"""
            
            #print(f"DEBUG: Calling Ollama API...")
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": analysis_prompt,
                    "stream": False,
                    "options": {"temperature": 0.1},
                    "max_tokens": 1000
                },
                timeout=5000
            )
            
            #print(f"DEBUG: Ollama response status: {response.status_code}")
            
            if response.status_code == 200:
                result = response.json()
                llm_response = result.get('response', 'Analysis unavailable')
                return clean_qwen3_output(llm_response)
            else:
                return f"Ollama error: {response.status_code}"
                
        except Exception as e:
            print(f"DEBUG: LLM analysis exception: {type(e).__name__}: {str(e)}")
            return f"Analysis error: {e}"

    def intelligent_search(self, query, image_path=None, video_path=None, video_query_start_sec=0, top_k=10):
        """Perform hidden search and get LLM analysis"""
        #print(f"Analyzing: '{query}'")
        #print(f"DEBUG: Image path: {image_path}")
        #print(f"DEBUG: Video path: {video_path}")
        #print(f"DEBUG: Top K: {top_k}")
        #print("Searching video collection...")
        
        matches, query = self.search(query, image_path, video_path, video_query_start_sec, top_k)
        
        if not matches:
            print("DEBUG: No matches found")
            return "No relevant video content found in your collection."
        
        #print(f"DEBUG: Found {len(matches)} matches")
        
        #print("Analyzing video content...")
        evidence_data = []
        
        for idx, match in enumerate(matches):
            #print(f"DEBUG: Processing match {idx+1}/{len(matches)}: {match['video_id']}")
            #print(f"DEBUG: Match details - start: {match['start_time']}, end: {match['end_time']}, score: {match['score']}")
            
            caption = self.get_caption(
                match['video_path'], 
                match['start_time'], 
                match['end_time'], 
                f"{query}",
                query_image_path=image_path,
                query_video_path=video_path,
                video_query_start_sec=video_query_start_sec
            )
            
            evidence_item = {
                'video_id': match['video_id'],
                'start_time': match['start_time'],
                'end_time': match['end_time'],
                'caption': caption,
                #'detected_objects': match['detected_objects'],
                #'detected_poses': match['detected_poses'],
                #'detected_audio': match['detected_audio']
            }
            
            #print(f"DEBUG: Evidence item created with caption: '{caption}'")
            evidence_data.append(evidence_item)
        
        #print("Getting expert analysis...")
        final_answer = self.query_llm_ollama(query, evidence_data)
        
        return final_answer, matches, query, evidence_data

    def parse_target_query(self, query):
        """Parse in_video:/path/to/video.mp4:start:end query format"""
        parts = query[6+3:].split(' ', 1) 
        if len(parts) != 2:
            return None, None, None, None
            
        video_info, text_query = parts[0], parts[1]
        path_parts = video_info.rsplit(':', 2) 
        
        if len(path_parts) != 3:
            return None, None, None, None
            
        video_path, start_sec, end_sec = path_parts[0], int(path_parts[1]), int(path_parts[2])
        
        if not os.path.exists(video_path):
            return None, None, None, None
        return video_path, start_sec, end_sec, text_query

    # def get_existing_metadata(self, video_id, start_time):
    #     """Retrieve existing metadata from ChromaDB if available"""
    #     clip_id = f"{video_id}_{start_time}"

    #     try:
    #         existing = self.collection.get(ids=[clip_id])
    #         if existing['ids']:
    #             metadata = existing['metadatas'][0]
    #             return {
    #                 #'detected_objects': json.loads(metadata.get('detected_objects', '{}')),
    #                 #'detected_poses': json.loads(metadata.get('detected_poses', '{}')), 
    #                 'detected_audio': json.loads(metadata.get('detected_audio', '{}'))
    #             }
    #     except Exception as e:
    #         print(f"DEBUG: Error retrieving metadata: {e}")
    #     #return {'detected_objects': {}, 'detected_poses': {}, 'detected_audio': {}}
    #     return {'detected_audio': {}}

    def process_target_video(self, video_path, start_sec, end_sec, query):
        """Process specific video segment into clips and analyze"""
        #print(f"Processing target video: {video_path} [{start_sec}-{end_sec}s]")
        
        video_id = os.path.splitext(os.path.basename(video_path))[0]
        duration = end_sec - start_sec
        num_clips = max(1, int(duration // clip_duration))
        
        evidence_data = []
        
        for i in range(num_clips):
            clip_start = start_sec + (i * clip_duration)
            clip_end = min(clip_start + clip_duration, end_sec)
            clip_duration_actual = clip_end - clip_start
            
            #print(f"DEBUG: Processing clip {i+1}/{num_clips}: [{clip_start}-{clip_end}s]")
            
            caption = self.get_caption(video_path, clip_start, clip_end, query)
            
            #existing_metadata = self.get_existing_metadata(video_id, clip_start)
            
            evidence_item = {
                'video_id': video_id,
                'start_time': clip_start,
                'end_time': clip_end,
                'caption': caption,
                #'detected_objects': existing_metadata['detected_objects'],
                #'detected_poses': existing_metadata['detected_poses'],
                #'detected_audio': existing_metadata['detected_audio']
            }
            
            evidence_data.append(evidence_item)
        
        return evidence_data

    def summarize_target_analysis(self, user_query, evidence_data, video_path, start_sec, end_sec):
        """Send target video evidence to LLM for summarization"""
        #print(f"DEBUG: Summarizing target video analysis")
        
        try:
            evidence_list = ""
            for idx, item in enumerate(evidence_data):
                metadata_info = ""
                
                # if item.get('detected_objects'):
                #     objects = [obj['object'] for frame_data in item['detected_objects'].values() for obj in frame_data]
                #     unique_objects = ', '.join(set(objects))
                #     metadata_info += f" | Objects: {unique_objects}"

                # if item.get('detected_poses'):
                #     pose_frame_count = len(item['detected_poses'])
                #     total_people = sum(len(frame_people) for frame_people in item['detected_poses'].values())
                #     metadata_info += f" | Poses: {total_people} people across {pose_frame_count} frames"

                #if item.get('detected_audio') and item['detected_audio'].get('caption'):
                #    metadata_info += f" | Audio: {item['detected_audio']['caption']}"
                
                evidence_entry = f"Clip {idx+1}: [{item['start_time']}-{item['end_time']}s] | Caption: {item['caption']}{metadata_info}\n"
                evidence_list += evidence_entry
            
            analysis_prompt = f"""Target Video Analysis Request: "{user_query}"
Video: {os.path.basename(video_path)} [{start_sec}-{end_sec}s]

Clip Analysis:
{evidence_list}

You are analyzing a specific video segment. Provide a comprehensive summary that:
1. Describes what happens throughout the video segment
2. Answers the user's specific query
3. Uses ALL clip evidence provided
4. Use the video file name and timestamps if want to referrence

SUMMARY:
[Your comprehensive analysis here]
"""

            response = requests.post(
                "http://localhost:11434/api/generate", 
                json={
                    "model": "qwen3",
                    "prompt": analysis_prompt,
                    "stream": False,
                    "options": {"temperature": 0.1},
                    "max_tokens": 1000
                },
                timeout=5000
            )
            
            if response.status_code == 200:
                result = response.json()
                return clean_qwen3_output(result.get('response', 'Analysis unavailable'))
            else:
                return f"Ollama error: {response.status_code}"
                
        except Exception as e:
            return f"Summary error: {e}"

def main():
    try:
        searcher = VideoSearchEngine()
    except SystemExit:
        return
        
    print("\nIntelligent Video Search Ready!")
    print("The system will search your videos and provide expert analysis.")
    print("Text search: just type your query")
    print("Image+text search: type 'image_query:/path/to/image.jpg your query here'")
    print("Frame+text search: type 'frame_query:/path/to/video.mp4:frame_sec your query here'")
    print("Video+text search: type 'video_query:/path/to/video.mp4:start_sec your query here'")
    print("Frame analysis: type 'in_frame:/path/to/video.mp4:frame_sec your query here'")
    print("Target video search: type 'in_video:/path/to/video.mp4:start:end your query here'")
    print("Type 'quit' to exit\n")
    
    while True:
        query = input("Query: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            break
            
        if not query:
            continue
            
        try:
            #print(f"DEBUG: Raw input query: '{query}'")
            image_path = None
            video_path = None
            video_query_start_sec = 0
            if query.startswith('image_query:'):
                parts = query[6+6:].split(' ', 1) 
                if len(parts) == 2:
                    image_path, query = parts[0], parts[1]
                    #print(f"DEBUG: Parsed image path: '{image_path}', query: '{query}'")
                    if not os.path.exists(image_path):
                        print(f"Image not found: {image_path}\n")
                        continue
                else:
                    print("Format: image_query:/path/to/image.jpg your query here\n")
                    continue
                answer, _, _, _ = searcher.intelligent_search(query, image_path=image_path)
            elif query.startswith('frame_query:'):
                parts = query[6+6:].split(' ', 1)
                if len(parts) == 2:
                    video_info, query = parts[0], parts[1]
                    path_parts = video_info.split(':')
                    if len(path_parts) == 2:
                        video_path, frame_sec = path_parts[0], float(path_parts[1])
                        if not os.path.exists(video_path):
                            print(f"Video not found: {video_path}\n")
                            continue
                        
                        frame_image = searcher.extract_single_frame(video_path, frame_sec)
                        if frame_image is None:
                            print(f"Could not extract frame at {frame_sec}s\n")
                            continue
                            
                        temp_image_path = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False).name
                        frame_image.save(temp_image_path)
                        
                        answer, _, _, _ = searcher.intelligent_search(query, image_path=temp_image_path)
                        
                        os.unlink(temp_image_path)
                    else:
                        print("Format: frame_query:/path/to/video.mp4:frame_sec your query here\n")
                        continue
                else:
                    print("Format: frame_query:/path/to/video.mp4:frame_sec your query here\n")
                    continue
            elif query.startswith('video_query:'):
                parts = query[6+6:].split(' ', 1)
                if len(parts) == 2:
                    video_path_raw, query = parts[0], parts[1]
                    if ':' in video_path_raw:
                        video_path, video_query_start_sec = video_path_raw.rsplit(':', 1); video_query_start_sec = int(video_query_start_sec)
                        #print(f"DEBUG: Parsed video path: '{video_path}', query: '{query}'")
                    else:
                        print(f" Please provide start_sec\n")
                        continue
                    if not os.path.exists(video_path):
                        print(f"Video not found: {video_path}\n")
                        continue
                else:
                    print("Format: video_query:/path/to/video.mp4:start_sec your query here\n")
                    continue
                answer, _, _, _ = searcher.intelligent_search(query, video_path=video_path, video_query_start_sec=video_query_start_sec)
            elif query.startswith('in_video:'):
                target_video_path, target_start_sec, target_end_sec, target_query = searcher.parse_target_query(query)
                if not all([target_video_path, target_start_sec is not None, target_end_sec is not None, target_query]):
                    print("Format: in_video:/path/to/video.mp4:start:end your query here\n")
                    continue
                
                #print(f"DEBUG: Parsed target - video: '{target_video_path}', start: {target_start_sec}, end: {target_end_sec}, query: '{target_query}'")
                
                evidence_data = searcher.process_target_video(target_video_path, target_start_sec, target_end_sec, target_query)                
                answer = searcher.summarize_target_analysis(target_query, evidence_data, target_video_path, target_start_sec, target_end_sec)
                #print(f"\n{answer}\n")
                continue
            elif query.startswith('in_frame:'):
                parts = query[6+3:].split(' ', 1)
                if len(parts) == 2:
                    video_info, query_text = parts[0], parts[1]
                    path_parts = video_info.split(':')
                    
                    if len(path_parts) == 2:
                        video_path, frame_sec = path_parts[0], float(path_parts[1])
                        
                        if not os.path.exists(video_path):
                            print(f"Video not found: {video_path}\n")
                            continue
                        
                        answer = searcher.analyze_frame_with_florence2(video_path, frame_sec, query_text)
                        #print(f"\n{answer}\n")
                        continue
                    else:
                        print("Format: in_frame:/path/to/video.mp4:frame_sec query here\n")
                        continue
                else:
                    print("Format: in_frame:/path/to/video.mp4:frame_sec query here\n")
                    continue
            else:
                answer, _, _, _ = searcher.intelligent_search(query)
            #print(f"\n{answer}\n")
                
        except Exception as e:
            print(f"DEBUG: Main exception: {type(e).__name__}: {str(e)}")
            print(f"Search error: {e}\n")

if __name__ == "__main__":
    main()