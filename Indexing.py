#!/usr/bin/env python3
#import torch
import chromadb
import cv2
#from transformers import AutoProcessor, AutoModelForImageTextToText
from pathlib import Path
import time
import tempfile
import json
#from ultralytics import YOLO
import numpy as np
import requests
import librosa
import soundfile as sf
import subprocess
#from mellow.mellow import MellowWrapper
import numpy as np
from scipy.io.wavfile import write
from pathlib import Path
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
from PIL import Image
import time

clip_duration = 30
#model = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
#model = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"

import requests
VLM_API = "http://localhost:8000"
time_retries = 2

#object_pose_sampling_rate = 1

# def create_silent_audio(filepath, duration=clip_duration, sample_rate=44100):
#     silence = np.zeros(int(duration * sample_rate))
#     write(filepath, sample_rate, silence.astype(np.int16))
#     return filepath

# silent_path = create_silent_audio("./silent.wav")

def api_retry(url, json_data, retries=4):
    for i in range(retries):
        try: return requests.post(url, json=json_data, timeout=100)
        except: 
            if i == retries-1: raise
            time.sleep(time_retries)

class VideoIndexer:
    def __init__(self, video_dir="./videos", instruction_file="./Instructions.json", video_db_path="./video_db" + "_" + str(clip_duration), instruction_db_path="./instruction_db" + "_" + str(clip_duration)):
        #print("Loading VLM...")
        
        # self.device = (
        #     torch.device("mps") if torch.backends.mps.is_available() 
        #     else torch.device("cuda") if torch.cuda.is_available() 
        #     else torch.device("cpu")
        # )
        # self.processor = AutoProcessor.from_pretrained(model,
        #                                                force_download=True,
        #                                                resume_download=False
        #                                                )
        # self.model = AutoModelForImageTextToText.from_pretrained(
        #     model,
        #     torch_dtype=torch.float32,
        #     force_download=True,
        #     resume_download=False
        # )
        # self.model.to(self.device)
        # print(f"DEBUG: Model device: {self.model.device}")
        
        #print("Loading YOLO...")
        #self.yolo = YOLO('yolov8n.pt')
        
        #print("Loading YOLO-Pose...")
        #self.yolo_pose = YOLO('yolov8n-pose.pt')

        #print("Loading Mellow...")
        #self.mellow_model = MellowWrapper(config="v0", model="v0", device="cpu", use_cuda=False)
        
        self.client = chromadb.PersistentClient(path=video_db_path)
        self.collection = self.client.get_or_create_collection("video_clips")

        self.client_instruction = chromadb.PersistentClient(path=instruction_db_path)
        self.collection_instruction = self.client_instruction.get_or_create_collection("instructions")
        
        self.video_dir = Path(video_dir)
        os.makedirs(video_dir, exist_ok=True)

        self.instruction_file = instruction_file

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

    def load_instructions(self):
        """Load Instructions.json and embed all instructions into ChromaDB"""
        #print("Loading and embedding instructions...")
        
        if not os.path.exists(self.instruction_file):
            print(f"Instructions file not found: {self.instruction_file}")
            return
            
        with open(self.instruction_file, 'r') as f:
            instructions = json.load(f)
        
        embeddings = []
        metadatas = []
        ids = []
        
        for inst_id, instruction in instructions.items():
            print(f"  Processing instruction {inst_id}: {instruction['text']}")
            
            if 'video' in instruction:

                video_info = instruction['video']
                if ':' in video_info:
                    video_path, _video_query_start_sec = video_info.rsplit(':', 1)
                    video_query_start_sec = int(_video_query_start_sec)
                else:
                    video_path, video_query_start_sec = video_info, 0
                
                embedding = self.get_all_embedding(
                    instruction['text'], 
                    video_path=video_path,
                    video_query_start_sec=video_query_start_sec
                )
            elif 'image' in instruction:
                embedding = self.get_all_embedding(
                    instruction['text'], 
                    image_path=instruction['image']
                )
            elif 'frame' in instruction:
                frame_info = instruction['frame']
                if ':' in frame_info:
                    video_path, frame_sec_str = frame_info.rsplit(':', 1)
                    frame_sec = float(frame_sec_str)
                else:
                    print(f"Invalid frame format for instruction {inst_id}: {frame_info}")
                    continue
                    
                frame_image = self.extract_single_frame(video_path, frame_sec)
                if frame_image is None:
                    print(f"Could not extract frame at {frame_sec}s from {video_path}")
                    continue
                    
                temp_image_path = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False).name
                frame_image.save(temp_image_path)
                
                try:
                    embedding = self.get_all_embedding(
                        instruction['text'], 
                        image_path=temp_image_path
                    )
                finally:
                    if os.path.exists(temp_image_path):
                        os.unlink(temp_image_path)
            else:
                embedding = self.get_all_embedding(instruction['text'])
            
            embeddings.append(embedding.tolist())
            metadatas.append(instruction)
            ids.append(inst_id)
        
        self.collection_instruction.add(
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Embedded {len(instructions)} instructions into database")
        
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
    
    def get_embedding(self, video_path):
        """Extract pure video embedding using VLM hidden states"""
        #print(f"    DEBUG: Generating embedding for {video_path}")
        messages = [{
            "role": "user",
            "content": [
                {"type": "video", "path": str(video_path)}
            ]
        }]
        #print(f"    DEBUG: Embedding messages: {messages}")
        
        # inputs = self.processor.apply_chat_template(
        #     messages,
        #     add_generation_prompt=True,
        #     tokenize=True,
        #     return_dict=True,
        #     return_tensors="pt"
        # ).to(self.model.device, dtype=torch.float32)
        # print(f"    DEBUG: Embedding input shape: {inputs['input_ids'].shape}")
        
        # with torch.no_grad():
        #     outputs = self.model(**inputs, output_hidden_states=True)
        #     print(f"    DEBUG: VLM embedding raw output shape: {outputs.hidden_states[-1].shape}")
        #     embedding = outputs.hidden_states[-1].mean(dim=1).squeeze().cpu().numpy()
        #     #embedding += outputs.hidden_states[-1].amax(dim=1).squeeze().cpu().numpy()
        #     #hidden = outputs.hidden_states[-2]
        #     #mean_pool = hidden.mean(dim=1)
        #     #max_pool, _ = hidden.max(dim=1)
        #     #embedding = torch.cat([mean_pool, max_pool], dim=-1)
        #     #embedding = embedding.squeeze().cpu().numpy()
        #     #embedding = embedding / np.linalg.norm(embedding)
        #     print(f"    DEBUG: Generated embedding shape: {embedding.shape}")
        #     #print(f"    DEBUG: Embedding sample values: {embedding[:5]}")
        response = api_retry(f"{VLM_API}/embed", {"messages": messages})
        embedding = np.array(response.json()["embedding"])
        return embedding
    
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
    
    def index_video(self, video_path):
        """Process single video into clips"""
        print(f"Processing: {video_path.name}")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"  Error: Cannot open video")
            return
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        num_clips = int(duration // clip_duration)
        cap.release()
        
        #print(f"  DEBUG: Video FPS: {fps}, Duration: {duration}s, Clips to create: {num_clips}")
        
        video_id = video_path.stem
        indexed_count = 0
        
        for i in range(num_clips):
            start_time = i * clip_duration
            clip_id = f"{video_id}_{start_time}"
            
            #print(f"  DEBUG: Processing clip {i+1}/{num_clips} - ID: {clip_id}")
            existing = self.collection.get(ids=[clip_id])
            if existing['ids']:
                print(f"  DEBUG: Clip {clip_id} already exists, skipping")
                continue
                
            try:
                temp_clip = self.extract_clip(video_path, start_time)
                if temp_clip is None:
                    print(f"  DEBUG: Failed to extract clip at {start_time}s")
                    continue

                #print(f"  DEBUG: Generating embedding for clip {start_time}s")
                embedding = self.get_embedding(temp_clip)

                #print(f"  DEBUG: Detecting instructions for clip {start_time}s") 
                self.detect_instruction(embedding, video_id, start_time, start_time + clip_duration)

                #print(f"  DEBUG: Detecting objects for clip {start_time}s")
                #detected_objects = self.detect_objects(temp_clip)
                
                #print(f"  DEBUG: Detecting poses for clip {start_time}s")
                #detected_poses = self.detect_poses(temp_clip)
                
                #print(f"  DEBUG: Detecting audio for clip {start_time}s")
                #detected_audio = self.detect_audio(video_path, start_time)
                
                metadata = {
                    "video_id": video_id,
                    "start_time": start_time,
                    "end_time": start_time + clip_duration,
                    "video_path": str(video_path),
                    #"detected_objects": json.dumps(detected_objects),
                    #"detected_poses": json.dumps(detected_poses),
                    #"detected_audio": json.dumps(detected_audio)
                }
                #print(f"  DEBUG: Metadata keys: {list(metadata.keys())}")
                #print(f"  DEBUG: Objects JSON length: {len(metadata['detected_objects'])}")
                #print(f"  DEBUG: Poses JSON length: {len(metadata['detected_poses'])}")
                #print(f"  DEBUG: Audio JSON length: {len(metadata['detected_audio'])}")
                
                self.collection.add(
                    embeddings=[embedding.tolist()],
                    metadatas=[metadata],
                    ids=[clip_id]
                )
                #print(f"  DEBUG: ChromaDB add result for {clip_id} - success")
                #print(f"  DEBUG: Collection count after add: {self.collection.count()}")
                
                os.unlink(temp_clip)
                indexed_count += 1
                #print(f"  ✓ {start_time}s - Objects: {len(detected_objects)} frames | Poses: {len(detected_poses)} frames | Audio: {'✓' if detected_audio.get('caption') else '✗'}")
                #print(f" Audio: {'✓' if detected_audio.get('caption') else '✗'}")
                
            except Exception as e:
                print(f"  ✗ {start_time}s: {e}")
                print(f"  DEBUG: Exception details: {type(e).__name__}: {str(e)}")
                if 'temp_clip' in locals() and os.path.exists(temp_clip):
                    os.unlink(temp_clip)
        
        print(f"  Indexed {indexed_count} clips")
    
    # def detect_audio(self, video_path, start_sec):
    #     """Extract audio chunk and get caption"""
    #     temp_audio = tempfile.NamedTemporaryFile(suffix='.wav', delete=False).name
        
    #     try:
    #         subprocess.run([
    #             'ffmpeg', '-y',
    #             '-i', str(video_path),
    #             '-ss', str(start_sec), '-t', str(clip_duration),
    #             '-vn', '-acodec', 'pcm_s16le', '-ar', '44100', '-ac', '1',
    #             str(temp_audio) 
    #         ], stderr=subprocess.PIPE, check=True)   

    #         data = {
    #             "audio_path": os.path.abspath(temp_audio),
    #             "prompt": "What is the primary sound event present in the clip?"
    #         }
 
    #         messages = [[data["audio_path"], data["audio_path"], data["prompt"]]]
    #         response = self.mellow_model.generate(examples=messages, max_len=64, top_p=0.8, temperature=0.1)
    #         caption = response[0]
            
    #         os.unlink(temp_audio)
    #         return {"caption": caption}
                
    #     except Exception as e:
    #         print(f"    Audio detection error: {e}")
    #         if os.path.exists(temp_audio):
    #             os.unlink(temp_audio)
    #         return {"caption": ""}
    
    # def detect_objects(self, video_path):
    #     """Process video at 1fps and return frame-by-frame object data"""
    #     print(f"    DEBUG: Detecting objects in {video_path}")
    #     cap = cv2.VideoCapture(str(video_path))
        
    #     if not cap.isOpened():
    #         print(f"    DEBUG: Cannot open video for object detection")
    #         return {}
            
    #     fps = cap.get(cv2.CAP_PROP_FPS)
    #     frame_interval = int(fps * object_pose_sampling_rate)
    #     print(f"    DEBUG: Objects - FPS: {fps}, Frame interval: {frame_interval}")
        
    #     objects_data = {}
    #     frame_count = 0
    #     processed_frame = 0
        
    #     while True:
    #         ret, frame = cap.read()
    #         if not ret:
    #             break

    #         if frame_count % frame_interval == 0:
    #             try:
    #                 results = self.yolo(frame, verbose=False)
                    
    #                 frame_objects = []
    #                 for result in results:
    #                     for box in result.boxes:
    #                         class_name = self.yolo.names[int(box.cls)]
    #                         bbox = box.xyxy[0].tolist() 
    #                         confidence = float(box.conf[0])
    #                         if confidence > 0.6:
    #                             frame_objects.append({
    #                                 "object": class_name,
    #                                 "bbox": bbox,
    #                                 "confidence": confidence
    #                             })
                    
    #                 if frame_objects:
    #                     objects_data[f"frame{processed_frame}"] = frame_objects
    #                     print(f"    DEBUG: Frame {processed_frame}: Found {len(frame_objects)} objects")
    #                 print(f"    DEBUG: Frame {processed_frame} objects data: {frame_objects}")
                    
    #                 processed_frame += 1
                    
    #             except Exception as e:
    #                 print(f"    YOLO error on frame: {e}")
    #                 continue
                    
    #         frame_count += 1
        
    #     cap.release()
    #     print(f"    DEBUG: Objects detection complete. Total frames with objects: {len(objects_data)}")
    #     return objects_data
    
    # def detect_poses(self, video_path):
    #     """Process video at 1fps and return frame-by-frame multi-person pose data using YOLOv8-pose"""
    #     print(f"    DEBUG: Detecting poses in {video_path}")
    #     cap = cv2.VideoCapture(str(video_path))
        
    #     if not cap.isOpened():
    #         print(f"    DEBUG: Cannot open video for pose detection")
    #         return {}
            
    #     fps = cap.get(cv2.CAP_PROP_FPS)
    #     frame_interval = int(fps * object_pose_sampling_rate)
    #     print(f"    DEBUG: Poses - FPS: {fps}, Frame interval: {frame_interval}")
        
    #     poses_data = {}
    #     frame_count = 0
    #     processed_frame = 0
        
    #     while True:
    #         ret, frame = cap.read()
    #         if not ret:
    #             break
                
    #         if frame_count % frame_interval == 0:
    #             try:
    #                 results = self.yolo_pose(frame, verbose=False)
                    
    #                 frame_poses = []
    #                 for result in results:

    #                     if result.keypoints is not None and len(result.keypoints) > 0:

    #                         for person_idx in range(len(result.keypoints)):
 
    #                             keypoints_xy = result.keypoints.xy[person_idx] 
    #                             keypoints_conf = result.keypoints.conf[person_idx] 

    #                             keypoints_flat = []
    #                             for kp_idx in range(len(keypoints_xy)):
    #                                 x, y = keypoints_xy[kp_idx].tolist()
    #                                 conf = float(keypoints_conf[kp_idx])
    #                                 keypoints_flat.extend([x, y, conf])
                                
    #                             person_bbox = []
    #                             person_confidence = 0.0
    #                             if result.boxes is not None and person_idx < len(result.boxes):
    #                                 person_bbox = result.boxes.xyxy[person_idx].tolist()
    #                                 person_confidence = float(result.boxes.conf[person_idx])
                                
    #                             frame_poses.append({
    #                                 "person": person_idx + 1,
    #                                 "keypoints": keypoints_flat,
    #                                 "bbox": person_bbox, 
    #                                 "person_confidence": person_confidence
    #                             })
                    
    #                 if frame_poses:
    #                     poses_data[f"frame{processed_frame}"] = frame_poses
    #                     print(f"    DEBUG: Frame {processed_frame}: Found {len(frame_poses)} people with poses")
    #                     for i, pose in enumerate(frame_poses):
    #                         num_keypoints = len(pose['keypoints']) // 3
    #                         print(f"    DEBUG: Person {i+1}: {num_keypoints} keypoints, bbox confidence: {pose['person_confidence']:.3f}")
                    
    #                 processed_frame += 1
                    
    #             except Exception as e:
    #                 print(f"    YOLO-Pose error on frame: {e}")
    #                 continue
                    
    #         frame_count += 1
        
    #     cap.release()
    #     print(f"    DEBUG: Pose detection complete. Total frames with poses: {len(poses_data)}")
    #     return poses_data
    
    def detect_instruction(self, clip_embedding, video_id, start_time, end_time):
        """Find top similar instructions and log to screening.output"""
        
        results = self.collection_instruction.query(
            query_embeddings=[clip_embedding.tolist()],
            n_results=4
        )
        
        if results['ids'][0]:
            instruction_ids = results['ids'][0]
 
            screening_entry = {
                "video": video_id,
                "timerange": f"[{start_time}-{end_time}s]", 
                "instruction_ids": instruction_ids
            }
            
            with open("screening.output", "a") as f:
                f.write(json.dumps(screening_entry) + "\n")
            #print(f"  DEBUG: Logged screening for {video_id} [{start_time}-{end_time}s]: {instruction_ids}")

    def run(self):
        """Main indexing daemon"""
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv'}
        
        print("Video indexing service started")
        print(f"Monitoring: {self.video_dir}")
        
        while True:
            #print(f"DEBUG: Starting scan of {self.video_dir}")
            files = [f for f in Path(self.video_dir).rglob("*") if f.is_file()]
            if not files:
                print("No videos found in folder. Waiting for videos to be added...")
            else:
                video_count = 0
                for video_file in self.video_dir.rglob("*"):    
                    if video_file.is_file() and video_file.suffix.lower() in video_extensions:
                        video_count += 1
                        #print(f"DEBUG: Found video {video_count}: {video_file.name}")
                        self.index_video(video_file)
            
            #print(f"DEBUG: Scan found {video_count} videos")
            print("Scan complete. Waiting 60s...")
            time.sleep(60)

if __name__ == "__main__":
    indexer = VideoIndexer()
    indexer.load_instructions()
    indexer.run()