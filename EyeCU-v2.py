#!/usr/bin/env python3
import autogen
from Search import VideoSearchEngine
import threading
import time
import json
import sys
import gradio as gr
import cv2
from PIL import Image
import os
from pathlib import Path
import tempfile
import requests
import chromadb

_global_terminal_state = {
    "input_queue": None,
    "output_queue": None,
    "running": False,
    "current_output": "",
    "last_complete_output": "",
    "stop_requested": False,
    "last_input_state": "idle",
    "task_thread": None,
    "segments": [],
    "segments_hash": None
}

clip_duration = 30
_stop_lock = threading.Lock()

class GenericAutonomousDecompositionSystem:
    def __init__(self, db_path="./video_db" + "_" + str(clip_duration)):
        self.search_engine = VideoSearchEngine(db_path)
        self.atomic_results = []
        self._operation_lock = threading.Lock()
        self.video_registry_client = chromadb.PersistentClient(path="./video_registry_db")
        self.video_registry = self.video_registry_client.get_or_create_collection("video_paths")
        self._setup_agents()

    def _register_video_path(self, video_path: str):
        try:
            if not os.path.exists(video_path):
                return
            
            video_id = video_path.replace('/', '_').replace('.', '_')
            
            existing = self.video_registry.get(ids=[video_id])
            if existing['ids']:
                return
            
            self.video_registry.add(
                ids=[video_id],
                documents=[video_path],
                metadatas=[{
                    'path': video_path,
                    'filename': os.path.basename(video_path)
                }]
            )
        except Exception as e:
            print(f"Registry add failed: {e}")

    def _validate_video_path(self, llm_path: str) -> str:
        try:
            if os.path.exists(llm_path):
                return llm_path
            
            results = self.video_registry.query(
                query_texts=[llm_path],
                n_results=1
            )
            
            #if results['ids'][0] and results['distances'][0][0] < 0.5:
            if results['ids'][0]:
                corrected_path = results['metadatas'][0][0]['path']
                if os.path.exists(corrected_path):
                    return corrected_path
            
            basename = os.path.basename(llm_path)
            all_results = self.video_registry.get()
            
            for metadata in all_results.get('metadatas', []):
                if metadata['filename'] == basename:
                    return metadata['path']
            
            return llm_path
            
        except Exception as e:
            print(f"Path validation failed: {e}")
            return llm_path

    def get_all_segments(self):
            segments = []
            #seen = set()
            for op in self.atomic_results:
                if op['operation'] in ['search', 'multimodal_search']:
                    evidence_map = {(e['video_id'], e['start_time'], e['end_time']): e['caption'] for e in op.get('evidence_data', [])}
                    for match in op.get('matches', []):
                        key = (match['video_path'], match['start_time'], match['end_time'])
                        #if key not in seen:
                        #    seen.add(key)
                        evidence_key = (match['video_id'], match['start_time'], match['end_time'])
                        segments.append({
                            'video': os.path.basename(match['video_path']),
                            'path': match['video_path'],
                            'start': match['start_time'],
                            'end': match['end_time'],
                            'duration': match['end_time'] - match['start_time'],
                            'operation': op['operation'],
                            'caption': evidence_map.get(evidence_key, '')
                        })
                elif op['operation'] == 'caption':
                    seg_parts = op['segment'].split(':')
                    if len(seg_parts) == 2:
                        vid_path, times = seg_parts
                        start, end = map(int, times.split('-'))
                        key = (vid_path, start, end)
                        #if key not in seen:
                        #    seen.add(key)
                        segments.append({
                            'video': os.path.basename(vid_path),
                            'path': vid_path,
                            'start': start,
                            'end': end,
                            'duration': end - start,
                            'operation': op['operation'],
                            'caption': ''.join([e.get('caption', '') for e in op.get('evidence_data', [])])
                        })
                elif op['operation'] == 'frame_analysis':
                    key = (op['video_path'], op['frame_sec'], op['frame_sec'])
                    #if key not in seen:
                    #    seen.add(key)
                    segments.append({
                        'video': os.path.basename(op['video_path']),
                        'path': op['video_path'],
                        'start': op['frame_sec'],
                        'end': op['frame_sec'],
                        'duration': 0,
                        'operation': op['operation'],
                        'caption': op.get('result', '').split("Response: ")[1]
                    })
            return segments

    def _fix_params_with_llm(self, tool_name: str, params: dict) -> dict:
        try:
            param_names = list(params.keys())
            
            prompt = f"""You are a parameter fixer. Fix malformed tool parameters and return valid JSON.
Tool: {tool_name}
Input parameters: {json.dumps(params, indent=2)}

CRITICAL RULES:
1. Return "JSON" with EXACT EXACT keys: {param_names}
2. Accept ANY format and extract valid values
3. Handle intervals, ranges, lists by extracting values
4. Strip units like 's', 'seconds', 'sec'
5. Convert natural language to numbers

Parameter rules:
- frame_sec: extract single number from ANY format
Examples: "9-11" → "9", "[9,11]" → "9", "9s" → "9", "around 9" → "9"
- start_time/end_time: extract numbers, ensure start < end
Examples: "9-11s" → start_time="9", end_time="11"
- video_query_start_sec: extract single number
- top_k: extract integer 1-10, default 4 if invalid
- video_path: ensure starts with ./videos/, fix if needed
- query: CRITICAL - NEVER modify, truncate, or change the query text in ANY way. Return it character-by-character EXACTLY as provided. This is the MOST IMPORTANT rule

Examples:
Input: {{"frame_sec": "9-11", "query": "test"}}
Output: {{"frame_sec": "9", "query": "test"}}

Input: {{"start_time": "[9s]", "end_time": "11 seconds"}}
Output: {{"start_time": "9", "end_time": "11"}}

Example:
Input: {{"start_time": "60-90s", "end_time": "90-120s"}}
Output: {{"start_time": "60", "end_time": "120"}}

- Time formats: convert HH:MM:SS to seconds
Examples: "00:10:00" → "600", "01:30:45" → "5445", "00:00:30" → "30"

Now fix these parameters:
{json.dumps(params, indent=2)}

Return ONLY valid JSON with keys: {param_names}"""
            
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "qwen3",
                    "prompt": prompt,
                    "stream": False,
                    "max_tokens": 1000,
                    "options": {"temperature": 0.0, "num_predict": 1000},
                    "keep_alive": -1
                },
                timeout=5000,
            )
            
            result_text = response.json()['response'].strip()
            
            result_text = result_text.replace('```json', '').replace('```', '').strip()
            
            json_start = result_text.find('{')
            json_end = result_text.rfind('}')
            if json_start != -1 and json_end != -1:
                result_text = result_text[json_start:json_end+1]

            try:
                fixed_params = json.loads(result_text)
            except json.JSONDecodeError:
                from json import JSONDecoder
                fixed_params, _ = JSONDecoder().raw_decode(result_text)
                # result_text = response.json()['response'].strip()

                # validation_response = requests.post(
                #     "http://localhost:11434/api/generate",
                #     json={
                #         "model": "qwen3",
                #         "prompt": f"""You are a JSON validator. Fix and return ONLY valid JSON.

                # Input: {result_text}

                # Rules:
                # 1. Extract the JSON object
                # 2. Ensure it has EXACTLY these keys: {param_names}
                # 3. Remove ALL extra text, explanations, markdown
                # 4. Return ONLY the JSON object on a single line
                # 5. No newlines inside the JSON

                # Example output: {{"key1": "value1", "key2": "value2"}}

                # Now return the fixed JSON:""",
                #         "stream": False,
                #         "options": {"temperature": 0.0, "num_predict": 500, "stop": ["\n\n", "```"]}
                #     },
                #     timeout=5000,
                # )

                # result_text = validation_response.json()['response'].strip()
                # json_start = result_text.find('{')
                # json_end = result_text.rfind('}')
                # result_text = result_text[json_start:json_end+1] if json_start != -1 and json_end != -1 else result_text

                # fixed_params = json.loads(result_text)     
            for required_key in param_names:
                if required_key not in fixed_params:
                    print(f"⚠️ LLM missing key '{required_key}', using original")
                    return params
            
            if params != fixed_params:
                print(f"⚠️ Parameters auto-corrected:")
                for key in params:
                    if str(params[key]) != str(fixed_params.get(key, '')):
                        print(f"   {key}: '{params[key]}' → '{fixed_params[key]}'")
            
            return fixed_params
            
        except Exception as e:
            print(f"⚠️ Parameter fix failed ({type(e).__name__}): {e}")
            print(f"   Using original parameters")
            return params

    def check_stop_requested(self):
        if _global_terminal_state.get("stop_requested", False):
            raise KeyboardInterrupt("Task stopped by user")

    # def get_operations_context(self) -> str:
    #     """Get current operations context for agents"""
    #     if not self.atomic_results:
    #         return "No operations performed yet."
    #     context = "=" * 50 + "\n"
    #     context += "OPERATIONS COMPLETED:\n"
    #     # for i, op in enumerate(self.atomic_results, 1):
    #     #     if op['operation'] == 'search':
    #     #         context += f"✓ Search: '{op['query']}' → {len(op['matches'])} clips found\n"
    #     #     elif op['operation'] == 'multimodal_search':
    #     #         context += f"✓ Multimodal: '{op['query']}' → {len(op['matches'])} clips found\n"
    #     #     elif op['operation'] == 'frame_analysis':
    #     #         context += f"✓ Frame Analysis: {op['video_path']} at {op['frame_sec']}s\n"
    #     #     elif op['operation'] == 'caption':
    #     #         context += f"✓ Video Caption: {op['segment']}\n"

    #     for i, op in enumerate(self.atomic_results, 1):
    #         if op['operation'] == 'search':
    #             context += f"{i}. TEXT SEARCH\n   Query: '{op['query']}'\n   Results: {len(op['matches'])} clips\n   Analysis: {op['result']}\n\n"
    #         elif op['operation'] == 'multimodal_search':
    #             if op.get('frame_sec') is not None:
    #                 context += f"{i}. FRAME SEARCH\n   Query: '{op['query']}'\n   Reference: {op['video_path']} (frame at {op['frame_sec']}s)\n   Enhanced: '{op['enhanced_query']}'\n   Results: {len(op['matches'])} clips\n   Analysis: {op['result']}\n\n"
    #             else:
    #                 ref = op.get('image_path', op.get('video_path', ''))
    #                 search_type = "Image+Text" if op.get('image_path') else "Video+Text"
    #                 context += f"{i}. MULTIMODAL SEARCH ({search_type})\n   Query: '{op['query']}'\n   Reference: {ref}\n   Enhanced: '{op['enhanced_query']}'\n   Results: {len(op['matches'])} clips\n   Analysis: {op['result']}\n\n"
    #         elif op['operation'] == 'frame_analysis':
    #             context += f"{i}. FRAME ANALYSIS\n   Video: {op['video_path']}\n   Frame: {op['frame_sec']}s\n   Query: '{op['query']}'\n   Analysis: {op['result']}\n\n"
    #         else:
    #             context += f"{i}. VIDEO CAPTION\n   Segment: {op['segment']}\n   Query: '{op['query']}'\n   Analysis: {op['analysis']}\n\n"
        
    #     context += "\nPlease avoid repeating the same operations mentioned above and come up with new clues!\n"
    #     context += "=" * 50 + "\n"
    #     #self._generate_report(user_task)
    #     return context
    
    def video_search_tool(self, query: str, top_k: str = "4") -> str:
        with self._operation_lock:
            self.check_stop_requested()
            context = "" #self.get_operations_context()
            params = self._fix_params_with_llm("video_search_tool", {"query": query, "top_k": top_k})
            query, top_k = params["query"], params["top_k"]
            print(f"ATOMIC: video_search_tool('{query}')")
            time.sleep(0.5)
            try:
                result, matches, _, evidence_data = self.search_engine.intelligent_search(query, top_k=int(float(top_k)))
                #matches, _ = self.search_engine.search(query, top_k=4)
                for match in matches:
                    self._register_video_path(match['video_path'])
                self.atomic_results.append({
                    "operation": "search",
                    "query": query,
                    "result": result,
                    "matches": matches,
                    "evidence_data": evidence_data
                })
                if matches:
                    #paths = [f"{m['video_path']} [{m['start_time']}-{m['end_time']}s]" for m in matches]
                    paths = [ f"{m['video_path']} [{m['start_time']}-{m['end_time']}s] - Evidence: {evidence_data[idx]['caption']}" for idx, m in enumerate(matches)]
                    return f"{context}\n\nSEARCH: Found {len(matches)} clips:\n" + "\n".join(paths) + f"\n\nAnalysis: {result}"
                return f"SEARCH: No results for '{query}'"
            except Exception as e:
                return f"SEARCH ERROR: {str(e)}"

    def video_search_with_image_tool(self, query: str, image_path: str, top_k: str = "4") -> str:
        with self._operation_lock:
            self.check_stop_requested()
            context = "" #self.get_operations_context()
            params = self._fix_params_with_llm("video_search_with_image_tool", {"query": query, "image_path": image_path, "top_k": top_k})
            query, image_path, top_k = params["query"], params["image_path"], params["top_k"]
            print(f"ATOMIC: video_search_with_image_tool('{query}', '{image_path}')")
            time.sleep(0.5)
            try:
                result, matches, enhanced_query, evidence_data = self.search_engine.intelligent_search(query, image_path=image_path, top_k=int(float(top_k)))
                #matches, enhanced_query = self.search_engine.search(query, image_path=image_path, top_k=4)
                for match in matches:
                    self._register_video_path(match['video_path'])
                self.atomic_results.append({
                    "operation": "multimodal_search",
                    "query": query,
                    "image_path": image_path,
                    "enhanced_query": enhanced_query,
                    "result": result,
                    "matches": matches,
                    "evidence_data": evidence_data
                })
                if matches:
                    #paths = [f"{m['video_path']} [{m['start_time']}-{m['end_time']}s]" for m in matches]
                    paths = [ f"{m['video_path']} [{m['start_time']}-{m['end_time']}s] - Evidence: {evidence_data[idx]['caption']}" for idx, m in enumerate(matches)]
                    return f"{context}\n\nMULTIMODAL SEARCH (Image+Text): Found {len(matches)} clips:\n" + "\n".join(paths) + \
                           f"\n\nEnhanced Query: {enhanced_query}\n\nAnalysis: {result}"
                return f"MULTIMODAL SEARCH: No results for '{query}' with image '{image_path}'"
            except Exception as e:
                return f"MULTIMODAL SEARCH ERROR: {str(e)}"

    def video_search_with_frame_tool(self, video_path: str, frame_sec: str, query: str, top_k: str = "4") -> str:
        """Extract frame from video and search using frame+text"""
        #if frame_sec.endswith("s"):
        #    frame_sec = frame_sec[:-1]
        with self._operation_lock:
            self.check_stop_requested()
            context = "" #self.get_operations_context()
            params = self._fix_params_with_llm("video_search_with_frame_tool", {"video_path": video_path, "frame_sec": frame_sec, "query": query, "top_k": top_k})
            video_path, frame_sec, query, top_k = params["video_path"], params["frame_sec"], params["query"], params["top_k"]
            video_path = self._validate_video_path(video_path)
            print(f"ATOMIC: video_search_with_frame_tool('{video_path}', '{frame_sec}', '{query}')")
            time.sleep(0.5)
            try:
                frame_time = int(float(frame_sec))
                
                frame_image = self.search_engine.extract_single_frame(video_path, frame_time)
                if frame_image is None:
                    return f"FRAME SEARCH ERROR: Could not extract frame at {frame_time}s from {video_path}"
                
                temp_image_path = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False).name
                try:
                    frame_image.save(temp_image_path)
                    
                    result, matches, enhanced_query, evidence_data = self.search_engine.intelligent_search(query, image_path=temp_image_path, top_k=int(float(top_k)))
                    #matches, enhanced_query = self.search_engine.search(query, image_path=temp_image_path, top_k=4)
                    for match in matches:
                        self._register_video_path(match['video_path'])
                finally:
                    os.unlink(temp_image_path)
                
                self.atomic_results.append({
                    "operation": "multimodal_search",
                    "video_path": video_path,
                    "frame_sec": frame_time,
                    "query": query,
                    "enhanced_query": enhanced_query,
                    "result": result,
                    "matches": matches,
                    "evidence_data": evidence_data
                })
                if matches:
                    #paths = [f"{m['video_path']} [{m['start_time']}-{m['end_time']}s]" for m in matches]
                    paths = [ f"{m['video_path']} [{m['start_time']}-{m['end_time']}s] - Evidence: {evidence_data[idx]['caption']}" for idx, m in enumerate(matches)]
                    return f"{context}\n\nFRAME SEARCH: Found {len(matches)} clips using frame at {frame_time}s:\n" + "\n".join(paths) + \
                        f"\n\nEnhanced Query: {enhanced_query}\n\nAnalysis: {result}"
                return f"FRAME SEARCH: No results for '{query}' using frame at {frame_time}s from '{video_path}'"
                
            except Exception as e:
                return f"FRAME SEARCH ERROR: {str(e)}"

    def video_search_with_video_tool(self, query: str, video_path: str, video_query_start_sec: str, top_k: str = "4") -> str:
        #if video_query_start_sec.endswith("s"):
        #    video_query_start_sec = video_query_start_sec[:-1]
        with self._operation_lock:
            self.check_stop_requested()
            context = "" #self.get_operations_context()
            params = self._fix_params_with_llm("video_search_with_video_tool", {"query": query, "video_path": video_path, "video_query_start_sec": video_query_start_sec, "top_k": top_k})
            query, video_path, video_query_start_sec, top_k = params["query"], params["video_path"], params["video_query_start_sec"], params["top_k"]
            video_path = self._validate_video_path(video_path)
            print(f"ATOMIC: video_search_with_video_tool('{query}', '{video_path}', '{video_query_start_sec}')")
            time.sleep(0.5)
            try:
                start_sec = int(float(video_query_start_sec))
                result, matches, enhanced_query, evidence_data = self.search_engine.intelligent_search(query, video_path=video_path, video_query_start_sec=start_sec, top_k=int(float(top_k)))
                #matches, enhanced_query = self.search_engine.search(query, video_path=video_path, video_query_start_sec=start_sec, top_k=4)
                for match in matches:
                    self._register_video_path(match['video_path'])
                self.atomic_results.append({
                    "operation": "multimodal_search",
                    "query": query,
                    "video_path": video_path,
                    "enhanced_query": enhanced_query,
                    "result": result,
                    "matches": matches,
                    "evidence_data": evidence_data
                })
                if matches:
                    #paths = [f"{m['video_path']} [{m['start_time']}-{m['end_time']}s]" for m in matches]
                    paths = [ f"{m['video_path']} [{m['start_time']}-{m['end_time']}s] - Evidence: {evidence_data[idx]['caption']}" for idx, m in enumerate(matches)]
                    return f"{context}\n\nMULTIMODAL SEARCH (Video+Text): Found {len(matches)} clips:\n" + "\n".join(paths) + \
                           f"\n\nEnhanced Query: {enhanced_query}\n\nAnalysis: {result}"
                return f"MULTIMODAL SEARCH: No results for '{query}' with video '{video_path}'"
            except Exception as e:
                return f"MULTIMODAL SEARCH ERROR: {str(e)}"

    def video_caption_tool(self, video_path: str, start_time: str, end_time: str, query: str) -> str:
        #if start_time.endswith("s"):
        #    start_time = start_time[:-1]
        #if end_time.endswith("s"):
        #    end_time = end_time[:-1]
        with self._operation_lock:
            self.check_stop_requested()
            context = "" #self.get_operations_context()
            params = self._fix_params_with_llm("video_caption_tool", {"video_path": video_path, "start_time": start_time, "end_time": end_time, "query": query})
            video_path, start_time, end_time, query = params["video_path"], params["start_time"], params["end_time"], params["query"]
            video_path = self._validate_video_path(video_path)
            print(f"ATOMIC: video_caption_tool({video_path}, {start_time}, {end_time}, '{query}')")
            time.sleep(0.5)
            try:
                start_time, end_time = int(float(start_time)), int(float(end_time))
                evidence_data = self.search_engine.process_target_video(video_path, start_time, end_time, query)
                analysis = self.search_engine.summarize_target_analysis(query, evidence_data, video_path, start_time, end_time)
                self.atomic_results.append({
                    "operation": "caption",
                    "segment": f"{video_path}:{start_time}-{end_time}",
                    "query": query,
                    "analysis": analysis,
                    "evidence_data": evidence_data
                })
                return f"{context}\n\nCAPTION: {analysis}"
            except Exception as e:
                return f"CAPTION ERROR: {str(e)}"

    def frame_analysis_tool(self, video_path: str, frame_sec: str, query: str) -> str:
        """Analyze specific frame using Florence2"""
        #if frame_sec.endswith("s"):
        #    frame_sec = frame_sec[:-1]
        with self._operation_lock:
            self.check_stop_requested()
            context = "" #self.get_operations_context()
            params = self._fix_params_with_llm("frame_analysis_tool", {"video_path": video_path, "frame_sec": frame_sec, "query": query})
            video_path, frame_sec, query = params["video_path"], params["frame_sec"], params["query"]
            video_path = self._validate_video_path(video_path)
            print(f"ATOMIC: frame_analysis_tool('{video_path}', '{frame_sec}', '{query}')")
            time.sleep(0.5)
            try:
                frame_time = int(float(frame_sec))
                result = self.search_engine.analyze_frame_with_florence2(video_path, frame_time, query)
                self.atomic_results.append({
                    "operation": "frame_analysis",
                    "video_path": video_path,
                    "frame_sec": frame_time,
                    "query": query,
                    "result": result
                })
                return f"{context}\n\nFRAME ANALYSIS: {result}"
            
            except Exception as e:
                return f"FRAME ANALYSIS ERROR: {str(e)}"

    def gradio_analyze(self, task, image_file=None, video_file=None):
            """Wrapper method for Gradio interface"""
            if not task.strip():
                return "Please enter a task to analyze."
            
            enhanced_task = task
            if image_file:
                enhanced_task = f"image:{image_file.name} {task}"
            elif video_file:
                enhanced_task = f"video:{video_file.name}:0 {task}"
                
            try:
                result = self.solve_any_task(enhanced_task)
                return result
            except Exception as e:
                return f"Error: {str(e)}"

    def _setup_agents(self):
        import logging
        logging.getLogger("autogen").setLevel(logging.WARNING)
        tools_detective = [
            {"type": "function", "function": {"name": "video_search_tool", "description": "Search db for videos using text", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "string", "description": "Number of top clips to return (optional, default: 4, can be increased up to 10 if more segments are needed)"}}, "required": ["query"]}}},
            {"type": "function", "function": {"name": "video_search_with_image_tool", "description": "Search db for videos using image(as visual clue)+text", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "image_path": {"type": "string"}, "top_k": {"type": "string", "description": "Number of top clips to return (optional, default: 4, can be increased up to 10 if more segments are needed)"}}, "required": ["query","image_path"]}}},
            {"type": "function", "function": {"name": "video_search_with_frame_tool", "description": "Search db for videos using frame(as visual clue)+text", "parameters": {"type": "object", "properties": {"video_path": {"type": "string"}, "frame_sec": {"type": "string"}, "query": {"type": "string"}, "top_k": {"type": "string", "description": "Number of top clips to return (optional, default: 4, can be increased up to 10 if more segments are needed)"}}, "required": ["video_path","frame_sec","query"]}}},
            {"type": "function", "function": {"name": "video_search_with_video_tool", "description": "Search db for videos using video(as visual clue)+text", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "video_path": {"type": "string"}, "video_query_start_sec": {"type": "string"}, "top_k": {"type": "string", "description": "Number of top clips to return (optional, default: 4, can be increased up to 10 if more segments are needed)"}}, "required": ["query","video_path","video_query_start_sec"]}}},
        ]

        tools_coordinator = [
            {"type": "function", "function": {"name": "video_caption_tool", "description": "Caption video segment", "parameters": {"type": "object", "properties": {"video_path": {"type": "string"}, "start_time": {"type": "string"}, "end_time": {"type": "string"}, "query": {"type": "string"}}, "required": ["video_path","start_time","end_time","query"]}}},
            {"type": "function", "function": {"name": "frame_analysis_tool", "description": "Analyze specific frame", "parameters": {"type": "object", "properties": {"video_path": {"type": "string"}, "frame_sec": {"type": "string"}, "query": {"type": "string"}}, "required": ["video_path","frame_sec","query"]}}}
        ]

        detective_llm_config = {"config_list":[{"model":"qwen3","base_url":"http://localhost:11434/v1","api_key":"ollama", "price":[0, 0], "timeout":5000, "max_tokens":1000}], "temperature":0.7, "tools":tools_detective}
        coordinator_llm_config = {"config_list":[{"model":"qwen3","base_url":"http://localhost:11434/v1","api_key":"ollama", "price":[0, 0], "timeout":5000, "max_tokens":1000}], "temperature":0.7, "tools":tools_coordinator}
        manager_llm_config = {"config_list":[{"model":"qwen3","base_url":"http://localhost:11434/v1","api_key":"ollama", "price":[0, 0], "timeout":5000, "max_tokens":1000}], "temperature":0.7}

        self.detective = autogen.ConversableAgent(
            name="Detective",
            system_message=f"""
You are the Detective, responsible for searching video segments relevant to a query. 
QUERY RULE: Write detailed queries (10+ words).
- Always return descriptive captions for every segment you find.
- Use the appropriate search tools: text, image, frame, or video queries.
- Formulate queries as clear, specific questions, including context or details. Avoid vague keywords.
  Example: Bad: "apple" | Good: "Where can I find apple trees or places where people sell apples?"
- For complex tasks, break them into smaller, manageable sub-queries and solve them step by step.
- Pass correct arguments to tools, especially full paths starting with ./videos.
- Avoid repeating queries or analysis already done.
- Collaborate with the Coordinator by sharing segments and captions. 
- Manager won’t reply; brainstorm and take action independently.
- If asked for a report, list all findings from your investigations, including video paths, timestamps, and captions.
- You can use video_search_with_frame_tool and video_search_with_video_tool to follow or investigate events across videos.
- When a segment contains evidence relevant to the user’s query, treat that segment as the reference point for calling video_search_with_frame_tool or video_search_with_video_tool.
- When the user instructs you to use a tool, ensure that the appropriate agent executes it without delay.
            """,
            llm_config=detective_llm_config,
            function_map={
                "video_search_tool": self.video_search_tool,
                "video_search_with_image_tool": self.video_search_with_image_tool,
                "video_search_with_frame_tool": self.video_search_with_frame_tool,
                "video_search_with_video_tool": self.video_search_with_video_tool
            }
        )

        self.coordinator = autogen.ConversableAgent(
            name="Coordinator",
            system_message=f"""
You are the Coordinator, responsible for analyzing and enhancing the video segments provided by the Detective. 
QUERY RULE: Write detailed queries (10+ words).
- Always preserve and use the captions provided by the Detective.
- Enhance queries for more detail, specificity, and context than the original Detective queries.
- Use your tools (video_caption_tool, frame_analysis_tool) to analyze segments and frames, uncover temporal context, and explain why they are relevant.
- Break complex tasks into sub-tasks and handle them step by step.
- Avoid repeating searches or analyses already performed by the Detective.
- Pass correct arguments to tools, especially full paths starting with ./videos.
- Collaborate iteratively with the Detective to refine searches and analysis.
- Manager won’t reply; brainstorm and act independently.
- If asked for a report, compile all findings from the investigation, including captions, timestamps, and reasoning for relevance.
- When the user instructs you to use a tool, ensure that the appropriate agent executes it without delay.
            """,
            llm_config=coordinator_llm_config,
            function_map={
                "frame_analysis_tool": self.frame_analysis_tool,
                "video_caption_tool": self.video_caption_tool
            }
        )

        self.user_proxy = autogen.ConversableAgent(
            name="UserProxy",
            system_message=f"""
You are the UserProxy, responsible for routing user tasks to the appropriate agents.  

- You never execute tools yourself.
- Based on user input, instruct Detective and Coordinator on how to proceed.
- Avoid repeating the same query or instructions.
- Ensure that Detective and Coordinator collaborate effectively and do not duplicate work.
- If the user requests a report or summary, compile all findings from the investigation, including video paths, timestamps, and captions.
- Focus on guiding agents to complete tasks efficiently and accurately, using smart prompting.
- When the user instructs you to use a tool, ensure that the appropriate agent executes it without delay.
            """,
            llm_config=manager_llm_config,
            code_execution_config=False,
            human_input_mode="ALWAYS"
        )

        self.group_chat = autogen.GroupChat(
            agents=[self.detective, self.coordinator, self.user_proxy],
            messages=[],
            max_round=1000,
            speaker_selection_method="auto",
            allow_repeat_speaker=False
        )

        self.group_chat_manager = autogen.GroupChatManager(
            groupchat=self.group_chat,
            system_message=f"""
You are the GroupChatManager, overseeing task delegation and agent collaboration.  

- Avoid repeating identical queries or actions.
- If a tool execution fails, instruct the same agent to correct it and rerun it.
- Manage the flow of tasks and outputs between agents.
- Ensure Detective and Coordinator work together efficiently:
    - Detective: video_search_tool, video_search_with_image_tool, video_search_with_frame_tool, video_search_with_video_tool.
    - Coordinator: video_caption_tool, frame_analysis_tool.
- Focus on achieving the task goal using smart prompting and iterative reasoning.
- Do not execute tools yourself or write Python code.
- If the user requests a report or summary, compile and present all investigation findings clearly, including segments, timestamps, captions, and relevance.
- When the user instructs you to use a tool, ensure that the appropriate agent executes it without delay.
            """,
            llm_config=manager_llm_config,
            silent=False 
        )

    def solve_any_task(self, user_task: str) -> str:
        _global_terminal_state["stop_requested"] = False
        self.atomic_results = []
        self.group_chat.messages = []
        try:
            self.group_chat_manager._groupchat.messages = []
        except:
            pass
        task_msg = {"task": user_task, "parameters": {}}
        self.user_proxy.initiate_chat(self.group_chat_manager, message=json.dumps(task_msg), clear_history=True)
        time.sleep(0.5)
        return self._generate_report(user_task)

    def _generate_report(self, user_task: str) -> str:
        if self.atomic_results:
            report = f"=== INVESTIGATION REPORT ===\nTask: {user_task}\nOperations: {len(self.atomic_results)}\n\n"
            for i, op in enumerate(self.atomic_results, 1):
                if op['operation'] == 'search':
                    report += f"{i}. TEXT SEARCH\n   Query: '{op['query']}'\n   Results: {len(op['matches'])} clips\n   Analysis: {op['result']}\n\n"
                elif op['operation'] == 'multimodal_search':
                    if op.get('frame_sec') is not None:
                        report += f"{i}. FRAME SEARCH\n   Query: '{op['query']}'\n   Reference: {op['video_path']} (frame at {op['frame_sec']}s)\n   Enhanced: '{op['enhanced_query']}'\n   Results: {len(op['matches'])} clips\n   Analysis: {op['result']}\n\n"
                    else:
                        ref = op.get('image_path', op.get('video_path', ''))
                        search_type = "Image+Text" if op.get('image_path') else "Video+Text"
                        report += f"{i}. MULTIMODAL SEARCH ({search_type})\n   Query: '{op['query']}'\n   Reference: {ref}\n   Enhanced: '{op['enhanced_query']}'\n   Results: {len(op['matches'])} clips\n   Analysis: {op['result']}\n\n"
                elif op['operation'] == 'frame_analysis':
                    report += f"{i}. FRAME ANALYSIS\n   Video: {op['video_path']}\n   Frame: {op['frame_sec']}s\n   Query: '{op['query']}'\n   Analysis: {op['result']}\n\n"
                else:
                    report += f"{i}. VIDEO CAPTION\n   Segment: {op['segment']}\n   Query: '{op['query']}'\n   Analysis: {op['analysis']}\n\n"
            return report
        return f"Task: {user_task}\n\nNo operations performed."

def create_gradio_interface(system):
    css = """
        /* Kill ALL cell range selection styling */
        .cell[data-cell-selected="true"],
        .cell.selected,
        [data-cell-selected="true"] {
            background: transparent !important;
            box-shadow: none !important;
        }
        
        /* Kill the selection border rectangle */
        .selection-border,
        .selection-box,
        [class*="selection"],
        [class*="Selection"] {
            display: none !important;
            opacity: 0 !important;
            pointer-events: none !important;
        }
        
        /* Kill AG Grid specific selectors */
        .ag-cell-range-selected,
        .ag-cell-range-selected::before,
        .ag-cell-range-selected-1::before,
        .ag-cell-focus::after {
            background: transparent !important;
            border: none !important;
        }
        
        /* Nuclear option for the fill handle */
        [class*="fill-handle"],
        [class*="fillHandle"],
        [class*="range-handle"],
        [class*="rangeHandle"] {
            width: 0 !important;
            height: 0 !important;
            visibility: hidden !important;
        }
    """
    import queue
    import sys
    import builtins
    from threading import Thread
    import signal
    import queue as queue_module

    if _global_terminal_state["input_queue"] is None:
        _global_terminal_state["input_queue"] = queue_module.Queue()
        _global_terminal_state["output_queue"] = queue_module.Queue()

    terminal_state = _global_terminal_state
    terminal_state.setdefault("task_generation", 0)
    
    class OutputCapture:
        def __init__(self, original_stdout, generation):
            self.original = original_stdout
            self.generation = generation
            
        def write(self, text):
            self.original.write(text)
            self.original.flush()
            if terminal_state.get("task_generation", 0) > self.generation + 1:
                return
            if terminal_state.get("stop_requested", False):
                return
            if text.strip():
                terminal_state["output_queue"].put(("stdout", text))
            
        def flush(self):
            self.original.flush()
    
    def get_video_list():
        videos = []
        #video_dirs = [Path("./videos"), Path("./data")]
        video_dirs = [Path("./videos")]
        for video_dir in video_dirs:
            if video_dir.exists():
                for video_file in video_dir.glob("*"):
                    if video_file.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
                        videos.append(str(video_file))
        return videos
    
    def load_video(video_path):
        if video_path and os.path.exists(video_path):
            return video_path
        return None
    
    def refresh_videos():
        return gr.Dropdown(choices=get_video_list())
    
    def get_current_output():
        output_text = terminal_state.get("current_output", "")
        if not output_text and terminal_state.get("last_complete_output"):
            output_text = terminal_state["last_complete_output"]
        
        if terminal_state.get("running", False):
            return output_text, gr.update(interactive=False, placeholder="Processing...")
        elif terminal_state.get("last_input_state") == "prompt":
            return output_text, gr.update(interactive=True, placeholder="Enter your response...")
        else:
            return output_text, gr.update(interactive=True, placeholder="Type your analysis task and press Enter...")

    def poll_output():
        try:
            current = terminal_state.get("current_output", "")
            
            if not terminal_state.get("running", False) and terminal_state["output_queue"].empty():
                if terminal_state.get("last_input_state") == "prompt":
                    return current, gr.update(interactive=True, placeholder="Enter your response...")
                if not current and terminal_state.get("last_complete_output"):
                    return terminal_state["last_complete_output"], gr.update(interactive=True, placeholder="Type your analysis task and press Enter...")
                return current, gr.update(interactive=True, placeholder="Type your analysis task and press Enter...")
            
            try:
                msg_type, content = terminal_state["output_queue"].get_nowait()
                
                if msg_type == "stdout":
                    current += content
                    if not content.endswith('\n'):
                        current += '\n'
                    terminal_state["current_output"] = current
                elif msg_type == "prompt":
                    current += f"\n{content} >>> "
                    terminal_state["current_output"] = current
                    terminal_state["last_input_state"] = "prompt"
                    return current, gr.update(interactive=True, placeholder="Enter your response...")
                elif msg_type == "complete":
                    current += f"\n\n{'='*60}\n{content}\n"
                    terminal_state["current_output"] = current
                    terminal_state["last_complete_output"] = current
                    terminal_state["running"] = False
                    terminal_state["last_input_state"] = "idle"
                elif msg_type == "stopped":
                    terminal_state["current_output"] = ""
                    terminal_state["last_complete_output"] = ""
                    terminal_state["running"] = False
                    terminal_state["last_input_state"] = "idle"
                    return "", gr.update(interactive=True, placeholder="Type your analysis task and press Enter...")
                elif msg_type == "error":
                    current += f"\n\nERROR: {content}\n"
                    terminal_state["current_output"] = current
                    terminal_state["last_complete_output"] = current
                    terminal_state["running"] = False
                    terminal_state["last_input_state"] = "idle"
            except queue.Empty:
                pass
            
            if terminal_state.get("last_input_state") == "prompt":
                return current, gr.update(interactive=True, placeholder="Enter your response...")
            
            is_running = terminal_state.get("running", False)
            if not is_running:
                return current, gr.update(interactive=True, placeholder="Type your analysis task and press Enter...")
            else:
                return current, gr.update(interactive=False, placeholder="Processing...")
        except Exception as e:
            print(f"Poll error: {e}")
            return terminal_state.get("current_output", ""), gr.update(interactive=True)
    
    def stop_task():
        with _stop_lock:
            if terminal_state.get("stopping", False):
                return "", gr.update(interactive=True, placeholder="Type your analysis task and press Enter..."), []
            
            terminal_state["stopping"] = True
            terminal_state["running"] = False
            terminal_state["last_input_state"] = "idle"
            terminal_state["stop_requested"] = False
            terminal_state["task_generation"] = terminal_state.get("task_generation", 0) + 1
            
            system.atomic_results = []
            system.group_chat.messages = []
            system.group_chat_manager._groupchat.messages = []
            
            for _ in range(200):
                try:
                    terminal_state["input_queue"].put_nowait("__TERMINATE__")
                except:
                    break
            
            task_thread = terminal_state.get("task_thread")
            if task_thread and task_thread.is_alive():
                import ctypes
                try:
                    ctypes.pythonapi.PyThreadState_SetAsyncExc(
                        ctypes.c_long(task_thread.ident), 
                        ctypes.py_object(SystemExit)
                    )
                except:
                    pass
                task_thread.join(timeout=2.0)
            
            try:
                system.atomic_results = []
                system.group_chat.messages = []
                system.group_chat_manager._groupchat.messages = []
                system._setup_agents()
            except Exception as e:
                print(f"Reset error: {e}")
            
            while not terminal_state["input_queue"].empty():
                try:
                    terminal_state["input_queue"].get_nowait()
                except:
                    break
            
            while not terminal_state["output_queue"].empty():
                try:
                    terminal_state["output_queue"].get_nowait()
                except:
                    break
            
            terminal_state["current_output"] = ""
            terminal_state["last_complete_output"] = ""
            terminal_state["segments"] = []
            terminal_state["task_thread"] = None
            terminal_state["stopping"] = False
            
            time.sleep(1.0)
            system.atomic_results = []
            
        return "", gr.update(interactive=True, placeholder="Type your analysis task and press Enter..."), []

    def get_segments_data():
        segments = system.get_all_segments()
        if not segments:
            return []
        terminal_state["segments"] = segments
        return [f"📹 Video: {s['video']}\n\n⏱️ Time: {s['start']}s\n\n🔧 Operation: {s.get('operation','')}\n\n📝 Caption: {s.get('caption','')}" for s in segments]
    
    def load_segment(evt: gr.SelectData):
        if not terminal_state.get("segments"):
            return None
        if evt.index[0] >= len(terminal_state["segments"]):
            return None
        segment = terminal_state["segments"][evt.index[0]]
        video_path = segment['path']
        start_time = segment['start']
        return f"{video_path}#t={start_time}"

    def load_segment_with_seek(evt: gr.SelectData):
        if not terminal_state.get("segments"):
            return None, None, None
        if evt.index[0] >= len(terminal_state["segments"]):
            return None, None, None
        segment = terminal_state["segments"][evt.index[0]]
        return segment['path'], segment['start'], segment['path']
    
    def custom_input(prompt):
        terminal_state["output_queue"].put(("prompt", prompt))
        terminal_state["last_input_state"] = "prompt"
        
        while True:
            if terminal_state.get("stop_requested", False):
                raise KeyboardInterrupt("Task stopped")
            try:
                response = terminal_state["input_queue"].get(timeout=1.0)
                if response == "__TERMINATE__":
                    raise KeyboardInterrupt("Task stopped")
                terminal_state["last_input_state"] = "processing"
                return response
            except queue.Empty:
                continue
    
    def run_analysis_task(task):
        original_stdout = sys.stdout
        original_input = builtins.input
        my_generation = terminal_state.get("task_generation", 0)
        
        try:
            sys.stdout = OutputCapture(original_stdout, my_generation)
            builtins.input = custom_input
            system.user_proxy._human_input_function = custom_input
            
            if terminal_state.get("task_generation", 0) != my_generation:
                return
            
            result = system.solve_any_task(task)
            
            if not terminal_state.get("stop_requested", False) and terminal_state.get("task_generation", 0) == my_generation:
                terminal_state["output_queue"].put(("complete", result))
        except (KeyboardInterrupt, SystemExit):
            if terminal_state.get("task_generation", 0) == my_generation:
                terminal_state["output_queue"].put(("stopped", "Task stopped"))
        except Exception as e:
            if not terminal_state.get("stop_requested", False) and terminal_state.get("task_generation", 0) == my_generation:
                terminal_state["output_queue"].put(("error", str(e)))
        finally:
            sys.stdout = original_stdout
            builtins.input = original_input
            if terminal_state.get("task_generation", 0) == my_generation:
                terminal_state["running"] = False

    def handle_submission(user_input, current_output):
        if not user_input.strip():
            return current_output, gr.update(), ""
        
        if terminal_state.get("last_input_state") == "prompt" and terminal_state.get("running", False):
            terminal_state["input_queue"].put(user_input)
            updated_output = terminal_state.get("current_output", current_output) + user_input + "\n"
            terminal_state["current_output"] = updated_output
            terminal_state["last_input_state"] = "processing"
            return updated_output, gr.update(interactive=False, placeholder="Processing..."), gr.update(value="")
        
        if terminal_state.get("running", False):
            return current_output, gr.update(), user_input
        
        terminal_state["stop_requested"] = False
        terminal_state["running"] = True
        while not terminal_state["output_queue"].empty(): terminal_state["output_queue"].get_nowait() if True else None
        terminal_state["last_input_state"] = "processing"
        terminal_state["task_generation"] = terminal_state.get("task_generation", 0) + 1
        initial_output = f"Task: {user_input}\n{'='*60}\n"
        terminal_state["current_output"] = initial_output
        
        task_thread = Thread(target=run_analysis_task, args=(user_input,), daemon=True)
        terminal_state["task_thread"] = task_thread
        task_thread.start()
        
        return initial_output, gr.update(interactive=False, placeholder="Processing..."), ""
    
    with gr.Blocks(
        title="CrowLabs Video Investigation",
        theme=gr.themes.Soft(),
        css=css,
        js="""
        function() {
            setInterval(() => {
                document.querySelectorAll('.ag-cell-range-selected, .ag-cell-range-selected-1, .ag-cell-range-selected-2, .ag-cell-focus, .ag-fill-handle, .ag-range-handle').forEach(el => {
                    el.style.display = 'none';
                    el.style.opacity = '0';
                    el.style.border = 'none';
                    el.style.background = 'transparent';
                    el.remove();
                });
                
                document.querySelectorAll('[class*="selected"], [class*="Selected"], [class*="range"], [class*="Range"]').forEach(el => {
                    if (el.className && (el.className.includes('cell') || el.className.includes('selection'))) {
                        el.style.border = 'none';
                        el.style.background = 'transparent';
                        el.style.boxShadow = 'none';
                    }
                });
            }, 30);
        }
        """
    ) as interface:
        import base64

        with open("./Crow.jpg", "rb") as f:
            crow_b64 = base64.b64encode(f.read()).decode()

        gr.HTML(f'''
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 5px;">
            <img src="data:image/jpeg;base64,{crow_b64}" style="width: 40px; height: 40px;"/>
            <h1 style="margin: 0;">CrowLabs</h1>
        </div>
        <p style="margin-left: 50px; margin-top: 5px; margin-bottom: 15px;">Video Investigation Toolbox</p>
        ''')
        gr.Markdown("---")

        gr.Markdown("## 💻 Console")

        with gr.Row():
            with gr.Column(scale=9):
                task_input = gr.Textbox(
                    label="Input",
                    placeholder="Type your analysis task and press Enter...",
                    lines=2,
                    max_lines=4,
                    show_label=False
                )
            with gr.Column(scale=1):
                stop_btn = gr.Button("⏹️ Stop", size="lg", variant="stop")

        
        output = gr.Textbox(
            label="Console Output",
            lines=20,
            max_lines=20,
            show_copy_button=True,
            interactive=False,
            autoscroll=True,
            show_label=True,
            elem_id="console_output"
        )

        gr.Markdown("---")
        gr.Markdown("## 📊 Segments")
        
        segments_table = gr.Dataframe(
            headers=["Evidence"],
            datatype=["str"],
            col_count=(1, "fixed"),
            row_count=(1000, "dynamic"), 
            interactive=False,
            wrap=True,
            line_breaks=True,
            show_label=False,
            scale=1
        )

        gr.Markdown("---")
        gr.Markdown("## 🎬 Videos")
        
        with gr.Row():
            video_dropdown = gr.Dropdown(
                label="Select Video",
                choices=get_video_list(),
                interactive=True,
                scale=4,
                allow_custom_value=True
            )
            refresh_btn = gr.Button("🔄 Refresh", size="lg", scale=1)
        
        video_player = gr.Video(label="Video Player", height=500, show_label=True, autoplay=False)
        seek_time = gr.Number(value=0, visible=False)
        
        task_input.submit(
            fn=handle_submission,
            inputs=[task_input, output],
            outputs=[output, task_input, task_input],
            queue=False
        )
        
        stop_btn.click(
            fn=stop_task,
            outputs=[output, task_input, segments_table]
        )
        
        video_dropdown.change(
            fn=load_video,
            inputs=video_dropdown,
            outputs=video_player
        )
        
        refresh_btn.click(
            fn=refresh_videos,
            outputs=video_dropdown
        )

        segments_table.select(
            fn=load_segment_with_seek,
            outputs=[video_player, seek_time, video_dropdown]
        ).then(
            fn=None,
            inputs=[seek_time],
            outputs=[seek_time],
            js="""
            (time) => {
                const killBlue = () => {
                    // Only kill blue in the segments dataframe container
                    const dfContainer = document.querySelector('[data-testid="dataframe"]');
                    if (dfContainer) {
                        dfContainer.querySelectorAll('.ag-row, .ag-cell').forEach(el => {
                            el.classList.remove('ag-row-selected', 'ag-row-focus', 'ag-row-hover', 'ag-cell-focus', 'ag-cell-range-selected');
                            el.removeAttribute('aria-selected');
                            el.style.setProperty('background-color', 'transparent', 'important');
                            el.style.setProperty('background', 'none', 'important');
                            el.style.setProperty('border', 'none', 'important');
                            el.style.setProperty('outline', 'none', 'important');
                        });
                        
                        // Kill the range handle only in dataframe
                        dfContainer.querySelectorAll('.ag-range-handle, .ag-fill-handle, .ag-selection-fill-handle').forEach(el => {
                            el.remove();
                        });
                    }
                };
                
                killBlue();
                setTimeout(killBlue, 10);
                setTimeout(killBlue, 50);
                setTimeout(killBlue, 100);
                setTimeout(killBlue, 200);
                
                // Video playback (unchanged)
                document.querySelectorAll('video').forEach(v => {
                    v.pause();
                    v.muted = true;
                    v.volume = 0;
                });
                
                setTimeout(() => {
                    const allVids = document.querySelectorAll('video');
                    allVids.forEach((v, i) => {
                        if (i < allVids.length - 1) {
                            v.remove();
                        }
                    });
                    
                    const vid = document.querySelectorAll('video')[0];
                    if (vid) {
                        vid.muted = false;
                        vid.volume = 1;
                        vid.currentTime = time;
                        vid.play();
                    }
                }, 150);
                
                return time;
            }
            """
        )   

        interface.load(
            fn=get_current_output,
            outputs=[output, task_input]
        ).then(
            fn=refresh_videos,
            outputs=video_dropdown
        ).then(
            fn=get_segments_data,
            outputs=segments_table
        )

        timer = gr.Timer(value=0.5, active=True)
        segments_timer = gr.Timer(value=2.0, active=True)

        timer.tick(
            fn=poll_output,
            outputs=[output, task_input]
        )
        
        segments_timer.tick(
            fn=get_segments_data,
            outputs=segments_table
        )
    
    return interface

def main():
    system = GenericAutonomousDecompositionSystem()
    
    if len(sys.argv) > 1 and sys.argv[1].lower() == 'ui':
        print("Launching CrowLabs Video Player & Analysis UI...")
        interface = create_gradio_interface(system)
        interface.launch(server_name="0.0.0.0", server_port=7860, share=True, auth=("admin", "admin"), auth_message="CrowLabs: Video Investigation Toolbox")
    else:
        print("Autonomous Video Analysis System\nType 'quit' to exit\n")
        while True:
            task = input("Task: ").strip()
            if task.lower() in ['quit','exit','q']:
                break
            if task:
                print("\n" + system.solve_any_task(task) + "\n")

if __name__ == "__main__":
    main()
