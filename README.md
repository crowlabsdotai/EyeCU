# EyeCU

<img src="./EyeCU.png" width="256"/>

An open-source intelligence system for videos

Built with AutoGen, ChromaDB, Qwen3, VLM2Vec, and Qwen2-VL

EyeCU is a multimodal video intelligence platform that combines multimodal embedding, vision-language models, and multi-agent orchestration to enable sophisticated video understanding and retrieval for investigation.

It has two use cases:
- **Offline investigation**: Search and analyze videos that are already segmented, indexed, and saved in the vector database
- **Real-time detection and screening**: Video segments are evaluated and logged against predefined instructions, `instructions.json`, while being fed to the system (not yet integrated in UI)

## How It Works

1. **Indexing**: Videos are split into segments, embedded using VLM2Vec, and stored in ChromaDB
2. **Search**: User queries are embedded using VLM2Vec and matched against the video database
3. **Analysis**: Retrieved segments are analyzed using vision-language models, Qwen2-VL, to generate captions
4. **Synthesis**: Multi-agent system collaborates to provide comprehensive answers with evidence

## Features

- **Intelligent Indexing**: Automatically processes videos into searchable segments
- **Multimodal Search**: Search videos using text, images, video segments, or specific frames
- **Multi-Agent System**: Autonomous agents (Detective, Coordinator) collaborate to investigate queries
- **Interactive UI**: Gradio-based interface with video playback and evidence visualization
- **Evidence-Based Reasoning**: LLM-powered analysis with citation of relevant video segments for cross-video investigation

## Architecture

<img src="./Architecture.png" width="1024"/>

EyeCU consists of three core components:

### 1. Indexing.py — Video Database Builder
Processes videos and builds a searchable vector database:
- Splits videos into segments (30 seconds by default)
- Generates embeddings via embedding API
- Stores embeddings in ChromaDB with metadata
- Matches segments to instructions from `Instructions.json` for real-time detection and screening
- Runs like a daemon, scanning `./videos` directory every 60 seconds

### 2. Search.py — Video Search Engine
Provides search capabilities:
- Multimodal query support (text, image, frame, and video)
- Caption generation for video segments
- Automatic query enhancement using visual descriptions

### 3. EyeCU-v2.py — Multi-Agent Orchestration & UI
Coordinates agents and provides the user interface:
- **Detective Agent**: Searches for relevant video segments
- **Coordinator Agent**: Analyzes and enhances findings
- **UserProxy**: Gets user feedback if needed
- **GroupChatManager**: Manages agent collaboration
- Gradio interface with real-time output streaming


<img src="./UI.gif" width="2048"/>


## Installation and Deployment 
Tested with an L4 notebook on OVH Cloud:
```bash
# Setup environment
cd EyeCU
bash install.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda create -n EyeCU python=3.10
conda activate EyeCU

# Setup Ollama
wget https://ollama.com/download/ollama-linux-amd64.tgz
tar -xvzf ollama-linux-amd64.tgz
./bin/ollama pull qwen3

# Download models
huggingface-cli download Qwen/Qwen2-VL-2B-Instruct --local-dir ./qwen2-vl-2b

# Install dependencies
pip install -r requirements.txt
 
# Download and install VLM2Vec-V2.0 from: https://huggingface.co/VLM2Vec/VLM2Vec-V2.0
cd VLM2Vec
pip install -r requirements.txt
cd ..
```

### Starting the System

```bash
# Start Ollama
./bin/ollama serve

# Start embedding and VLM service (recommended)
python VLMService-vlm2vec.py

# Alternative VLM services (deprecated)
# python VLMService-smolvlm.py 
# python VLMService-qwen3.py

# Start indexing service
python Indexing.py

# Start EyeCU with UI
python EyeCU-v2.py ui
```

### Using the Interface

1. **Add Videos**: Place video files in the `./videos` directory
2. **Wait for Indexing**: The indexing service will automatically process new videos
3. **Query**: Use the Gradio interface to search and analyze videos
4. **Review Evidence**: View found segments and video playback with timestamps

## Agent Tools

### Detective Agent
- `video_search_tool`: Text-based video search
- `video_search_with_image_tool`: Image + text search

Cross-video investigation using extracted segments as reference:
- `video_search_with_frame_tool`: Frame + text search 
- `video_search_with_video_tool`: Video + text search 

### Coordinator Agent
- `video_caption_tool`: Generate captions for video segments
- `frame_analysis_tool`: Analyze specific frames

## Videos and Data

Sample videos downloaded from [@MasivelOn](https://www.youtube.com/@MasivelOn), our favorite YouTube channel ❤️.

Utilities:
- `dataDownloader.py`: Download videos from YouTube
- `downsample_videos.sh`: Process and downsample videos

## Deprecated Metadata
1. Audio Language Model Mellow
2. YOLO
3. Pose Estimation

## License

EyeCU is an open-source project licensed under the MIT License. Feel free to use, modify, and distribute this project as long as the terms of the license are followed.

## Contribution

We welcome contributions! If you're interested in contributing to EyeCU, please follow these steps:

1. Fork the repository
2. Create a new branch (`git checkout -b feature/YourFeature`)
3. Commit your changes (`git commit -am 'Add some feature'`)
4. Push the branch (`git push origin feature/YourFeature`)
5. Open a pull request and describe your changes

## Contact

For any questions or inquiries, feel free to contact us at:

[Find me here](https://www.linkedin.com/in/amin-abbasloo-3a2747121/)