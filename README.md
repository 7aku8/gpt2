# GPT-2 from Scratch

A character-level GPT-2 language model trained on YouTube video transcriptions. Built as a learning project following Andrej Karpathy's approach.

## Overview

The model is trained on Polish speech data scraped from YouTube, using a custom transcription pipeline. After training, it generates new text in a similar style.

## Scripts

| Script | Description |
|--------|-------------|
| `transcribe_yt.py` | Downloads a YouTube video and transcribes it to Markdown using Whisper (local or Groq API) |
| `remove_stars.py` | Strips timestamps from `data/transcription.md` → `data/transcription.txt` |
| `gpt.py` | Trains the GPT model on `transcription.txt` and saves `model.pt` |
| `generate.py` | Loads `model.pt` and generates text |

## Workflow

```bash
# 1. Transcribe a YouTube video
python transcribe_yt.py "https://www.youtube.com/watch?v=..." --groq
# or locally:
python transcribe_yt.py "https://www.youtube.com/watch?v=..."

# 2. Strip timestamps
python remove_stars.py

# 3. Train the model
python gpt.py

# 4. Generate text
python generate.py
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

For Groq API transcription:
```bash
export GROQ_API_KEY="your_key"
```

## Model Architecture

- 4-layer Transformer decoder with multi-head causal self-attention
- 256-dim embeddings, 4 attention heads, 256 context length
- ~2M parameters
- Trained with AdamW, cosine LR schedule, early stopping, and mixed precision (fp16)
- Supports MPS (Apple Silicon), CUDA, and CPU

[YouTube Link](https://www.youtube.com/watch?v=l8pRSuU81PU&t=116s)
