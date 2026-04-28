# LongVideo-Understanding

LongVideo-Understanding is a research prototype for long-video understanding and evidence-based video question answering. It converts a long video into timestamped segment descriptions, builds a searchable knowledge base, and answers questions with retrieved evidence.

## Features

- Slice long videos into short clips with `ffmpeg`.
- Generate structured segment descriptions with a multimodal LLM.
- Save video knowledge as JSON with timestamps, summaries, and timelines.
- Build a FAISS vector index over segment descriptions.
- Retrieve Top-K relevant segments for each question.
- Answer with either a local Qwen-style model or the DeepSeek API.
- Keep experiment notes for MVBench-style long-video evaluation.

## Pipeline

1. Split the source video into fixed-length segments.
2. Run multimodal inference on each segment.
3. Save per-segment descriptions and an overall timeline.
4. Encode segment descriptions with SentenceTransformer.
5. Build a FAISS index for semantic retrieval.
6. Retrieve relevant evidence and generate the final answer.

## Project Structure

```text
.
├── old/
│   ├── video_understanding_zh.py   # video slicing and structured understanding
│   ├── video_qa.py                 # keyword-based QA baseline
│   ├── video_qa_rag.py             # RAG-based video QA
│   └── rag/
│       ├── rag_vector_search.py    # FAISS index build/search
│       └── requirements.txt
├── new/
│   └── video_understanding.ipynb   # notebook experiments
├── tex/                            # project writeups
├── PLAN.md                         # MVBench evaluation plan
└── README.md
```

## Setup

Install Python dependencies:

```bash
pip install -r requirements.txt
```

The video understanding scripts also require:

- `ffmpeg`
- CUDA-compatible PyTorch
- `vllm`
- `transformers`
- Qwen-Omni related utilities and local model files

## Usage

Build the RAG vector index:

```bash
cd old/rag
python rag_vector_search.py build --knowledge 口吃_knowledge.json --index-dir vector_index
```

Search related video segments:

```bash
python rag_vector_search.py search "主角为什么紧张" --top-k 5
```

Run RAG-based QA:

```bash
cd ..
python video_qa_rag.py --question "主角为什么紧张"
```

Use the DeepSeek backend by setting an API key:

```bash
set DEEPSEEK_API_KEY=your_api_key
python video_qa_rag.py --answer-backend deepseek --question "主角为什么紧张"
```

## Evaluation Plan

The project plans to use MVBench and long-video QA benchmarks to compare direct long-video inference with segment-retrieval-augmented QA. Key metrics include answer accuracy, evidence recall, latency, and robustness under different frame or segment budgets.

