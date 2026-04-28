import argparse
import datetime
import json
import logging
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from sentence_transformers import SentenceTransformer

# 把 vllm 加入 path
sys.path.append("/root/Qwen3Omni/vllm")


PROJECT_DIR = Path(__file__).resolve().parent
RAG_DIR = PROJECT_DIR / "rag"
DEFAULT_LOCAL_KNOWLEDGE = RAG_DIR / "口吃_knowledge.json"
DEFAULT_INDEX_DIR = RAG_DIR / "vector_index"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"

sys.path.append(str(RAG_DIR))
from rag_vector_search import load_index


# ------------------------------
# 1. 基础配置 & 日志
# ------------------------------
def setup_logging(log_dir: str = "/root/Qwen3Omni/logs") -> None:
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"qa_rag_{timestamp}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logging.info(f"RAG QA logging initialized. Log file: {log_file}")


# ------------------------------
# 2. RAG 检索器：embedding + FAISS
# ------------------------------
class VectorSegmentRetriever:
    """
    用 rag/vector_index 中的 FAISS 索引检索相关视频片段。
    索引由 rag/rag_vector_search.py build 生成。
    """

    def __init__(self, index_dir: str | Path = DEFAULT_INDEX_DIR, model_name: str | None = None) -> None:
        self.index_dir = Path(index_dir)
        self.index, self.metadata = load_index(self.index_dir)
        self.model_name = model_name or self.metadata["model"]
        self.model = SentenceTransformer(self.model_name)
        self.segments = self.metadata["segments"]
        logging.info(
            "Loaded vector index: %s, model: %s, segments: %s",
            self.index_dir,
            self.model_name,
            len(self.segments),
        )

    def search(self, question: str, top_k: int = 5) -> List[Dict[str, Any]]:
        query_embedding = self.model.encode(
            [question],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        scores, ids = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            segment = dict(self.segments[int(idx)])
            segment["rag_score"] = float(score)
            results.append(segment)
        return results


# ------------------------------
# 3. 构造 prompt 并回答问题：本地 Qwen3-Omni 或 DeepSeek API
# ------------------------------
class VideoQARAGSession:
    """
    一个进程里只加载一次向量检索器，以及可选的本地 Qwen3-Omni。
    每轮问题先用 FAISS 检索片段，再把 top-K 片段作为上下文交给 LLM。
    """

    def __init__(
        self,
        model_path: str = "/root/Qwen3Omni/qwen3-omni",
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        knowledge_path: str | Path = DEFAULT_LOCAL_KNOWLEDGE,
        embedding_model: str | None = None,
        top_k: int = 5,
        gpu_mem_util: float = 0.9,
        answer_backend: str = "local",
        deepseek_model: str = DEFAULT_DEEPSEEK_MODEL,
        deepseek_base_url: str = DEFAULT_DEEPSEEK_BASE_URL,
        deepseek_api_key_env: str = "DEEPSEEK_API_KEY",
    ) -> None:
        self.model_path = model_path
        self.knowledge_path = Path(knowledge_path)
        self.top_k = top_k
        self.answer_backend = answer_backend
        self.deepseek_model = deepseek_model
        self.deepseek_base_url = deepseek_base_url
        self.deepseek_api_key_env = deepseek_api_key_env
        self.retriever = VectorSegmentRetriever(index_dir=index_dir, model_name=embedding_model)
        self.knowledge = self.load_knowledge(self.knowledge_path)

        self.llm = None
        self.sampling_params = None
        self.processor = None

        if self.answer_backend == "local":
            self._init_local_llm(model_path, gpu_mem_util)
        elif self.answer_backend == "deepseek":
            if not os.getenv(self.deepseek_api_key_env):
                raise ValueError(f"未找到环境变量 {self.deepseek_api_key_env}，无法调用 DeepSeek API")
            logging.info("Using DeepSeek API backend. Model: %s", self.deepseek_model)
        else:
            raise ValueError("answer_backend 只能是 'local' 或 'deepseek'")

        logging.info("RAG retriever and answer backend initialized for QA.")

    def _init_local_llm(self, model_path: str, gpu_mem_util: float) -> None:
        import torch
        from transformers import Qwen3OmniMoeProcessor
        from vllm import LLM, SamplingParams

        logging.info(f"Loading local LLM from {model_path} ...")
        self.llm = LLM(
            model=model_path,
            trust_remote_code=True,
            gpu_memory_utilization=gpu_mem_util,
            tensor_parallel_size=torch.cuda.device_count(),
            limit_mm_per_prompt={},  # 问答阶段只用文本，不用多模态
            max_num_seqs=1,
            max_model_len=32768,
            seed=1234,
        )

        self.sampling_params = SamplingParams(
            temperature=0.4,
            top_p=0.9,
            top_k=40,
            max_tokens=1024,
        )

        self.processor = Qwen3OmniMoeProcessor.from_pretrained(model_path)
        logging.info("Local LLM and processor initialized.")

    @staticmethod
    def load_knowledge(knowledge_path: Path) -> Dict[str, Any]:
        if not knowledge_path.exists():
            raise FileNotFoundError(f"Knowledge file not found: {knowledge_path}")

        with knowledge_path.open("r", encoding="utf-8") as f:
            knowledge = json.load(f)

        logging.info(f"Loaded knowledge: {knowledge_path}")
        return knowledge

    def build_context_text(self, question: str) -> str:
        overall = self.knowledge.get("overall_summary_and_timeline", "")
        top_segments = self.retriever.search(question, top_k=self.top_k)

        segment_lines = []
        for seg in top_segments:
            seg_idx = seg.get("segment_index")
            start_hms = seg.get("start_time_hms")
            end_hms = seg.get("end_time_hms")
            score = seg.get("rag_score", 0.0)
            desc = seg.get("description", "")
            segment_lines.append(
                f"- Segment {seg_idx} [{start_hms} - {end_hms}], "
                f"retrieval_score={score:.4f}: {desc}"
            )

        segments_text = "\n".join(segment_lines)

        return (
            "You are a helpful assistant answering questions about a movie.\n"
            "The relevant movie segments below were retrieved by semantic vector search "
            "over segment descriptions.\n"
            "Use ONLY the provided movie summary and retrieved segments to answer. "
            "If the answer cannot be found in this context, say that you are not sure.\n"
            "Answer in the same language as the user's question when possible.\n\n"
            "=== Overall Movie Summary & Timeline ===\n"
            f"{overall}\n\n"
            "=== RAG Retrieved Segments ===\n"
            f"{segments_text}\n"
        )

    @staticmethod
    def build_api_messages(context_text: str, question: str) -> List[Dict[str, str]]:
        return [
            {
                "role": "system",
                "content": context_text,
            },
            {
                "role": "user",
                "content": question,
            },
        ]

    @staticmethod
    def build_local_messages(context_text: str, question: str) -> List[Dict[str, Any]]:
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": context_text}],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": question}],
            },
        ]

    def answer_question(self, question: str) -> str:
        context_text = self.build_context_text(question)
        if self.answer_backend == "deepseek":
            answer = self.answer_with_deepseek(context_text, question)
        else:
            answer = self.answer_with_local_llm(context_text, question)

        logging.info(f"Q: {question}\nA: {answer}")
        return answer

    def answer_with_local_llm(self, context_text: str, question: str) -> str:
        messages = self.build_local_messages(context_text, question)

        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = {
            "prompt": prompt,
            "multi_modal_data": {},
            "mm_processor_kwargs": {
                "use_audio_in_video": False,
            },
        }

        outputs = self.llm.generate(
            [inputs],
            sampling_params=self.sampling_params,
            use_tqdm=False,
        )

        answer = outputs[0].outputs[0].text.strip()
        return answer

    def answer_with_deepseek(self, context_text: str, question: str) -> str:
        api_key = os.getenv(self.deepseek_api_key_env)
        if not api_key:
            raise ValueError(f"未找到环境变量 {self.deepseek_api_key_env}")

        payload = {
            "model": self.deepseek_model,
            "messages": self.build_api_messages(context_text, question),
            "temperature": 0.4,
            "top_p": 0.9,
            "max_tokens": 1024,
            "stream": False,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.deepseek_base_url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                response_data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"DeepSeek API HTTP {exc.code}: {error_body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"DeepSeek API request failed: {exc}") from exc

        return response_data["choices"][0]["message"]["content"].strip()


# ------------------------------
# 4. 命令行交互使用
# ------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG version of video QA")
    parser.add_argument("--model-path", default="/root/Qwen3Omni/qwen3-omni", help="Qwen3-Omni 模型路径")
    parser.add_argument("--knowledge", default=str(DEFAULT_LOCAL_KNOWLEDGE), help="knowledge JSON 路径")
    parser.add_argument("--index-dir", default=str(DEFAULT_INDEX_DIR), help="FAISS 向量索引目录")
    parser.add_argument("--embedding-model", default=None, help="查询用 embedding 模型，默认读取索引元数据")
    parser.add_argument("--top-k", type=int, default=5, help="检索片段数量")
    parser.add_argument("--answer-backend", choices=["local", "deepseek"], default="deepseek", help="回答阶段使用本地模型或 DeepSeek API")
    parser.add_argument("--deepseek-model", default=DEFAULT_DEEPSEEK_MODEL, help="DeepSeek API 模型名")
    parser.add_argument("--deepseek-base-url", default=DEFAULT_DEEPSEEK_BASE_URL, help="DeepSeek chat completions URL")
    parser.add_argument("--deepseek-api-key-env", default="DEEPSEEK_API_KEY", help="保存 DeepSeek API key 的环境变量名")
    parser.add_argument("--gpu-mem-util", type=float, default=0.9, help="vLLM GPU memory utilization")
    parser.add_argument("--log-dir", default="/root/Qwen3Omni/logs", help="日志目录")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    setup_logging(args.log_dir)

    if args.answer_backend == "local":
        # 环境变量保证 vLLM 使用 v0 engine
        os.environ["VLLM_USE_V1"] = "0"

    qa_session = VideoQARAGSession(
        model_path=args.model_path,
        index_dir=args.index_dir,
        knowledge_path=args.knowledge,
        embedding_model=args.embedding_model,
        top_k=args.top_k,
        gpu_mem_util=args.gpu_mem_util,
        answer_backend=args.answer_backend,
        deepseek_model=args.deepseek_model,
        deepseek_base_url=args.deepseek_base_url,
        deepseek_api_key_env=args.deepseek_api_key_env,
    )

    print("=== Movie QA RAG Demo ===")
    print(f"Knowledge: {args.knowledge}")
    print(f"Vector index: {args.index_dir}")
    print(f"Answer backend: {args.answer_backend}")
    print("Type your question about the movie. Type 'exit' to quit.\n")

    while True:
        try:
            user_q = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if user_q.lower() in ["exit", "quit"]:
            print("Bye.")
            break

        if not user_q:
            continue

        answer = qa_session.answer_question(user_q)
        print(f"Answer> {answer}\n")
