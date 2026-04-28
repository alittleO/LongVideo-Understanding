import os
import sys
import json
import datetime
import logging

import torch

# 把 vllm 加入 path
sys.path.append('/root/Qwen3Omni/vllm')

from vllm import LLM, SamplingParams
from transformers import Qwen3OmniMoeProcessor


# ------------------------------
# 1. 基础配置 & 日志
# ------------------------------
def setup_logging(log_dir="/root/Qwen3Omni/logs"):
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"qa_{timestamp}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logging.info(f"QA logging initialized. Log file: {log_file}")


# ------------------------------
# 2. 简单检索器：从 JSON 中选出与问题最相关的片段
# ------------------------------
def simple_keyword_score(question: str, text: str) -> int:
    """
    Very naive keyword overlap scoring.
    非常简单的关键词重合打分（可以以后换成向量检索）。
    """
    q_tokens = set(question.lower().split())
    t_tokens = set(text.lower().split())
    return len(q_tokens & t_tokens)


def select_relevant_segments(knowledge: dict, question: str, top_k: int = 5):
    """
    从 video_knowledge 中选出与问题最相关的 top_k 个片段。
    你以后可以把这个函数替换成 BM25 / 向量检索。
    """
    segments = knowledge.get("segments", [])
    scored = []
    for seg in segments:
        desc = seg.get("description", "")
        score = simple_keyword_score(question, desc)
        scored.append((score, seg))

    # 分数从大到小排序
    scored.sort(key=lambda x: x[0], reverse=True)
    # 过滤掉得分为 0 的，避免无关内容
    filtered = [item for item in scored if item[0] > 0]

    if not filtered:
        # If nothing matches, just return first few segments for safety.
        return segments[:min(top_k, len(segments))]

    top_segments = [seg for _, seg in filtered[:top_k]]
    return top_segments


# ------------------------------
# 3. 构造 prompt 并调用 Qwen3-Omni（文本模式）
# ------------------------------
class VideoQASession:
    """
    一个进程里只加载一次模型 & processor，复用多轮独立问答。
    """

    def __init__(self,
                 model_path="/root/Qwen3Omni/qwen3-omni",
                 gpu_mem_util=0.9) -> None:
        self.model_path = model_path

        logging.info(f"Loading LLM from {model_path} ...")
        self.llm = LLM(
            model=model_path,
            trust_remote_code=True,
            gpu_memory_utilization=gpu_mem_util,
            tensor_parallel_size=torch.cuda.device_count(),
            limit_mm_per_prompt={},          # 问答阶段只用文本，不用多模态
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
        logging.info("LLM and processor initialized for QA.")

        # 缓存已经加载过的知识库：video_name -> knowledge dict
        self.knowledge_cache = {}

    def load_knowledge(self, video_name: str) -> dict:
        """
        加载某个电影的 knowledge JSON，如果已经加载过就直接用缓存。
        video_name 不带扩展名，例如 '口吃'
        """
        if video_name in self.knowledge_cache:
            return self.knowledge_cache[video_name]

        knowledge_dir = "/root/Qwen3Omni/video_knowledge"
        knowledge_file = os.path.join(knowledge_dir, f"{video_name}_knowledge.json")

        if not os.path.exists(knowledge_file):
            raise FileNotFoundError(f"Knowledge file not found: {knowledge_file}")

        with open(knowledge_file, "r", encoding="utf-8") as f:
            knowledge = json.load(f)

        self.knowledge_cache[video_name] = knowledge
        logging.info(f"Loaded knowledge for video: {video_name}")
        return knowledge

    def build_context_text(self, knowledge: dict, question: str) -> str:
        """
        基于 knowledge 和 question 组装一个上下文文本，喂给 LLM。
        """
        overall = knowledge.get("overall_summary_and_timeline", "")
        top_segments = select_relevant_segments(knowledge, question, top_k=5)

        segments_text_lines = []
        for seg in top_segments:
            seg_idx = seg.get("segment_index")
            start_hms = seg.get("start_time_hms")
            end_hms = seg.get("end_time_hms")
            desc = seg.get("description", "")

            segments_text_lines.append(
                f"- Segment {seg_idx} [{start_hms} - {end_hms}]: {desc}"
            )

        segments_text = "\n".join(segments_text_lines)

        context = (
            "You are a helpful assistant answering questions about a movie.\n"
            "Below is information extracted from the movie, including an overall summary "
            "and several segments that are most relevant to the user's question.\n"
            "Use ONLY this information to answer the question. "
            "If the answer cannot be found in this context, say that you are not sure.\n\n"
            "=== Overall Movie Summary & Timeline ===\n"
            f"{overall}\n\n"
            "=== Relevant Segments ===\n"
            f"{segments_text}\n"
        )

        return context

    def answer_question(self, video_name: str, question: str) -> str:
        """
        核心接口：给定电影名 + 问题，返回回答。
        每次调用都是一个“独立轮次”，不共享 chat history。
        """
        # 1) Load knowledge
        knowledge = self.load_knowledge(video_name)

        # 2) Build context
        context_text = self.build_context_text(knowledge, question)

        # 3) 构造 messages（不使用历史，保证每次是独立的一轮）
        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": context_text
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": question
                    }
                ],
            },
        ]

        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = {
            "prompt": prompt,
            "multi_modal_data": {},       # QA 阶段只用文本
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
        logging.info(f"Q: {question}\nA: {answer}")
        return answer


# ------------------------------
# 4. 示例：命令行交互使用
# ------------------------------
if __name__ == "__main__":
    setup_logging()

    # 环境变量保证 vLLM 使用 v0 engine
    os.environ["VLLM_USE_V1"] = "0"

    # 假设我们针对电影“口吃”，你可以替换为其他 video_name
    DEFAULT_VIDEO_NAME = "口吃"

    qa_session = VideoQASession(
        model_path="/root/Qwen3Omni/qwen3-omni",
        gpu_mem_util=0.9,
    )

    print("=== Movie QA Demo ===")
    print(f"Loaded movie knowledge for: {DEFAULT_VIDEO_NAME}")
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

        answer = qa_session.answer_question(DEFAULT_VIDEO_NAME, user_q)
        print(f"Answer> {answer}\n")