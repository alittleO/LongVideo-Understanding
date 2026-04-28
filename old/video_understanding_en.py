import os
import torch
import sys
import threading
import time
import subprocess
import datetime
import shutil
import logging
import json  # for saving structured info


def setup_logging(log_dir="/root/Qwen3Omni/logs"):
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"run_{timestamp}.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    logging.info(f"Logging initialized. Log file: {log_file}")


# Add vllm to path as requested
# 根据要求将 vllm 添加到系统路径中
sys.path.append('/root/Qwen3Omni/vllm')

from vllm import LLM, SamplingParams
from transformers import Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info


def slice_video(video_path, segment_duration=10, output_dir="/root/Qwen3Omni/video_slices"):
    """
    Slice video into segments using ffmpeg.
    使用 ffmpeg 将视频切分为片段。
    """
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    # Check if slices already exist
    # 检查切片是否已存在
    if os.path.exists(output_dir):
        existing_slices = sorted([
            os.path.join(output_dir, f)
            for f in os.listdir(output_dir)
            if f.endswith('.mp4') and f.startswith(video_name + "_")
        ])
        if existing_slices:
            logging.info(f"Found {len(existing_slices)} existing slices for {video_name}. Skipping slicing.")
            # 发现已存在的切片，跳过切片。
            return existing_slices

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    
    output_pattern = os.path.join(output_dir, f"{video_name}_%03d.mp4")
    
    # ffmpeg command to slice video
    # ffmpeg 命令切分视频
    # -c copy is fast but might be inaccurate on cut points. 
    # -c copy 速度快但在切割点上可能不准确。
    cmd = [
        "ffmpeg", "-i", video_path,
        "-c", "copy",
        "-map", "0",
        "-segment_time", str(segment_duration),
        "-f", "segment",
        "-reset_timestamps", "1",
        output_pattern
    ]
    
    logging.info(f"Slicing video {video_path} into {segment_duration}s segments...")
    # 正在将视频切分为片段...
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        logging.error(f"Error slicing video: {e}")
        return [video_path]

    slices = sorted([
        os.path.join(output_dir, f)
        for f in os.listdir(output_dir)
        if f.endswith('.mp4')
    ])
    logging.info(f"Created {len(slices)} slices.")
    # 已创建片段。
    return slices


def get_gpu_memory_map():
    """
    Get the current gpu usage.
    获取当前 GPU 使用情况。
    """
    try:
        result = subprocess.check_output(
            [
                'nvidia-smi', '--query-gpu=memory.used',
                '--format=csv,nounits,noheader'
            ],
            encoding='utf-8'
        )
        # Convert lines into a list of integers
        gpu_memory = [int(x) for x in result.strip().split('\n')]
        gpu_memory_map = dict(zip(range(len(gpu_memory)), gpu_memory))
        return gpu_memory_map
    except Exception:
        return {}


def monitor_resources(stop_event, interval=1.0):
    """
    Monitor GPU memory usage in a separate thread.
    在单独的线程中监控 GPU 显存使用情况。
    """
    logging.info("Starting resource monitor... (开始资源监控...)")
    while not stop_event.is_set():
        try:
            gpu_map = get_gpu_memory_map()
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            if gpu_map:
                gpu_info = ", ".join([f"GPU {k}: {v}MB" for k, v in gpu_map.items()])
                logging.info(f"[{timestamp}] Memory Usage (显存使用): {gpu_info}")
            else:
                logging.warning(f"[{timestamp}] Unable to get GPU info (无法获取 GPU 信息)")
        except Exception as e:
            logging.error(f"Error monitoring resources: {e}")
        time.sleep(interval)
    logging.info("Resource monitor stopped. (资源监控已停止)")


def seconds_to_hms(seconds: int) -> str:
    """
    Convert seconds to HH:MM:SS string.
    将秒数转为 HH:MM:SS 字符串，便于后续检索和展示。
    """
    return str(datetime.timedelta(seconds=int(seconds)))


if __name__ == '__main__':
    setup_logging()
    # vLLM engine v1 not supported yet
    # 目前尚不支持 vLLM 引擎 v1 版本
    os.environ['VLLM_USE_V1'] = '0'

    MODEL_PATH = "/root/Qwen3Omni/qwen3-omni"
    VIDEO_PATH = "/root/movie_data/口吃.mp4"

    # Segment length (seconds) used for slicing and timestamps
    SEGMENT_DURATION = 10

    # Slice video
    # 切分视频
    video_slices = slice_video(VIDEO_PATH, segment_duration=SEGMENT_DURATION)

    logging.info(f"Loading model from {MODEL_PATH}")
    logging.info(f"Processing video from {VIDEO_PATH}")

    # Initialize LLM
    # 初始化 LLM
    llm = LLM(
        model=MODEL_PATH,
        trust_remote_code=True,
        gpu_memory_utilization=0.95,
        tensor_parallel_size=torch.cuda.device_count(),
        limit_mm_per_prompt={'video': 1, 'audio': 1},
        max_num_seqs=1,  # single inference to save memory
        max_model_len=32768,
        seed=1234,
    )

    sampling_params = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=8192,
    )

    # a lighter sampling config for summary
    summary_sampling_params = SamplingParams(
        temperature=0.6,
        top_p=0.9,
        top_k=20,
        max_tokens=2048,
    )

    processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)

    logging.info("Starting processing of video slices...")

    # Start monitoring thread
    stop_monitor = threading.Event()
    monitor_thread = threading.Thread(target=monitor_resources, args=(stop_monitor,))
    monitor_thread.start()

    # full_results: list of structured segment info
    full_results = []
    # history_descriptions: for “continuous understanding”
    history_descriptions = []
    HISTORY_WINDOW = 5  # how many past segments to show as context

    try:
        for i, v_path in enumerate(video_slices):
            # Rough timestamp by segment index
            start_sec = i * SEGMENT_DURATION
            end_sec = start_sec + SEGMENT_DURATION

            start_hms = seconds_to_hms(start_sec)
            end_hms = seconds_to_hms(end_sec)

            logging.info(
                f"Processing segment {i+1}/{len(video_slices)}: {v_path} "
                f"({start_hms} -> {end_hms})"
            )

            # Build textual context from previous segments for continuity
            context_text = ""
            if history_descriptions:
                context_text = (
                    "A brief recap of previous video segments (for continuity; you don't need to repeat them verbatim):\n"
                    + "\n".join(history_descriptions[-HISTORY_WINDOW:])
                )

            user_instruction = (
                f"{context_text}\n\n"
                "Now continue watching the next video segment. "
                "Based on the previous context, describe this segment in detail and explain how it connects "
                "to earlier scenes, characters, or events. If any new important events appear, explicitly point them out."
            )

            # Construct message with single video slice
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": v_path},
                        {"type": "text", "text": user_instruction}
                    ],
                }
            ]

            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            # process_mm_info handles the media loading
            audios, images, videos = process_mm_info(messages, use_audio_in_video=True)

            inputs = {
                'prompt': text,
                'multi_modal_data': {},
                "mm_processor_kwargs": {
                    "use_audio_in_video": True,
                },
            }

            if images is not None:
                inputs['multi_modal_data']['image'] = images
            if videos is not None:
                inputs['multi_modal_data']['video'] = videos
            if audios is not None:
                inputs['multi_modal_data']['audio'] = audios

            # Generate response for this slice
            outputs = llm.generate(
                [inputs],
                sampling_params=sampling_params,
                use_tqdm=False
            )

            desc = outputs[0].outputs[0].text.strip()
            logging.info(f"Segment {i+1} Output: {desc}")

            # Store structured info for this segment
            segment_info = {
                "segment_index": i + 1,
                "file_path": v_path,
                "start_time_sec": start_sec,
                "end_time_sec": end_sec,
                "start_time_hms": start_hms,
                "end_time_hms": end_hms,
                "description": desc,
            }
            full_results.append(segment_info)

            # Update history for continuous understanding
            history_descriptions.append(
                f"[Segment {i+1} {start_hms} - {end_hms}] {desc}"
            )

    finally:
        # Stop monitoring thread
        stop_monitor.set()
        monitor_thread.join()

    # ========= Generate overall summary & key event timeline (English) =========
    logging.info("Generating overall video summary and key event timeline...")
    segments_brief_text = "\n".join(
        f"Segment {s['segment_index']} ({s['start_time_hms']} - {s['end_time_hms']}): {s['description']}"
        for s in full_results
    )

    summary_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Below is a chronological list of video segment descriptions. "
                        "Based on this information, please produce:\n"
                        "1. A concise overall summary of the entire video.\n"
                        "2. A time-ordered key event timeline (with timestamps and what happens at each point).\n\n"
                        f"{segments_brief_text}"
                    )
                }
            ]
        }
    ]

    summary_prompt = processor.apply_chat_template(
        summary_messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    summary_inputs = {
        "prompt": summary_prompt,
        "multi_modal_data": {},
        "mm_processor_kwargs": {
            "use_audio_in_video": False,
        },
    }

    summary_outputs = llm.generate(
        [summary_inputs],
        sampling_params=summary_sampling_params,
        use_tqdm=False
    )

    overall_summary = summary_outputs[0].outputs[0].text.strip()
    logging.info("Overall Video Summary and Timeline:")
    logging.info(overall_summary)

    # ========= Combined detailed text for logs =========
    logging.info("Full Video Description (Combined):")
    combined_description_text = "\n\n".join(
        f"Segment {s['segment_index']} ({s['start_time_hms']} - {s['end_time_hms']}):\n{s['description']}"
        for s in full_results
    )
    logging.info(combined_description_text)

    # ========= Save TXT & JSON (English content) =========
    output_dir = "/root/Qwen3Omni/video_descriptions"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    video_name = os.path.splitext(os.path.basename(VIDEO_PATH))[0]

    # 1) Human-readable TXT
    output_file_txt = os.path.join(output_dir, f"{video_name}_description.txt")
    with open(output_file_txt, "w", encoding="utf-8") as f:
        f.write("=== Overall Video Summary & Key Event Timeline ===\n")
        f.write(overall_summary + "\n\n")
        f.write("=== Detailed Segment Descriptions ===\n")
        f.write(combined_description_text)
    logging.info(f"Text description saved to {output_file_txt}")

    # 2) Structured English knowledge JSON for future QA
    knowledge_dir = "/root/Qwen3Omni/video_knowledge"
    if not os.path.exists(knowledge_dir):
        os.makedirs(knowledge_dir)

    knowledge_file = os.path.join(knowledge_dir, f"{video_name}_knowledge.json")

    video_knowledge = {
        "video_name": video_name,
        "video_path": VIDEO_PATH,
        "model_path": MODEL_PATH,
        "segment_duration_seconds": SEGMENT_DURATION,
        "processed_at": datetime.datetime.now().isoformat(),
        "overall_summary_and_timeline": overall_summary,
        "segments": [
            {
                "segment_index": seg["segment_index"],
                "file_path": seg["file_path"],
                "start_time_seconds": seg["start_time_sec"],
                "end_time_seconds": seg["end_time_sec"],
                "start_time_hms": seg["start_time_hms"],
                "end_time_hms": seg["end_time_hms"],
                "description": seg["description"],
            }
            for seg in full_results
        ],
    }

    with open(knowledge_file, "w", encoding="utf-8") as f:
        json.dump(video_knowledge, f, ensure_ascii=False, indent=2)

    logging.info(f"Structured English video knowledge saved to {knowledge_file}")