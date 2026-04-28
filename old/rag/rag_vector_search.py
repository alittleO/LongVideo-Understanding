import argparse
import json
import pickle
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_KNOWLEDGE = "口吃_knowledge.json"
DEFAULT_INDEX_DIR = "vector_index"
SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_rag_path(path: str) -> Path:
    resolved = Path(path)
    if resolved.is_absolute():
        return resolved
    return SCRIPT_DIR / resolved


def load_segments(knowledge_path: Path) -> List[Dict[str, Any]]:
    with knowledge_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    segments = data.get("segments", [])
    if not isinstance(segments, list) or not segments:
        raise ValueError(f"未在 {knowledge_path} 中找到非空 segments 列表")

    cleaned = []
    for segment in segments:
        description = str(segment.get("description", "")).strip()
        if not description:
            continue
        cleaned.append(
            {
                "segment_index": segment.get("segment_index"),
                "file_path": segment.get("file_path"),
                "start_time_sec": segment.get("start_time_sec"),
                "end_time_sec": segment.get("end_time_sec"),
                "start_time_hms": segment.get("start_time_hms"),
                "end_time_hms": segment.get("end_time_hms"),
                "description": description,
            }
        )

    if not cleaned:
        raise ValueError("segments 中没有可用于检索的 description")
    return cleaned


def encode_texts(model: SentenceTransformer, texts: List[str], batch_size: int) -> np.ndarray:
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return np.asarray(embeddings, dtype="float32")


def build_faiss_index(embeddings: np.ndarray) -> Any:
    try:
        import faiss
    except ImportError as exc:
        raise ImportError("缺少 faiss。请先安装：pip install faiss-cpu") from exc

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_index(index_dir: Path, index: Any, metadata: Dict[str, Any], embeddings: np.ndarray) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)

    try:
        import faiss

        # FAISS Windows wheels may fail on non-ASCII paths, so write through a temp ASCII path.
        with tempfile.TemporaryDirectory(prefix="faiss_index_") as tmpdir:
            tmp_index_path = Path(tmpdir) / "segments.faiss"
            faiss.write_index(index, str(tmp_index_path))
            shutil.move(str(tmp_index_path), str(index_dir / "segments.faiss"))
    except ImportError as exc:
        raise ImportError("保存 FAISS 索引需要 faiss-cpu") from exc

    with (index_dir / "metadata.pkl").open("wb") as f:
        pickle.dump(metadata, f)
    np.save(index_dir / "embeddings.npy", embeddings)


def load_index(index_dir: Path) -> tuple[Any, Dict[str, Any]]:
    try:
        import faiss
    except ImportError as exc:
        raise ImportError("缺少 faiss。请先安装：pip install faiss-cpu") from exc

    index_path = index_dir / "segments.faiss"
    metadata_path = index_dir / "metadata.pkl"
    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"未找到索引文件，请先运行 build：{index_dir}")

    # FAISS Windows wheels may fail on non-ASCII paths, so read through a temp ASCII path.
    with tempfile.TemporaryDirectory(prefix="faiss_index_") as tmpdir:
        tmp_index_path = Path(tmpdir) / "segments.faiss"
        shutil.copy2(index_path, tmp_index_path)
        index = faiss.read_index(str(tmp_index_path))
    with metadata_path.open("rb") as f:
        metadata = pickle.load(f)
    return index, metadata


def build(args: argparse.Namespace) -> None:
    knowledge_path = resolve_rag_path(args.knowledge)
    index_dir = resolve_rag_path(args.index_dir)

    segments = load_segments(knowledge_path)
    model = SentenceTransformer(args.model)
    descriptions = [segment["description"] for segment in segments]
    embeddings = encode_texts(model, descriptions, args.batch_size)
    index = build_faiss_index(embeddings)

    metadata = {
        "model": args.model,
        "knowledge_path": str(knowledge_path.resolve()),
        "segments": segments,
    }
    save_index(index_dir, index, metadata, embeddings)
    print(f"索引已保存到：{index_dir.resolve()}")
    print(f"片段数量：{len(segments)}，向量维度：{embeddings.shape[1]}")


def search(args: argparse.Namespace) -> None:
    index_dir = resolve_rag_path(args.index_dir)
    index, metadata = load_index(index_dir)
    model_name = args.model or metadata["model"]
    model = SentenceTransformer(model_name)

    query_embedding = model.encode(
        [args.query],
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    scores, ids = index.search(query_embedding, args.top_k)
    segments = metadata["segments"]

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        segment = segments[int(idx)]
        results.append(
            {
                "score": float(score),
                **segment,
            }
        )

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    for rank, result in enumerate(results, start=1):
        print("=" * 80)
        print(
            f"Top {rank} | score={result['score']:.4f} | "
            f"片段 {result['segment_index']} | "
            f"{result['start_time_hms']} - {result['end_time_hms']}"
        )
        print(f"file_path: {result['file_path']}")
        print(result["description"][: args.max_chars])
        if len(result["description"]) > args.max_chars:
            print("...")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用 embedding + FAISS 对视频片段描述做语义检索"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="构建片段向量索引")
    build_parser.add_argument("--knowledge", default=DEFAULT_KNOWLEDGE, help="knowledge JSON 路径")
    build_parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="索引保存目录")
    build_parser.add_argument("--model", default=DEFAULT_MODEL, help="embedding 模型名")
    build_parser.add_argument("--batch-size", type=int, default=16, help="编码 batch size")
    build_parser.set_defaults(func=build)

    search_parser = subparsers.add_parser("search", help="检索相关片段")
    search_parser.add_argument("query", help="用户问题或检索语句")
    search_parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="索引目录")
    search_parser.add_argument("--model", default=None, help="查询时使用的模型，默认读取索引元数据")
    search_parser.add_argument("--top-k", type=int, default=5, help="返回片段数量")
    search_parser.add_argument("--max-chars", type=int, default=500, help="每条结果最多打印字符数")
    search_parser.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    search_parser.set_defaults(func=search)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
