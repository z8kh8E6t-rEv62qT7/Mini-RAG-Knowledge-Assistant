from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

from src import answer, chunk, embed, evaluate, ingest, retrieve


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


@dataclass(frozen=True)
class ArtifactPaths:
    root: Path
    hf_cache_dir: Path
    model_cache_dir: Path
    documents_path: Path
    evaluation_examples_path: Path
    chunks_path: Path
    embeddings_path: Path
    config_path: Path


def artifact_paths(artifacts_dir: Path = ARTIFACTS_DIR) -> ArtifactPaths:
    return ArtifactPaths(
        root=artifacts_dir,
        hf_cache_dir=artifacts_dir / "hf_cache",
        model_cache_dir=artifacts_dir / "model_cache",
        documents_path=artifacts_dir / "documents.json",
        evaluation_examples_path=artifacts_dir / "evaluation_examples.json",
        chunks_path=artifacts_dir / "chunks.json",
        embeddings_path=artifacts_dir / "embeddings.npy",
        config_path=artifacts_dir / "index_config.json",
    )


def build_index(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, object]:
    paths = artifact_paths(artifacts_dir)
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.hf_cache_dir.mkdir(parents=True, exist_ok=True)
    paths.model_cache_dir.mkdir(parents=True, exist_ok=True)

    rows = ingest.load_squad_subset(
        cache_dir=paths.hf_cache_dir,
        dataset_name=ingest.DEFAULT_DATASET_NAME,
        split=ingest.DEFAULT_SPLIT,
        row_limit=ingest.DEFAULT_ROW_LIMIT,
    )
    documents, evaluation_examples = ingest.build_documents(rows)
    ingest.save_documents(
        documents=documents,
        evaluation_examples=evaluation_examples,
        documents_path=paths.documents_path,
        evaluation_examples_path=paths.evaluation_examples_path,
    )

    chunks = chunk.build_chunks(
        documents=documents,
        chunk_size=chunk.DEFAULT_CHUNK_SIZE,
        chunk_overlap=chunk.DEFAULT_CHUNK_OVERLAP,
    )
    model = embed.load_encoder(
        embed.DEFAULT_MODEL_NAME,
        cache_folder=paths.model_cache_dir,
        local_files_only=_has_cached_model(paths.model_cache_dir),
    )
    embeddings = embed.encode_chunks(model, chunks)

    config = {
        "dataset_name": ingest.DEFAULT_DATASET_NAME,
        "split": ingest.DEFAULT_SPLIT,
        "row_limit": ingest.DEFAULT_ROW_LIMIT,
        "chunk_size": chunk.DEFAULT_CHUNK_SIZE,
        "chunk_overlap": chunk.DEFAULT_CHUNK_OVERLAP,
        "embedding_model": embed.DEFAULT_MODEL_NAME,
        "top_k": retrieve.DEFAULT_TOP_K,
        "similarity_threshold": retrieve.DEFAULT_SIMILARITY_THRESHOLD,
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "evaluation_question_count": len(evaluation_examples),
    }
    retrieve.save_index(
        chunks=chunks,
        embeddings=embeddings,
        config=config,
        chunks_path=paths.chunks_path,
        embeddings_path=paths.embeddings_path,
        config_path=paths.config_path,
    )
    return config


def answer_question(question: str, artifacts_dir: Path = ARTIFACTS_DIR) -> str:
    paths = artifact_paths(artifacts_dir)
    chunks, embeddings, config = _load_ready_index(paths)
    model = embed.load_encoder(
        config["embedding_model"],
        cache_folder=paths.model_cache_dir,
        local_files_only=_has_cached_model(paths.model_cache_dir),
    )
    return _answer_with_loaded_resources(
        question=question,
        chunks=chunks,
        embeddings=embeddings,
        config=config,
        model=model,
    )


def _answer_with_loaded_resources(question: str, chunks, embeddings, config, model) -> str:
    results = retrieve.retrieve_top_k(
        query=question,
        chunks=chunks,
        embeddings=embeddings,
        model=model,
        top_k=config["top_k"],
    )
    grounded_answer = answer.build_grounded_answer(
        question=question,
        results=results,
        threshold=config["similarity_threshold"],
        model=model,
    )
    return format_question_output(question, results, grounded_answer)


def run_interactive(artifacts_dir: Path = ARTIFACTS_DIR) -> int:
    paths = artifact_paths(artifacts_dir)
    chunks, embeddings, config = _load_ready_index(paths)
    model = embed.load_encoder(
        config["embedding_model"],
        cache_folder=paths.model_cache_dir,
        local_files_only=_has_cached_model(paths.model_cache_dir),
    )
    print("Enter a question. Type 'exit' or 'quit' to stop.")
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in {"exit", "quit"}:
            return 0
        if not question:
            continue
        print()
        print(
            _answer_with_loaded_resources(
                question=question,
                chunks=chunks,
                embeddings=embeddings,
                config=config,
                model=model,
            )
        )


def evaluate_index(artifacts_dir: Path = ARTIFACTS_DIR) -> str:
    paths = artifact_paths(artifacts_dir)
    chunks, embeddings, config = _load_ready_index(paths)
    _, evaluation_examples = ingest.load_documents(
        documents_path=paths.documents_path,
        evaluation_examples_path=paths.evaluation_examples_path,
    )
    model = embed.load_encoder(
        config["embedding_model"],
        cache_folder=paths.model_cache_dir,
        local_files_only=_has_cached_model(paths.model_cache_dir),
    )
    summary = evaluate.evaluate_recall_at_k(
        evaluation_examples=evaluation_examples,
        chunks=chunks,
        embeddings=embeddings,
        model=model,
        top_k=config["top_k"],
    )
    return format_evaluation_output(summary)


def format_question_output(
    question: str,
    results: list[retrieve.RetrievedChunk],
    grounded_answer: answer.GroundedAnswer,
) -> str:
    lines = [f"Question: {question}", "", "Top Retrieved Evidence:"]
    if not results:
        lines.append("[none] No chunks were available in the current index.")
    else:
        for rank, result in enumerate(results, start=1):
            lines.append(
                f"[{rank}] {result.chunk.citation} | score={result.score:.4f}"
            )
            lines.append(result.chunk.text[:500])
            lines.append("")

    lines.append("Answer:")
    lines.append(grounded_answer.answer)
    citation_line = ", ".join(grounded_answer.citations) if grounded_answer.citations else "none"
    lines.append(f"Citations: {citation_line}")
    return "\n".join(lines).strip()


def format_evaluation_output(summary: evaluate.EvaluationSummary) -> str:
    lines = [
        "Evaluation Summary:",
        f"Total questions: {summary.total_questions}",
        f"Hits@3: {summary.hits}",
        f"Recall@3: {summary.recall_at_k:.4f}",
        "",
        "Representative Hits:",
    ]
    if summary.hit_examples:
        for example in summary.hit_examples:
            lines.append(f"- {example['question']}")
            lines.append(f"  Retrieved: {', '.join(example['retrieved_citations'])}")
    else:
        lines.append("- none")

    lines.append("")
    lines.append("Representative Misses:")
    if summary.miss_examples:
        for example in summary.miss_examples:
            lines.append(f"- {example['question']}")
            lines.append(f"  Retrieved: {', '.join(example['retrieved_citations'])}")
    else:
        lines.append("- none")

    return "\n".join(lines)


def run_cli(argv: Sequence[str] | None = None, artifacts_dir: Path = ARTIFACTS_DIR) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    action_count = sum(
        bool(action)
        for action in (args.build_index, args.question, args.interactive, args.evaluate)
    )
    if action_count == 0:
        parser.error("Choose at least one action.")

    if sum(bool(action) for action in (args.question, args.interactive, args.evaluate)) > 1:
        parser.error("Choose only one of --question, --interactive, or --evaluate.")

    if args.build_index:
        config = build_index(artifacts_dir=artifacts_dir)
        print("Index build completed.")
        print(json.dumps(config, indent=2))
        if not any((args.question, args.interactive, args.evaluate)):
            return 0

    if args.question:
        try:
            print(answer_question(args.question, artifacts_dir=artifacts_dir))
            return 0
        except FileNotFoundError as error:
            print(error)
            return 1
    if args.interactive:
        try:
            return run_interactive(artifacts_dir=artifacts_dir)
        except FileNotFoundError as error:
            print(error)
            return 1
    if args.evaluate:
        try:
            print(evaluate_index(artifacts_dir=artifacts_dir))
            return 0
        except FileNotFoundError as error:
            print(error)
            return 1
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mini RAG Knowledge Assistant")
    parser.add_argument(
        "--build-index",
        action="store_true",
        help="Build the local chunk and embedding artifacts from SQuAD.",
    )
    parser.add_argument(
        "--question",
        help="Ask a single grounded question against the local index.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start a small interactive QA loop.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run Recall@3 evaluation over the ingested subset.",
    )
    return parser


def _load_ready_index(paths: ArtifactPaths):
    required_paths = (
        paths.documents_path,
        paths.evaluation_examples_path,
        paths.chunks_path,
        paths.embeddings_path,
        paths.config_path,
    )
    missing = [path.name for path in required_paths if not path.exists()]
    if missing:
        missing_text = ", ".join(missing)
        raise FileNotFoundError(
            f"Index artifacts are missing ({missing_text}). Run `python -m src.main --build-index` first."
        )
    return retrieve.load_index(
        chunks_path=paths.chunks_path,
        embeddings_path=paths.embeddings_path,
        config_path=paths.config_path,
    )


def _has_cached_model(model_cache_dir: Path) -> bool:
    return model_cache_dir.exists() and any(model_cache_dir.iterdir())


def main() -> int:
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
