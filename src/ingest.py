from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any, Iterable


DEFAULT_DATASET_NAME = "rajpurkar/squad"
DEFAULT_SPLIT = "validation"
DEFAULT_ROW_LIMIT = 10000


@dataclass(frozen=True)
class ContextSpan:
    context_id: str
    text: str
    row_ids: list[str]
    word_start: int
    word_end: int


@dataclass(frozen=True)
class AggregatedDocument:
    source_title: str
    text: str
    contexts: list[ContextSpan]


@dataclass(frozen=True)
class EvaluationExample:
    question_id: str
    question: str
    answers: list[str]
    source_title: str
    context_id: str
    row_id: str


def load_squad_subset(
    cache_dir: Path,
    dataset_name: str = DEFAULT_DATASET_NAME,
    split: str = DEFAULT_SPLIT,
    row_limit: int = DEFAULT_ROW_LIMIT,
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    hub_cache_dir = cache_dir / "hub"
    datasets_cache_dir = cache_dir / "datasets"
    hub_cache_dir.mkdir(parents=True, exist_ok=True)
    datasets_cache_dir.mkdir(parents=True, exist_ok=True)

    previous_env = {
        "HF_HOME": os.environ.get("HF_HOME"),
        "HF_HUB_CACHE": os.environ.get("HF_HUB_CACHE"),
        "HF_DATASETS_CACHE": os.environ.get("HF_DATASETS_CACHE"),
    }
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(hub_cache_dir)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache_dir)

    try:
        from datasets import load_dataset

        dataset = load_dataset(
            dataset_name,
            split=split,
            cache_dir=str(datasets_cache_dir),
        )
    finally:
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    subset = dataset.select(range(min(row_limit, len(dataset))))
    return list(subset)


def build_documents(
    rows: Iterable[dict[str, Any]],
) -> tuple[list[AggregatedDocument], list[EvaluationExample]]:
    grouped: dict[str, dict[str, Any]] = {}
    evaluation_examples: list[EvaluationExample] = []

    for row in rows:
        title = row["title"].strip()
        title_group = grouped.setdefault(
            title,
            {"contexts": [], "context_lookup": {}},
        )
        context_text = row["context"].strip()
        context_lookup = title_group["context_lookup"]
        context_id = context_lookup.get(context_text)
        if context_id is None:
            context_id = f"{title}::context-{len(title_group['contexts'])}"
            context_lookup[context_text] = context_id
            title_group["contexts"].append(
                {
                    "context_id": context_id,
                    "text": context_text,
                    "row_ids": [row["id"]],
                }
            )
        else:
            for context in title_group["contexts"]:
                if context["context_id"] == context_id:
                    context["row_ids"].append(row["id"])
                    break

        answers = [text for text in row["answers"]["text"] if text]
        evaluation_examples.append(
            EvaluationExample(
                question_id=row["id"],
                question=row["question"].strip(),
                answers=answers,
                source_title=title,
                context_id=context_id,
                row_id=row["id"],
            )
        )

    documents: list[AggregatedDocument] = []
    for title, title_group in grouped.items():
        text_segments: list[str] = []
        context_spans: list[ContextSpan] = []
        current_word_index = 0

        for context in title_group["contexts"]:
            context_text = context["text"]
            words = context_text.split()
            word_start = current_word_index
            word_end = word_start + len(words)
            context_spans.append(
                ContextSpan(
                    context_id=context["context_id"],
                    text=context_text,
                    row_ids=list(context["row_ids"]),
                    word_start=word_start,
                    word_end=word_end,
                )
            )
            text_segments.append(context_text)
            current_word_index = word_end

        documents.append(
            AggregatedDocument(
                source_title=title,
                text="\n\n".join(text_segments),
                contexts=context_spans,
            )
        )

    return documents, evaluation_examples


def save_documents(
    documents: list[AggregatedDocument],
    evaluation_examples: list[EvaluationExample],
    documents_path: Path,
    evaluation_examples_path: Path,
) -> None:
    documents_path.parent.mkdir(parents=True, exist_ok=True)
    documents_path.write_text(
        json.dumps([asdict(document) for document in documents], indent=2),
        encoding="utf-8",
    )
    evaluation_examples_path.write_text(
        json.dumps([asdict(example) for example in evaluation_examples], indent=2),
        encoding="utf-8",
    )


def load_documents(
    documents_path: Path,
    evaluation_examples_path: Path,
) -> tuple[list[AggregatedDocument], list[EvaluationExample]]:
    document_payload = json.loads(documents_path.read_text(encoding="utf-8"))
    evaluation_payload = json.loads(evaluation_examples_path.read_text(encoding="utf-8"))

    documents = [
        AggregatedDocument(
            source_title=document["source_title"],
            text=document["text"],
            contexts=[
                ContextSpan(
                    context_id=context["context_id"],
                    text=context["text"],
                    row_ids=list(context["row_ids"]),
                    word_start=context["word_start"],
                    word_end=context["word_end"],
                )
                for context in document["contexts"]
            ],
        )
        for document in document_payload
    ]
    evaluation_examples = [
        EvaluationExample(
            question_id=example["question_id"],
            question=example["question"],
            answers=list(example["answers"]),
            source_title=example["source_title"],
            context_id=example["context_id"],
            row_id=example["row_id"],
        )
        for example in evaluation_payload
    ]
    return documents, evaluation_examples
