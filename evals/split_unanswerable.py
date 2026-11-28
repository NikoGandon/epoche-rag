"""Zero-leakage construction of unanswerable queries for Experiment B.

Builds a single bipartite graph connecting all queries (train AND test together)
to their relevant documents, extracts connected components, and samples 30% of
components per bucket (train-only, test-only, mixed) with a fixed seed (42).
Removing all documents of selected components guarantees:
- Every answerable query (train or test) retains 100% of its relevant documents.
- Every unanswerable query (train or test) loses 100% of its relevant documents.
- Zero document overlap between removed documents and answerable queries.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict, deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from epoche.db import load_corpus_jsonl
from epoche.schemas import Document, StrictModel
from evals.download_scifact import load_qrels


class ConnectedComponent(StrictModel):
    """A connected component of the joint (train + test) query-document graph."""

    train_qids: tuple[str, ...]
    test_qids: tuple[str, ...]
    doc_ids: tuple[str, ...]

    @property
    def bucket(self) -> str:
        if self.train_qids and self.test_qids:
            return "mixed"
        if self.train_qids:
            return "train_only"
        return "test_only"

    @property
    def sort_key(self) -> tuple[str, ...]:
        return self.doc_ids + self.train_qids + self.test_qids


class UnanswerableSplit(StrictModel):
    """Result of the zero-leakage Experiment B corpus/query split."""

    seed: int
    unanswerable_fraction: float
    total_components: int
    train_only_components: int
    test_only_components: int
    mixed_components: int
    removed_doc_ids: tuple[str, ...]
    train_answerable_qids: tuple[str, ...]
    train_unanswerable_qids: tuple[str, ...]
    test_answerable_qids: tuple[str, ...]
    test_unanswerable_qids: tuple[str, ...]


def find_connected_components(
    train_qrels: Mapping[str, Mapping[str, int]],
    test_qrels: Mapping[str, Mapping[str, int]],
) -> list[ConnectedComponent]:
    """Find connected components of the joint bipartite graph (train + test queries <-> docs)."""
    overlap = set(train_qrels) & set(test_qrels)
    if overlap:
        raise ValueError(f"Query IDs appear in both train and test qrels: {sorted(overlap)[:5]}")

    adj: dict[str, set[str]] = defaultdict(set)
    for split, qrels in (("train", train_qrels), ("test", test_qrels)):
        for qid, rels in qrels.items():
            qnode = f"Q:{split}:{qid}"
            adj.setdefault(qnode, set())
            for doc_id, score in rels.items():
                if score > 0:
                    dnode = f"D:{doc_id}"
                    adj[qnode].add(dnode)
                    adj[dnode].add(qnode)

    visited: set[str] = set()
    components: list[ConnectedComponent] = []

    for start in sorted(adj):
        if start in visited:
            continue
        queue: deque[str] = deque([start])
        visited.add(start)
        train_qids: list[str] = []
        test_qids: list[str] = []
        doc_ids: list[str] = []

        while queue:
            node = queue.popleft()
            if node.startswith("Q:train:"):
                train_qids.append(node.removeprefix("Q:train:"))
            elif node.startswith("Q:test:"):
                test_qids.append(node.removeprefix("Q:test:"))
            elif node.startswith("D:"):
                doc_ids.append(node.removeprefix("D:"))

            for neighbor in sorted(adj[node]):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        components.append(
            ConnectedComponent(
                train_qids=tuple(sorted(train_qids)),
                test_qids=tuple(sorted(test_qids)),
                doc_ids=tuple(sorted(doc_ids)),
            )
        )

    components.sort(key=lambda c: c.sort_key)
    return components


def build_unanswerable_split(
    train_qrels: Mapping[str, Mapping[str, int]],
    test_qrels: Mapping[str, Mapping[str, int]],
    *,
    unanswerable_fraction: float = 0.30,
    seed: int = 42,
) -> UnanswerableSplit:
    """Sample connected components to remove so ~30% of each split becomes unanswerable."""
    if not (0.0 < unanswerable_fraction < 1.0):
        raise ValueError(
            f"unanswerable_fraction must be in (0, 1), got {unanswerable_fraction}"
        )

    components = find_connected_components(train_qrels, test_qrels)
    train_only = [c for c in components if c.bucket == "train_only"]
    test_only = [c for c in components if c.bucket == "test_only"]
    mixed = [c for c in components if c.bucket == "mixed"]

    rng = random.Random(seed)
    removed_components: list[ConnectedComponent] = []
    kept_components: list[ConnectedComponent] = []

    for bucket in (train_only, test_only, mixed):
        if not bucket:
            continue
        n_remove = round(unanswerable_fraction * len(bucket))
        indices = list(range(len(bucket)))
        selected = set(rng.sample(indices, k=n_remove))
        for idx, comp in enumerate(bucket):
            if idx in selected:
                removed_components.append(comp)
            else:
                kept_components.append(comp)

    removed_doc_ids = tuple(sorted({d for c in removed_components for d in c.doc_ids}))
    train_unanswerable = tuple(sorted(q for c in removed_components for q in c.train_qids))
    test_unanswerable = tuple(sorted(q for c in removed_components for q in c.test_qids))
    train_answerable = tuple(sorted(q for c in kept_components for q in c.train_qids))
    test_answerable = tuple(sorted(q for c in kept_components for q in c.test_qids))

    split = UnanswerableSplit(
        seed=seed,
        unanswerable_fraction=unanswerable_fraction,
        total_components=len(components),
        train_only_components=len(train_only),
        test_only_components=len(test_only),
        mixed_components=len(mixed),
        removed_doc_ids=removed_doc_ids,
        train_answerable_qids=train_answerable,
        train_unanswerable_qids=train_unanswerable,
        test_answerable_qids=test_answerable,
        test_unanswerable_qids=test_unanswerable,
    )
    verify_zero_leakage(split, train_qrels, test_qrels)
    return split


def verify_zero_leakage(
    split: UnanswerableSplit,
    train_qrels: Mapping[str, Mapping[str, int]],
    test_qrels: Mapping[str, Mapping[str, int]],
) -> None:
    """Assert strict zero-leakage invariants across both train and test splits."""
    removed_docs = set(split.removed_doc_ids)

    for split_name, qrels, ans_qids, unans_qids in (
        ("train", train_qrels, split.train_answerable_qids, split.train_unanswerable_qids),
        ("test", test_qrels, split.test_answerable_qids, split.test_unanswerable_qids),
    ):
        ans_set = set(ans_qids)
        unans_set = set(unans_qids)
        if ans_set & unans_set:
            raise AssertionError(f"Overlap between answerable and unanswerable in {split_name}")
        if (ans_set | unans_set) != set(qrels):
            raise AssertionError(f"Split does not cover all {split_name} queries")

        for qid in ans_qids:
            rel_docs = {d for d, s in qrels[qid].items() if s > 0}
            if rel_docs & removed_docs:
                raise AssertionError(
                    f"Leakage: answerable {split_name} query {qid!r} lost relevant doc(s)"
                )

        for qid in unans_qids:
            rel_docs = {d for d, s in qrels[qid].items() if s > 0}
            if not rel_docs.issubset(removed_docs):
                raise AssertionError(
                    f"Leakage: unanswerable {split_name} query {qid!r} still has relevant doc(s)"
                )


def write_reduced_corpus(
    corpus: list[Document],
    removed_doc_ids: set[str],
    output_corpus_path: Path,
) -> int:
    """Write a BEIR-compatible corpus.jsonl excluding ``removed_doc_ids``."""
    output_corpus_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with output_corpus_path.open("w", encoding="utf-8") as fh:
        for doc in corpus:
            if doc.doc_id in removed_doc_ids:
                continue
            record: dict[str, Any] = {
                "_id": doc.doc_id,
                "title": doc.title,
                "text": doc.text,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1
    return kept


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build zero-leakage Experiment B unanswerable split and reduced corpus."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/scifact_abstention"))
    parser.add_argument("--fraction", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    scifact_dir = args.data_dir / "scifact"
    train_qrels = load_qrels(scifact_dir / "qrels" / "train.tsv")
    test_qrels = load_qrels(scifact_dir / "qrels" / "test.tsv")
    corpus = load_corpus_jsonl(scifact_dir / "corpus.jsonl")

    split = build_unanswerable_split(
        train_qrels,
        test_qrels,
        unanswerable_fraction=args.fraction,
        seed=args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.out_dir / "split.json"
    split_path.write_text(split.model_dump_json(indent=2) + "\n", encoding="utf-8")

    corpus_out = args.out_dir / "corpus.jsonl"
    kept_docs = write_reduced_corpus(corpus, set(split.removed_doc_ids), corpus_out)

    print("Experiment B zero-leakage split summary:")
    print(
        f"  Components: total={split.total_components} "
        f"(train_only={split.train_only_components}, "
        f"test_only={split.test_only_components}, mixed={split.mixed_components})"
    )
    print(f"  Corpus    : {len(corpus)} -> {kept_docs} kept ({len(split.removed_doc_ids)} removed)")
    print(
        f"  Train     : {len(split.train_answerable_qids)} answerable, "
        f"{len(split.train_unanswerable_qids)} unanswerable "
        f"({len(split.train_unanswerable_qids) / len(train_qrels):.1%})"
    )
    print(
        f"  Test      : {len(split.test_answerable_qids)} answerable, "
        f"{len(split.test_unanswerable_qids)} unanswerable "
        f"({len(split.test_unanswerable_qids) / len(test_qrels):.1%})"
    )
    print(f"  Saved to  : {split_path} and {corpus_out}")


if __name__ == "__main__":
    main()
