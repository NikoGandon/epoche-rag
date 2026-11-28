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


class UnanswerableCalEvalPartition(StrictModel):
    """Component-disjoint partition of removed unanswerable components into cal / eval.

    Every removed component (including all its train AND test queries together) is assigned
    strictly to calibration or evaluation, guaranteeing ``cal_components ∩ eval_components = ∅``
    and exchangeability across components.
    """

    seed: int
    cal_fraction: float
    total_unanswerable_components: int
    cal_component_ids: tuple[str, ...]
    eval_component_ids: tuple[str, ...]
    cal_unanswerable_qids: tuple[str, ...]
    eval_unanswerable_qids: tuple[str, ...]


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


def map_queries_to_components(
    train_qrels: Mapping[str, Mapping[str, int]],
    test_qrels: Mapping[str, Mapping[str, int]],
) -> tuple[dict[str, str], dict[str, str]]:
    """Map every train and test query ID to its deterministic connected component ID."""
    components = find_connected_components(train_qrels, test_qrels)
    train_map: dict[str, str] = {}
    test_map: dict[str, str] = {}
    for idx, comp in enumerate(components):
        comp_id = f"comp_{idx:04d}"
        for qid in comp.train_qids:
            train_map[qid] = comp_id
        for qid in comp.test_qids:
            test_map[qid] = comp_id
    return train_map, test_map


def partition_unanswerable_components(
    train_qrels: Mapping[str, Mapping[str, int]],
    test_qrels: Mapping[str, Mapping[str, int]],
    split: UnanswerableSplit,
    *,
    cal_fraction: float = 2.0 / 3.0,
    seed: int = 42,
) -> UnanswerableCalEvalPartition:
    """Randomly partition removed unanswerable components into disjoint cal (~2/3) / eval (~1/3).

    Each removed connected component (with ALL its train and test queries combined) goes
    strictly to calibration OR evaluation so that ``cal_components ∩ eval_components = ∅``.
    """
    if not (0.0 < cal_fraction < 1.0):
        raise ValueError(f"cal_fraction must be in (0, 1), got {cal_fraction}")

    all_unans = set(split.train_unanswerable_qids) | set(split.test_unanswerable_qids)
    components = find_connected_components(train_qrels, test_qrels)

    removed_indexed: list[tuple[str, ConnectedComponent]] = []
    for idx, comp in enumerate(components):
        comp_qids = set(comp.train_qids) | set(comp.test_qids)
        if comp_qids and comp_qids.issubset(all_unans):
            removed_indexed.append((f"comp_{idx:04d}", comp))
        elif comp_qids & all_unans:
            raise AssertionError(
                f"Component comp_{idx:04d} mixes answerable and unanswerable queries"
            )

    if not removed_indexed:
        raise ValueError("No unanswerable components found in split")

    rng = random.Random(seed)
    n_cal = max(1, min(len(removed_indexed) - 1, round(cal_fraction * len(removed_indexed))))
    cal_indices = set(rng.sample(range(len(removed_indexed)), k=n_cal))

    cal_comp_ids: list[str] = []
    eval_comp_ids: list[str] = []
    cal_qids: list[str] = []
    eval_qids: list[str] = []

    for pos, (comp_id, comp) in enumerate(removed_indexed):
        qids = (*comp.train_qids, *comp.test_qids)
        if pos in cal_indices:
            cal_comp_ids.append(comp_id)
            cal_qids.extend(qids)
        else:
            eval_comp_ids.append(comp_id)
            eval_qids.extend(qids)

    partition = UnanswerableCalEvalPartition(
        seed=seed,
        cal_fraction=cal_fraction,
        total_unanswerable_components=len(removed_indexed),
        cal_component_ids=tuple(sorted(cal_comp_ids)),
        eval_component_ids=tuple(sorted(eval_comp_ids)),
        cal_unanswerable_qids=tuple(sorted(cal_qids)),
        eval_unanswerable_qids=tuple(sorted(eval_qids)),
    )
    verify_disjoint_cal_eval(partition, split, train_qrels, test_qrels)
    return partition


def verify_disjoint_cal_eval(
    partition: UnanswerableCalEvalPartition,
    split: UnanswerableSplit,
    train_qrels: Mapping[str, Mapping[str, int]],
    test_qrels: Mapping[str, Mapping[str, int]],
) -> None:
    """Assert strict zero component overlap between calibration and evaluation unanswerables."""
    cal_comps = set(partition.cal_component_ids)
    eval_comps = set(partition.eval_component_ids)
    if cal_comps & eval_comps:
        shared = sorted(cal_comps & eval_comps)[:5]
        raise AssertionError(f"Leakage: calibration and evaluation share components: {shared}")

    cal_qids = set(partition.cal_unanswerable_qids)
    eval_qids = set(partition.eval_unanswerable_qids)
    if cal_qids & eval_qids:
        raise AssertionError("Leakage: calibration and evaluation share query IDs")

    expected_unans = set(split.train_unanswerable_qids) | set(split.test_unanswerable_qids)
    if (cal_qids | eval_qids) != expected_unans:
        raise AssertionError("Partition does not cover all unanswerable queries")

    train_map, test_map = map_queries_to_components(train_qrels, test_qrels)
    all_map = {**train_map, **test_map}

    actual_cal_comps = {all_map[q] for q in cal_qids}
    actual_eval_comps = {all_map[q] for q in eval_qids}
    if actual_cal_comps != cal_comps or actual_eval_comps != eval_comps:
        raise AssertionError("Query-to-component mapping inconsistent with partition")
    if actual_cal_comps & actual_eval_comps:
        raise AssertionError("Leakage: calibration and evaluation queries share a component")

    ans_comps = {
        all_map[q] for q in (*split.train_answerable_qids, *split.test_answerable_qids)
    }
    if (cal_comps | eval_comps) & ans_comps:
        raise AssertionError("Leakage: unanswerable partition overlaps with answerable components")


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
