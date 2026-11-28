"""Download, extract, and verify the BEIR SciFact dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"

EXPECTED_SHA256: dict[str, str] = {
    "scifact.zip": "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    "scifact/corpus.jsonl": "dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6",
    "scifact/queries.jsonl": "8ff84a7c903f722981cd8d595c022660140c51867b27608a6d4910db86080313",
    "scifact/qrels/train.tsv": "a53f2114831916c096b6c37d9e54da68cef4efdcdbd5ed46533601af972acf1d",
    "scifact/qrels/test.tsv": "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c",
}

EXPECTED_FILES = (
    "corpus.jsonl",
    "queries.jsonl",
    "qrels/train.tsv",
    "qrels/test.tsv",
)


def sha256_file(path: Path) -> str:
    """Return the hex-encoded SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive while guarding against path traversal (zip-slip)."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe zip member path: {member.filename!r}")
        zf.extractall(dest_dir)


def _count_jsonl_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _count_qrels(path: Path) -> tuple[int, int]:
    """Return (unique_queries, total_judgments) from a BEIR qrels TSV file."""
    queries: set[str] = set()
    judgments = 0
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            queries.add(row["query-id"])
            judgments += 1
    return len(queries), judgments


def load_queries(queries_path: Path) -> dict[str, str]:
    """Load BEIR queries.jsonl into a mapping ``{query_id: query_text}``."""
    queries: dict[str, str] = {}
    with queries_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            queries[str(record["_id"])] = str(record["text"])
    return queries


def load_qrels(qrels_path: Path) -> dict[str, dict[str, int]]:
    """Load a BEIR qrels TSV into ``{query_id: {doc_id: relevance_score}}``."""
    qrels: dict[str, dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            score = int(row["score"])
            qrels.setdefault(qid, {})[did] = score
    return qrels


def download_scifact(data_dir: Path, *, force: bool = False) -> dict[str, str]:
    """Download and extract BEIR SciFact into ``data_dir``, returning SHA-256 checksums."""
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "scifact.zip"
    dataset_dir = data_dir / "scifact"

    if force or not zip_path.exists():
        print(f"Downloading {SCIFACT_URL} -> {zip_path}")
        urllib.request.urlretrieve(SCIFACT_URL, zip_path)
    else:
        print(f"Using cached archive: {zip_path}")

    if force or not all((dataset_dir / rel).exists() for rel in EXPECTED_FILES):
        print(f"Extracting {zip_path} -> {data_dir}")
        _safe_extract_zip(zip_path, data_dir)
    else:
        print(f"Using extracted dataset: {dataset_dir}")

    checksums: dict[str, str] = {"scifact.zip": sha256_file(zip_path)}
    for rel in EXPECTED_FILES:
        file_path = dataset_dir / rel
        if not file_path.exists():
            raise FileNotFoundError(f"Expected SciFact file missing: {file_path}")
        checksums[f"scifact/{rel}"] = sha256_file(file_path)

    for name, actual in checksums.items():
        expected = EXPECTED_SHA256.get(name)
        if expected is not None and actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {name}: expected {expected}, got {actual}"
            )

    checksums_path = data_dir / "scifact_sha256.json"
    checksums_path.write_text(
        json.dumps(checksums, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    corpus_count = _count_jsonl_lines(dataset_dir / "corpus.jsonl")
    queries_count = _count_jsonl_lines(dataset_dir / "queries.jsonl")
    train_q, train_j = _count_qrels(dataset_dir / "qrels/train.tsv")
    test_q, test_j = _count_qrels(dataset_dir / "qrels/test.tsv")

    print("\nSciFact verification:")
    print(f"  corpus.jsonl  : {corpus_count} documents")
    print(f"  queries.jsonl : {queries_count} queries")
    print(f"  qrels/train   : {train_q} queries, {train_j} judgments")
    print(f"  qrels/test    : {test_q} queries, {test_j} judgments")
    print("\nSHA-256 checksums:")
    for name, digest in checksums.items():
        print(f"  {digest}  {name}")

    return checksums


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and verify BEIR SciFact.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Destination directory for archive and extracted files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if files already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    download_scifact(args.data_dir, force=args.force)


if __name__ == "__main__":
    main()
