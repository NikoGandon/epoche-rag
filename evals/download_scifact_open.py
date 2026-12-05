"""Download, verify, and load the SciFact-Open dataset (Wadden et al., EMNLP 2022).

SciFact-Open contains 279 expert-written biomedical claims (sourced from the original
SciFact blind test set, disjoint from BEIR SciFact train/test IDs) evaluated against
pooled evidence over 500K S2ORC abstracts:
- 206 claims with SUPPORT and/or CONTRADICT evidence (406 unique docs: 209 citation + 251 pooled)
- 73 naturally unanswerable (NEI) claims (empty evidence dict, 61 unique source_doc_id clusters)

By default, ``export_beir_corpus`` converts ``corpus_candidates.jsonl`` (12,236 abstracts:
100% of evidence docs plus hard-negative pooled distractors) into BEIR JSONL format so it
can be ingested directly via ``python -m epoche.db --corpus ... --index scifact_open``.
"""

from __future__ import annotations

import argparse
import json
import tarfile
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from epoche.schemas import Document, StrictModel
from evals.download_scifact import sha256_file

SCIFACT_OPEN_URL = (
    "https://scifact.s3.us-west-2.amazonaws.com/scifact-open/latest/scifact_open.tar.gz"
)

EXPECTED_SHA256: dict[str, str] = {
    "scifact_open.tar.gz": "8f4dc238b2eff422bab5c7918fcbddb6996b29d37cb887942ef6ee1a16fb3415",
    "scifact_open/data/claims.jsonl": (
        "ecd7a1bec2fc1b483f9127f6d0927ff17ebeb08e120088c6e037dfc85ce2b63b"
    ),
    "scifact_open/data/claims_metadata.jsonl": (
        "8151419a85d7dabe076c0b38d9cf4cb96ad59dec3c3b1be1781b2b75c1d93195"
    ),
    "scifact_open/data/corpus_candidates.jsonl": (
        "664801e5088c177cd09c01bb410b61e73312bf393f88726f2b9ffb8416f44e0f"
    ),
}

EXPECTED_FILES = (
    "data/claims.jsonl",
    "data/claims_metadata.jsonl",
    "data/corpus_candidates.jsonl",
)


class SciFactOpenEvidence(StrictModel):
    """Evidence annotation for one (claim, doc_id) pair in SciFact-Open."""

    doc_id: str
    label: Literal["SUPPORT", "CONTRADICT"]
    provenance: str
    sentences: tuple[int, ...] = ()


class SciFactOpenClaim(StrictModel):
    """One claim from SciFact-Open with its evidence annotations and source paper cluster."""

    claim_id: str
    text: str
    evidence: dict[str, SciFactOpenEvidence]
    source_doc_id: str | None = None

    @property
    def answerable(self) -> bool:
        """True iff at least one SUPPORT or CONTRADICT evidence abstract exists."""
        return len(self.evidence) > 0

    @property
    def evidence_labels(self) -> frozenset[str]:
        """Set of gold labels present across evidence docs (subset of SUPPORT/CONTRADICT)."""
        return frozenset(ev.label for ev in self.evidence.values())

    @property
    def cluster_id(self) -> str:
        """Independent cluster ID for naturally unanswerable claims (source paper if known)."""
        if self.source_doc_id is not None:
            return f"src:{self.source_doc_id}"
        return f"claim:{self.claim_id}"


def _safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> None:
    """Extract a .tar.gz archive while guarding against path traversal (tar-slip)."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            target = (dest_dir / member.name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Unsafe tar member path: {member.name!r}")
        tf.extractall(dest_dir, filter="data")


def load_scifact_open_claims(
    claims_path: Path,
    metadata_path: Path | None = None,
) -> list[SciFactOpenClaim]:
    """Load SciFact-Open ``claims.jsonl`` (and optional ``claims_metadata.jsonl``)."""
    source_by_id: dict[str, str] = {}
    if metadata_path is not None and metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                src = rec.get("source_doc_id")
                if src is not None:
                    source_by_id[str(rec["id"])] = str(src)

    claims: list[SciFactOpenClaim] = []
    with claims_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cid = str(rec["id"])
            ev_map: dict[str, SciFactOpenEvidence] = {}
            for raw_did, raw_ev in rec.get("evidence", {}).items():
                did = str(raw_did)
                ev_map[did] = SciFactOpenEvidence(
                    doc_id=did,
                    label=raw_ev["label"],
                    provenance=str(raw_ev.get("provenance", "unknown")),
                    sentences=tuple(int(s) for s in raw_ev.get("sentences", ())),
                )
            claims.append(
                SciFactOpenClaim(
                    claim_id=cid,
                    text=str(rec["claim"]),
                    evidence=ev_map,
                    source_doc_id=source_by_id.get(cid),
                )
            )
    return claims


def load_scifact_open_corpus(corpus_path: Path) -> list[Document]:
    """Load SciFact-Open ``corpus_candidates.jsonl`` (or ``corpus.jsonl``) into ``Document``s."""
    docs: list[Document] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            abstract_raw = rec.get("abstract", "")
            text = (
                " ".join(str(s) for s in abstract_raw)
                if isinstance(abstract_raw, list)
                else str(abstract_raw)
            )
            docs.append(
                Document(
                    doc_id=str(rec["doc_id"]),
                    title=str(rec.get("title") or ""),
                    text=text,
                )
            )
    return docs


def export_beir_corpus(src_corpus_path: Path, out_beir_path: Path) -> int:
    """Convert a SciFact-Open JSONL corpus into BEIR ``{_id, title, text}`` JSONL format."""
    docs = load_scifact_open_corpus(src_corpus_path)
    out_beir_path.parent.mkdir(parents=True, exist_ok=True)
    with out_beir_path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(
                json.dumps(
                    {"_id": doc.doc_id, "title": doc.title, "text": doc.text},
                    ensure_ascii=False,
                )
                + "\n"
            )
    return len(docs)


def build_scifact_open_components(
    claims: list[SciFactOpenClaim],
) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Build independent clusters for SciFact-Open claims.

    - Answerable claims sharing any evidence ``doc_id`` OR ``source_doc_id`` are grouped into
      one connected component (so LOCO removal of a component's evidence docs never leaks across
      correlated claims).
    - Naturally unanswerable (NEI) claims are grouped by ``source_doc_id`` (their originating
      paper), ensuring claim + negation pairs share one cluster.

    Returns ``(claim_to_cluster, cluster_to_evidence_docs)``.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for claim in claims:
        qnode = f"q:{claim.claim_id}"
        find(qnode)
        if claim.source_doc_id is not None:
            union(qnode, f"s:{claim.source_doc_id}")
        for did in claim.evidence:
            union(qnode, f"d:{did}")

    root_to_cid: dict[str, str] = {}
    claim_to_cluster: dict[str, str] = {}
    cluster_to_docs: dict[str, set[str]] = {}

    for claim in sorted(claims, key=lambda c: c.claim_id):
        root = find(f"q:{claim.claim_id}")
        cid = root_to_cid.setdefault(root, f"sfo_comp_{len(root_to_cid):04d}")
        claim_to_cluster[claim.claim_id] = cid
        cluster_to_docs.setdefault(cid, set()).update(claim.evidence.keys())

    return claim_to_cluster, cluster_to_docs


def download_scifact_open(data_dir: Path, *, force: bool = False) -> Mapping[str, str]:
    """Download, extract, verify SHA-256, and export BEIR-format ``corpus_candidates``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "scifact_open.tar.gz"
    dataset_dir = data_dir / "scifact_open"

    if force or not archive_path.exists():
        print(f"Downloading {SCIFACT_OPEN_URL} -> {archive_path}")
        urllib.request.urlretrieve(SCIFACT_OPEN_URL, archive_path)
    else:
        print(f"Using cached archive: {archive_path}")

    if force or not all((dataset_dir / rel).exists() for rel in EXPECTED_FILES):
        dataset_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {archive_path} -> {dataset_dir}")
        _safe_extract_tar_gz(archive_path, dataset_dir)
    else:
        print(f"Using extracted dataset: {dataset_dir}")

    checksums: dict[str, str] = {"scifact_open.tar.gz": sha256_file(archive_path)}
    for rel in EXPECTED_FILES:
        file_path = dataset_dir / rel
        if not file_path.exists():
            raise FileNotFoundError(f"Expected SciFact-Open file missing: {file_path}")
        checksums[f"scifact_open/{rel}"] = sha256_file(file_path)

    for name, actual in checksums.items():
        expected = EXPECTED_SHA256.get(name)
        if expected is not None and actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {name}: expected {expected}, got {actual}"
            )

    beir_out = dataset_dir / "corpus_candidates_beir.jsonl"
    if force or not beir_out.exists():
        n_docs = export_beir_corpus(dataset_dir / "data/corpus_candidates.jsonl", beir_out)
        print(f"Exported {n_docs} candidate abstracts -> {beir_out}")

    checksums_path = data_dir / "scifact_open_sha256.json"
    checksums_path.write_text(
        json.dumps(checksums, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    claims = load_scifact_open_claims(
        dataset_dir / "data/claims.jsonl",
        dataset_dir / "data/claims_metadata.jsonl",
    )
    n_ans = sum(1 for c in claims if c.answerable)
    n_nei = len(claims) - n_ans
    print("\nSciFact-Open verification:")
    print(f"  claims.jsonl : {len(claims)} claims ({n_ans} answerable, {n_nei} natural NEI)")
    print(f"  corpus_beir  : {beir_out}")
    return checksums


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare SciFact-Open.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    download_scifact_open(args.data_dir, force=args.force)


if __name__ == "__main__":
    main()
