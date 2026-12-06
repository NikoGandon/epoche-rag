"""Download, verify, and load the CLIMATE-FEVER dataset (Diggelmann et al., 2020).

CLIMATE-FEVER contains 1,535 real-world climate claims collected from the web, each annotated
with 5 Wikipedia evidence sentences (7,675 annotated claim-sentence pairs over 5,240 unique
sentences from 1,344 articles). Claim labels are SUPPORTS, REFUTES, NOT_ENOUGH_INFO (naturally
unanswerable, NEI) and DISPUTED; evidence labels are SUPPORTS, REFUTES and NOT_ENOUGH_INFO.

The authors' repository (``tdiggelm/climate-fever-dataset``) states no explicit licence, so the
raw JSONL is downloaded at run time from a pinned commit, verified against its SHA-256, and
never committed to this repository; only derived identifiers and numeric scores are committed.
``export_beir_corpus`` converts the unique evidence sentences into BEIR JSONL (one document per
``evidence_id``) for ingestion via ``python -m epoche.db --corpus ... --index climate_fever``.

Role in Experiment E (see ``docs/preregistration_experiment_e.md``): CLIMATE-FEVER is the
confirmatory, out-of-domain test set for the two-stage rerank -> NLI abstention gate. The
pre-registered independence units (connected components of the claim/evidence bipartite graph,
``build_claim_sentence_units``) and the ``SciFactOpenClaim`` conversion (``to_gate_claims``)
let the Experiment D evaluation functions run on it unchanged.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from epoche.calibration import compute_corpus_sha256
from epoche.schemas import Document, StrictModel
from evals.download_scifact import sha256_file
from evals.download_scifact_open import SciFactOpenClaim, SciFactOpenEvidence

CLIMATE_FEVER_COMMIT = "03de61617b10a5c1935f8e08bb0e8ac1ee775356"
CLIMATE_FEVER_URL = (
    "https://raw.githubusercontent.com/tdiggelm/climate-fever-dataset/"
    f"{CLIMATE_FEVER_COMMIT}/dataset/climate-fever.jsonl"
)
CLIMATE_FEVER_SHA256 = "8a4b9032d861be482ffb49dddfd283ffa6089e654f1e968040011882c5eb6e0b"
EXPECTED_COUNTS: dict[str, int] = {
    "n_claims": 1535,
    "n_answerable": 1061,
    "n_nei": 474,
    "n_disputed": 154,
    "n_corpus_docs": 5240,
    "n_nei_units_component": 209,
    "n_nei_units_nei_component": 271,
    "n_nei_units_claim": 474,
}
EXPECTED_CORPUS_SHA256 = "442d5ef5c32fad8f7f49b6d17845f64d3040d60d5171ddf2155e5e5d096d4d0c"

ClaimLabel = Literal["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "DISPUTED"]
EvidenceLabel = Literal["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
UnitScheme = Literal["component", "nei_component", "claim"]

_UNIT_SCHEMES: tuple[UnitScheme, ...] = ("component", "nei_component", "claim")


class ClimateFeverEvidence(StrictModel):
    """One annotated (claim, evidence sentence) pair in CLIMATE-FEVER."""

    evidence_id: str
    article: str
    sentence: str
    label: EvidenceLabel


class ClimateFeverClaim(StrictModel):
    """One CLIMATE-FEVER claim with its annotated evidence sentences."""

    claim_id: str
    text: str
    claim_label: ClaimLabel
    evidences: tuple[ClimateFeverEvidence, ...]

    @property
    def answerable(self) -> bool:
        """True iff the claim label is not NOT_ENOUGH_INFO."""
        return self.claim_label != "NOT_ENOUGH_INFO"

    @property
    def gold_evidence_ids(self) -> frozenset[str]:
        """Evidence ids labelled SUPPORTS or REFUTES (empty for NEI claims)."""
        return frozenset(
            ev.evidence_id for ev in self.evidences if ev.label in ("SUPPORTS", "REFUTES")
        )


def load_climate_fever_claims(path: Path) -> list[ClimateFeverClaim]:
    """Load CLIMATE-FEVER JSONL into typed claims, keeping file order and verbatim text.

    ``text``, ``article`` and ``sentence`` are kept verbatim (no strip/normalisation).
    Raises ``ValueError`` on a duplicated ``claim_id``, on a NOT_ENOUGH_INFO claim with a
    non-NEI evidence label, or on a non-NEI claim without any SUPPORTS/REFUTES evidence;
    unknown labels are rejected by pydantic validation.
    """
    claims: list[ClimateFeverClaim] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            claim_id = str(rec["claim_id"])
            if claim_id in seen_ids:
                raise ValueError(f"Duplicate claim_id {claim_id!r} in {path}")
            seen_ids.add(claim_id)
            evidences = tuple(
                ClimateFeverEvidence(
                    evidence_id=str(ev["evidence_id"]),
                    article=str(ev["article"]),
                    sentence=str(ev["evidence"]),
                    label=ev["evidence_label"],
                )
                for ev in rec["evidences"]
            )
            claim = ClimateFeverClaim(
                claim_id=claim_id,
                text=str(rec["claim"]),
                claim_label=rec["claim_label"],
                evidences=evidences,
            )
            if claim.claim_label == "NOT_ENOUGH_INFO":
                decisive = [ev for ev in claim.evidences if ev.label != "NOT_ENOUGH_INFO"]
                if decisive:
                    raise ValueError(
                        f"Claim {claim_id!r} is NOT_ENOUGH_INFO but evidence "
                        f"{decisive[0].evidence_id!r} has label {decisive[0].label!r}"
                    )
            elif not any(ev.label in ("SUPPORTS", "REFUTES") for ev in claim.evidences):
                raise ValueError(
                    f"Claim {claim_id!r} has label {claim.claim_label!r} but no "
                    "SUPPORTS/REFUTES evidence"
                )
            claims.append(claim)
    return claims


def climate_fever_documents(claims: Sequence[ClimateFeverClaim]) -> list[Document]:
    """One ``Document`` per unique ``evidence_id`` (verbatim title/text), sorted by doc_id.

    Raises ``ValueError`` if the same ``evidence_id`` appears with a different ``article``
    or ``sentence``.
    """
    by_id: dict[str, Document] = {}
    for claim in claims:
        for ev in claim.evidences:
            existing = by_id.get(ev.evidence_id)
            if existing is None:
                by_id[ev.evidence_id] = Document(
                    doc_id=ev.evidence_id, title=ev.article, text=ev.sentence
                )
            elif existing.title != ev.article or existing.text != ev.sentence:
                raise ValueError(
                    f"Conflicting evidence_id {ev.evidence_id!r}: "
                    f"({existing.title!r}, {existing.text!r}) vs "
                    f"({ev.article!r}, {ev.sentence!r})"
                )
    return [by_id[doc_id] for doc_id in sorted(by_id)]


def export_beir_corpus(claims: Sequence[ClimateFeverClaim], out_path: Path) -> int:
    """Write the unique evidence sentences as BEIR ``{_id, title, text}`` JSONL lines."""
    docs = climate_fever_documents(claims)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(
                json.dumps(
                    {"_id": doc.doc_id, "title": doc.title, "text": doc.text},
                    ensure_ascii=False,
                )
                + "\n"
            )
    return len(docs)


def build_claim_sentence_units(
    claims: Sequence[ClimateFeverClaim], *, scheme: UnitScheme
) -> dict[str, str]:
    """Map each included ``claim_id`` to its independence unit id ``cf_{scheme}_{i:04d}``.

    - ``component``: connected components (path-compressing union-find over nodes
      ``"q:<claim_id>"`` and ``"e:<evidence_id>"``) of the bipartite graph with an edge for
      every annotated (claim, evidence) pair regardless of label, over all claims.
    - ``nei_component``: same construction restricted to NOT_ENOUGH_INFO claims.
    - ``claim``: every claim is its own unit.

    Unit ids are deterministic and input-order independent: included claims are visited
    sorted by ``claim_id`` (lexicographic string order) and each component root gets the
    next id in first-seen order.
    """
    if scheme == "nei_component":
        included = [c for c in claims if c.claim_label == "NOT_ENOUGH_INFO"]
    else:
        included = list(claims)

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

    for claim in included:
        qnode = f"q:{claim.claim_id}"
        find(qnode)
        if scheme != "claim":
            for ev in claim.evidences:
                union(qnode, f"e:{ev.evidence_id}")

    root_to_unit: dict[str, str] = {}
    units: dict[str, str] = {}
    for claim in sorted(included, key=lambda c: c.claim_id):
        root = find(f"q:{claim.claim_id}")
        unit = root_to_unit.setdefault(root, f"cf_{scheme}_{len(root_to_unit):04d}")
        units[claim.claim_id] = unit
    return units


def to_gate_claims(
    claims: Sequence[ClimateFeverClaim], *, scheme: UnitScheme
) -> list[SciFactOpenClaim]:
    """Convert CLIMATE-FEVER claims to ``SciFactOpenClaim`` for the Experiment D gate eval.

    Only SUPPORTS/REFUTES evidences are kept (SUPPORTS -> SUPPORT, REFUTES -> CONTRADICT,
    provenance ``climate_fever``), so ``SciFactOpenClaim.answerable`` equals
    ``ClimateFeverClaim.answerable``. ``source_doc_id`` is the claim's unit id under
    ``scheme``, so ``cluster_id`` is ``"src:" + unit_id``; claims outside the unit map
    (answerable claims under ``nei_component``) get ``f"claim:{claim_id}"``.
    """
    units = build_claim_sentence_units(claims, scheme=scheme)
    out: list[SciFactOpenClaim] = []
    for claim in claims:
        evidence: dict[str, SciFactOpenEvidence] = {}
        for ev in claim.evidences:
            label: Literal["SUPPORT", "CONTRADICT"]
            if ev.label == "SUPPORTS":
                label = "SUPPORT"
            elif ev.label == "REFUTES":
                label = "CONTRADICT"
            else:
                continue
            evidence[ev.evidence_id] = SciFactOpenEvidence(
                doc_id=ev.evidence_id,
                label=label,
                provenance="climate_fever",
                sentences=(),
            )
        out.append(
            SciFactOpenClaim(
                claim_id=claim.claim_id,
                text=claim.text,
                evidence=evidence,
                source_doc_id=units.get(claim.claim_id, f"claim:{claim.claim_id}"),
            )
        )
    return out


def verify_sha256(path: Path, expected: str) -> str:
    """Return the SHA-256 of ``path`` if it equals ``expected``, else raise ``ValueError``."""
    digest = sha256_file(path)
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {digest}")
    return digest


def _observed_counts(claims: Sequence[ClimateFeverClaim]) -> dict[str, int]:
    """Compute the ``EXPECTED_COUNTS`` keys from parsed claims."""
    nei = [c for c in claims if not c.answerable]
    counts: dict[str, int] = {
        "n_claims": len(claims),
        "n_answerable": len(claims) - len(nei),
        "n_nei": len(nei),
        "n_disputed": sum(1 for c in claims if c.claim_label == "DISPUTED"),
        "n_corpus_docs": len(climate_fever_documents(claims)),
    }
    for scheme in _UNIT_SCHEMES:
        units = build_claim_sentence_units(claims, scheme=scheme)
        counts[f"n_nei_units_{scheme}"] = len({units[c.claim_id] for c in nei})
    return counts


def download_climate_fever(data_dir: Path, *, force: bool = False) -> dict[str, Any]:
    """Download (if missing or ``force``), verify, and prepare CLIMATE-FEVER under ``data_dir``.

    Verifies the raw JSONL against ``CLIMATE_FEVER_SHA256``, always re-exports the BEIR corpus
    to ``data_dir/climate_fever/corpus_beir.jsonl``, checks the observed counts and corpus
    SHA-256 against ``EXPECTED_COUNTS`` / ``EXPECTED_CORPUS_SHA256`` (raising ``ValueError``
    listing every mismatch), and writes ``data_dir/climate_fever_sha256.json``.
    """
    dataset_dir = data_dir / "climate_fever"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    raw_path = dataset_dir / "climate-fever.jsonl"

    if force or not raw_path.exists():
        print(f"Downloading {CLIMATE_FEVER_URL} -> {raw_path}")
        urllib.request.urlretrieve(CLIMATE_FEVER_URL, raw_path)
    else:
        print(f"Using cached file: {raw_path}")

    raw_sha = verify_sha256(raw_path, CLIMATE_FEVER_SHA256)

    claims = load_climate_fever_claims(raw_path)
    corpus_path = dataset_dir / "corpus_beir.jsonl"
    n_docs = export_beir_corpus(claims, corpus_path)
    print(f"Exported {n_docs} evidence sentences -> {corpus_path}")

    corpus_sha = compute_corpus_sha256(climate_fever_documents(claims))
    counts = _observed_counts(claims)

    mismatches: list[str] = []
    for key in sorted(set(EXPECTED_COUNTS) | set(counts)):
        expected = EXPECTED_COUNTS.get(key)
        actual = counts.get(key)
        if expected != actual:
            mismatches.append(f"  {key}: expected {expected}, got {actual}")
    if corpus_sha != EXPECTED_CORPUS_SHA256:
        mismatches.append(f"  corpus_sha256: expected {EXPECTED_CORPUS_SHA256}, got {corpus_sha}")
    if mismatches:
        raise ValueError("CLIMATE-FEVER verification failed:\n" + "\n".join(mismatches))

    checksums_path = data_dir / "climate_fever_sha256.json"
    checksums_path.write_text(
        json.dumps(
            {"climate-fever.jsonl": raw_sha, "corpus_sha256": corpus_sha},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\nCLIMATE-FEVER verification:")
    print(f"  climate-fever.jsonl : {len(claims)} claims, SHA-256 {raw_sha}")
    print(f"  corpus_beir.jsonl   : {n_docs} documents, corpus_sha256 {corpus_sha}")
    for key in sorted(counts):
        print(f"  {key}: {counts[key]}")

    return {
        "raw_sha256": raw_sha,
        "corpus_sha256": corpus_sha,
        "counts": counts,
        "corpus_path": str(corpus_path),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare CLIMATE-FEVER.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    download_climate_fever(args.data_dir, force=args.force)


if __name__ == "__main__":
    main()
