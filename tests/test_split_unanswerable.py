"""Tests for zero-leakage connected-component unanswerable splitting."""

from __future__ import annotations

from pathlib import Path

import pytest

from evals.download_scifact import load_qrels
from evals.split_unanswerable import (
    build_unanswerable_split,
    find_connected_components,
    verify_zero_leakage,
)


def test_mixed_connected_component_has_zero_leakage() -> None:
    # Chain linking train and test queries through shared documents:
    # tr1 -- d1 -- te1 -- d2 -- tr2  (all 1 connected component!)
    # Plus isolated train-only and test-only components.
    train_qrels = {
        "tr1": {"d1": 1},
        "tr2": {"d2": 1},
        "tr3": {"d3": 1},
        "tr4": {"d4": 1},
        "tr5": {"d5": 1},
    }
    test_qrels = {
        "te1": {"d1": 1, "d2": 1},
        "te2": {"d6": 1},
        "te3": {"d7": 1},
        "te4": {"d8": 1},
    }

    comps = find_connected_components(train_qrels, test_qrels)
    mixed = [c for c in comps if c.bucket == "mixed"]
    assert len(mixed) == 1
    assert mixed[0].train_qids == ("tr1", "tr2")
    assert mixed[0].test_qids == ("te1",)
    assert mixed[0].doc_ids == ("d1", "d2")

    split = build_unanswerable_split(train_qrels, test_qrels, unanswerable_fraction=0.30, seed=42)
    verify_zero_leakage(split, train_qrels, test_qrels)

    # tr1, tr2, and te1 must share the exact same fate (all answerable or all unanswerable)
    tr1_unans = "tr1" in split.train_unanswerable_qids
    tr2_unans = "tr2" in split.train_unanswerable_qids
    te1_unans = "te1" in split.test_unanswerable_qids
    assert tr1_unans == tr2_unans == te1_unans


def test_split_determinism_and_validation() -> None:
    train_qrels = {f"tr{i}": {f"d{i}": 1} for i in range(10)}
    test_qrels = {f"te{i}": {f"t{i}": 1} for i in range(10)}

    s1 = build_unanswerable_split(train_qrels, test_qrels, unanswerable_fraction=0.30, seed=42)
    s2 = build_unanswerable_split(train_qrels, test_qrels, unanswerable_fraction=0.30, seed=42)
    assert s1 == s2
    assert len(s1.train_unanswerable_qids) == 3
    assert len(s1.test_unanswerable_qids) == 3

    with pytest.raises(ValueError):
        build_unanswerable_split(train_qrels, test_qrels, unanswerable_fraction=0.0)
    with pytest.raises(ValueError):
        build_unanswerable_split(train_qrels, test_qrels, unanswerable_fraction=1.0)


def test_real_scifact_split_zero_leakage_if_downloaded() -> None:
    train_path = Path("data/scifact/qrels/train.tsv")
    test_path = Path("data/scifact/qrels/test.tsv")
    if not (train_path.exists() and test_path.exists()):
        pytest.skip("SciFact dataset not present locally")

    train_qrels = load_qrels(train_path)
    test_qrels = load_qrels(test_path)
    split = build_unanswerable_split(train_qrels, test_qrels, unanswerable_fraction=0.30, seed=42)
    verify_zero_leakage(split, train_qrels, test_qrels)

    assert len(split.train_answerable_qids) + len(split.train_unanswerable_qids) == 809
    assert len(split.test_answerable_qids) + len(split.test_unanswerable_qids) == 300
    # ~30% of 300 test queries (~90 unanswerable)
    assert 70 <= len(split.test_unanswerable_qids) <= 110
