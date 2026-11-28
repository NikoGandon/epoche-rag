"""Tests for zero-leakage connected-component unanswerable splitting."""

from __future__ import annotations

from pathlib import Path

import pytest

from evals.download_scifact import load_qrels
from evals.split_unanswerable import (
    build_unanswerable_split,
    find_connected_components,
    map_queries_to_components,
    partition_unanswerable_components,
    verify_disjoint_cal_eval,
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

    train_map, test_map = map_queries_to_components(train_qrels, test_qrels)
    assert train_map["tr1"] == train_map["tr2"] == test_map["te1"]
    assert train_map["tr1"] != train_map["tr3"]
    assert set(train_map) == set(train_qrels)
    assert set(test_map) == set(test_qrels)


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

    # Disjoint component-level partition of all 172 removed components (~2/3 cal / ~1/3 eval)
    partition = partition_unanswerable_components(train_qrels, test_qrels, split, seed=42)
    verify_disjoint_cal_eval(partition, split, train_qrels, test_qrels)
    assert partition.total_unanswerable_components == 172
    assert len(partition.cal_component_ids) == 115
    assert len(partition.eval_component_ids) == 57
    assert set(partition.cal_component_ids).isdisjoint(partition.eval_component_ids)


def test_disjoint_cal_eval_partition_keeps_mixed_components_intact() -> None:
    # Build 6 mixed components so every removed component contains BOTH train & test queries;
    # verify calibration ∩ evaluation == ∅ at the component level.
    train_qrels = {f"tr{i}": {f"d{i}": 1} for i in range(12)}
    test_qrels = {f"te{i}": {f"d{i}": 1} for i in range(12)}
    split = build_unanswerable_split(train_qrels, test_qrels, unanswerable_fraction=0.50, seed=42)

    partition = partition_unanswerable_components(
        train_qrels, test_qrels, split, cal_fraction=2.0 / 3.0, seed=42
    )
    verify_disjoint_cal_eval(partition, split, train_qrels, test_qrels)

    train_map, test_map = map_queries_to_components(train_qrels, test_qrels)
    all_map = {**train_map, **test_map}
    cal_comps = {all_map[q] for q in partition.cal_unanswerable_qids}
    eval_comps = {all_map[q] for q in partition.eval_unanswerable_qids}
    assert cal_comps & eval_comps == set()
    assert len(cal_comps) == 4
    assert len(eval_comps) == 2
