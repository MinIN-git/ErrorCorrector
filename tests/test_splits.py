import numpy as np
import pytest

from src.data.splits import PARTS, DatasetSplit, load_or_create_split, make_split, target_subsets


TARGETS = np.repeat(np.arange(10), 600)


def test_parts_are_disjoint_complete_and_stratified():
    split = make_split("toy", TARGETS, seed=0)
    all_indices = np.concatenate([split.parts[name] for name in PARTS])
    assert len(all_indices) == len(np.unique(all_indices)) == len(TARGETS)
    for name, fraction in split.fractions.items():
        counts = np.bincount(TARGETS[split.parts[name]], minlength=10)
        assert np.all(counts == round(600 * fraction))


def test_split_is_deterministic_and_roundtrips(tmp_path):
    first = load_or_create_split("toy", TARGETS, seed=1, directory=tmp_path)
    second = load_or_create_split("toy", TARGETS, seed=1, directory=tmp_path)
    assert all(np.array_equal(first.parts[n], second.parts[n]) for n in PARTS)
    assert np.array_equal(make_split("toy", TARGETS, seed=1).parts["test"], first.parts["test"])
    assert isinstance(DatasetSplit.load(tmp_path / "toy_seed1.json"), DatasetSplit)


def test_split_refuses_other_labels(tmp_path):
    load_or_create_split("toy", TARGETS, seed=1, directory=tmp_path)
    with pytest.raises(ValueError):
        load_or_create_split("toy", TARGETS[::-1].copy(), seed=1, directory=tmp_path)


def test_target_subsets_have_no_leakage():
    split = make_split("toy", TARGETS, seed=0)
    target = 3
    subsets = target_subsets(split, TARGETS, target, test_target_share=0.4)
    test = set(subsets.test)

    assert test <= set(split.parts["test"])
    for name in ("backbone_train", "backbone_val", "corrector_negative", "corrector_positive"):
        assert not test & set(getattr(subsets, name)), name
    assert not set(subsets.corrector_negative) & set(split.parts["backbone_train"])
    assert np.all(TARGETS[subsets.backbone_train] != target)
    assert np.all(TARGETS[subsets.corrector_negative] != target)
    assert np.all(TARGETS[subsets.corrector_positive] == target)
    share = np.mean(TARGETS[subsets.test] == target)
    assert abs(share - 0.4) < 0.01


def test_natural_test_share():
    split = make_split("toy", TARGETS, seed=0)
    subsets = target_subsets(split, TARGETS, 3, test_target_share=None)
    assert np.array_equal(subsets.test, split.parts["test"])
