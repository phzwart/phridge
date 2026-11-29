"""Offline pieces of the stratified post-MR pipeline: binning, crystal-form pairing, origin alignment."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cctbx")

from cctbx import crystal  # noqa: E402

from examples.datasets.mr_pipeline import BIN_LABELS, _bin, _same_form, align_origin, select_pairs  # noqa: E402


def test_bins_cover_the_requested_ranges():
    assert BIN_LABELS[_bin(2.9)] == "3.00-2.50"
    assert BIN_LABELS[_bin(3.0)] == "3.00-2.50"
    assert BIN_LABELS[_bin(2.1)] == "2.50-2.00"
    assert BIN_LABELS[_bin(1.8)] == "2.00-1.75"
    assert BIN_LABELS[_bin(1.6)] == "1.75-1.50"
    assert BIN_LABELS[_bin(1.3)] == "1.50-1.25"
    assert BIN_LABELS[_bin(0.9)] == "<1.25"
    assert _bin(3.5) is None


def test_same_form_tolerances():
    c = (42.0, 41.0, 72.0, 90.0, 104.0, 90.0)
    assert _same_form(c, (42.3, 41.2, 72.5, 90.0, 104.5, 90.0))
    assert not _same_form(c, (43.0, 41.0, 72.0, 90.0, 104.0, 90.0))
    assert not _same_form(c, (42.0, 41.0, 72.0, 90.0, 106.0, 90.0))


def test_select_pairs_needs_same_sequence_group_and_form():
    table = {
        "aaaa": {"d_min": 1.6, "cell": (50, 60, 70, 90, 90, 90), "sg": "P 21 21 21", "seq": "s1"},
        "bbbb": {"d_min": 2.2, "cell": (50.2, 60.1, 70.3, 90, 90, 90), "sg": "P 21 21 21", "seq": "s1"},
        "cccc": {"d_min": 1.6, "cell": (50, 60, 70, 90, 90, 90), "sg": "P 21 21 21", "seq": "s2"},
        "dddd": {"d_min": 1.6, "cell": (55, 60, 70, 90, 90, 90), "sg": "P 21 21 21", "seq": "s2"},
    }
    plan = select_pairs(table, per_bin=5, oversample=1, seed=0)
    pairs = {(x["target"], x["partner"]) for x in plan}
    assert pairs == {("aaaa", "bbbb"), ("bbbb", "aaaa")}


class _Atom:
    def __init__(self, xyz):
        self.xyz = tuple(xyz)
        self.name = " CA "

    def parent(self):
        return self

    altloc = ""


class _H:
    def __init__(self, xyz):
        self._a = [_Atom(x) for x in xyz]

    def atoms(self):
        return self._a


@pytest.mark.parametrize("shift", [(0.5, 0.0, 0.0), (0.0, 0.37, 0.5), (0.5, 0.13, 0.5)])
def test_align_origin_recovers_p21_origin_shift(shift):
    cs = crystal.symmetry(unit_cell=(42.0, 41.0, 72.0, 90, 104, 90), space_group_symbol="P 1 21 1")
    rng = np.random.default_rng(0)
    frac = rng.random((150, 3)) * np.array([0.6, 0.6, 0.6])
    uc = cs.unit_cell()
    target = np.array([uc.orthogonalize(tuple(f)) for f in frac])
    partner = np.array([uc.orthogonalize(tuple(f - np.array(shift))) for f in frac])
    (R, t), med, desc = align_origin(_H(partner), _H(target), cs)
    placed = np.array([uc.orthogonalize(tuple(np.array(uc.fractionalize(tuple(x))) @ R.T + t)) for x in partner])
    d = np.array([uc.fractionalize(tuple(p)) for p in placed]) - frac
    d -= np.round(d)
    assert med < 0.3
    assert np.sqrt(np.mean(np.sum((d @ np.array(uc.orthogonalization_matrix()).reshape(3, 3).T) ** 2, 1))) < 0.3
