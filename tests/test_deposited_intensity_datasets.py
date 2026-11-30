"""Checks on the deposited-intensity datasets in examples/datasets.

Only datasets already fetched (``python -m examples.datasets.deposited_intensities
--all``) are checked; nothing is downloaded during the test run.
"""

from __future__ import annotations

import pytest

pytest.importorskip("iotbx")

from cctbx import sgtbx  # noqa: E402
from iotbx.reflection_file_reader import any_reflection_file  # noqa: E402

from examples.datasets.deposited_intensities import ENTRIES, paths  # noqa: E402

FETCHED = [pid for pid in ENTRIES if paths(pid)[2].exists()]


def test_registry_is_consistent():
    for pid, e in ENTRIES.items():
        assert pid == e.pdb_id == pid.lower()
        assert 0.5 < e.d_min < 3.5
        assert (e.twin_law is None) == (e.twin_fraction is None) == (e.r_free_deposited is None)


@pytest.mark.skipif(not FETCHED, reason="no deposited-intensity datasets fetched")
@pytest.mark.parametrize("pdb_id", FETCHED)
def test_mtz_layout(pdb_id):
    e = ENTRIES[pdb_id]
    arrays = {a.info().label_string(): a for a in any_reflection_file(str(paths(pdb_id)[2])).as_miller_arrays()}
    i_obs = arrays["IOBS,SIGIOBS"]
    free = arrays["FreeR_flag"]
    assert i_obs.is_xray_intensity_array()
    assert not i_obs.anomalous_flag()
    assert i_obs.d_min() == pytest.approx(e.d_min, abs=0.02)
    assert i_obs.space_group_info().type().number() == sgtbx.space_group_info(e.space_group).type().number()
    assert (i_obs.sigmas() > 0).all_eq(True)
    assert free.size() == i_obs.size()
    frac = (free.data() == 1).count(True) / free.size()
    assert 0.01 < frac < 0.12
    if e.anomalous:
        assert "I(+),SIGI(+),I(-),SIGI(-)" in arrays


@pytest.mark.slow
@pytest.mark.skipif(not FETCHED, reason="no deposited-intensity datasets fetched")
@pytest.mark.parametrize("pdb_id", FETCHED)
def test_deposited_model_fits(pdb_id):
    pytest.importorskip("mmtbx")
    from examples.datasets.deposited_intensities import check

    r = check(pdb_id)
    e = ENTRIES[pdb_id]
    if e.twin_law:
        # Twinned entries: the deposited law must reproduce the deposited R-free and
        # beat the untwinned fit of the same model.
        assert r["r_free"] < e.r_free_deposited + 0.02
        assert r["r_work"] < r["r_work_untwinned"]
    else:
        assert r["r_work"] < 0.22
        assert r["r_free"] < 0.25
