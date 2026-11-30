"""Curated PDB entries whose deposited structure factors carry *intensities*.

Most PDB reflection files hold amplitudes only (``_refln.F_meas_au``). The
entries below were checked to carry populated ``_refln.intensity_meas`` (and,
where noted, ``pdbx_I_plus`` / ``pdbx_I_minus``), so they can exercise the
intensity targets on real data rather than on synthetic sets.

Files are fetched from RCSB on demand and are not committed. Each entry is
written to ``examples/datasets/data/<id>/`` as

* ``<id>.pdb``      deposited model (``<id>.cif`` for mmCIF-only entries)
* ``<id>-sf.cif``   deposited reflections
* ``<id>.mtz``      ``IOBS/SIGIOBS`` (mean), optional ``I(+)/SIGI(+)/I(-)/SIGI(-)``,
                    and ``FreeR_flag`` (1 = test set)

``IOBS`` is the first intensity column, so ``from_files(pdb, mtz)`` picks it up
without an explicit label.

Usage::

    python -m examples.datasets.deposited_intensities --list
    python -m examples.datasets.deposited_intensities 3ks3 4i8h
    python -m examples.datasets.deposited_intensities --all --check

or from Python::

    from examples.datasets.deposited_intensities import fetch
    pdb_path, mtz_path = fetch("3ks3")
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

DATA_DIR = Path(__file__).resolve().parent / "data"
RCSB = "https://files.rcsb.org/download"


@dataclass(frozen=True)
class Entry:
    pdb_id: str
    protein: str
    d_min: float
    space_group: str
    anomalous: bool = False
    deposited_free: bool = True
    note: str = ""
    # Deposited twin annotation (_pdbx_reflns_twin): law in cctbx hkl notation and the
    # fraction of the twin-related domain. None for untwinned entries.
    twin_law: Optional[str] = None
    twin_fraction: Optional[float] = None
    r_free_deposited: Optional[float] = None


# Verified 2026-11-28 against the RCSB sf-cif files: intensity columns are
# populated for every reflection listed.
ENTRIES: dict[str, Entry] = {
    e.pdb_id: e
    for e in [
        # Human carbonic anhydrase II, P2_1, one molecule per ASU, Zn site.
        Entry("3ks3", "carbonic anhydrase II (apo)", 0.90, "P 1 21 1", note="atomic resolution, ~165k reflections"),
        Entry("3d92", "carbonic anhydrase II + CO2", 1.10, "P 1 21 1", note="substrate CO2 bound at the Zn site"),
        Entry("3hs4", "carbonic anhydrase II + acetazolamide", 1.10, "P 1 21 1", note="sulfonamide ligand"),
        Entry("5eh5", "carbonic anhydrase II + ligand", 1.21, "P 1 21 1"),
        Entry("4hew", "carbonic anhydrase II", 1.70, "P 1 21 1", note="moderate resolution; also deposits F"),
        # Other well-behaved standards, varied space groups.
        Entry("4i8h", "bovine trypsin", 0.75, "P 21 21 21", note="~254k reflections"),
        Entry("1rqw", "thaumatin I", 1.05, "P 41 21 2"),
        Entry("5kxv", "proteinase K", 0.98, "P 43 21 2", note="also deposits F"),
        Entry("1a6m", "oxy-myoglobin", 1.00, "P 1 21 1", deposited_free=False, note="no test set deposited; flags generated"),
        # Anomalous intensities deposited as I(+)/I(-).
        Entry("6ekx", "aromatic peroxygenase", 1.13, "P 1 21 1", anomalous=True, note="heme Fe; full I(+)/I(-)"),
        Entry("5yrk", "PPL3-b lectin", 1.35, "P 21 21 21", anomalous=True, note="full I(+)/I(-)"),
        # Weak data: room-temperature SFX at the European XFEL, outer shell <I/sigma> 0.75.
        Entry("9rrl", "hen egg-white lysozyme (EuXFEL SFX)", 1.70, "P 43 21 2", note="weak outer shells"),
        # Weak-data serial screen (generous cutoffs)
        Entry("7bhk", "HEWL, drop-on-drop SFX at SACLA, 308 K", 1.45, "P 43 21 2", note="outer <I/sig> ~0.7, 33% negative"),
        Entry("6pry", "PixJ, LCLS SFX, room temperature", 1.50, "P 21 21 21", note="outer <I/sig> ~0.25; VRB, 105 altloc residues"),
        Entry("9sig", "RNR R2a Y122F oxidised, LCLS, room temperature", 1.90, "P 21 21 21", note="conventional cutoff; diiron"),
        Entry("2g38", "anisotropic entry, wavelength 1 of 3 (F block gives the free set)", 2.20, "P 2 2 21",
              note="sf-cif filtered to wavelength_id 1 before conversion; isotropic arm only"),
        # Point groups below the lattice symmetry (merohedral twinning possible), not refined as
        # twinned: hosts for synthetic twinning tests.
        Entry("6ql8", "protein + ligand J5N (synthetic twin host)", 1.80, "P 43", note="twin law k,h,-l"),
        Entry("3r04", "protein + ligand UNQ (synthetic twin host)", 1.70, "P 65", note="twin law h,-h-k,-l"),
    ]
}

# Deposited as twinned (_pdbx_reflns_twin populated) with measured intensities.
# Found 2026-11-29 by scanning 6,000 random 8xxx/9xxx entries with structure
# factors: 26 carried a twin annotation, 12 of those deposited intensities; the
# 9meq peptide framework (b = 9.8 A) is left out. Laws and fractions as deposited.
TWINNED: dict[str, Entry] = {
    e.pdb_id: e
    for e in [
        # Perfect or near-perfect twins.
        Entry("8jcs", "procerain-B (cysteine protease)", 1.25, "P 1 21 1", anomalous=True,
              twin_law="h,-k,-l", twin_fraction=0.50, r_free_deposited=0.214, note="pseudo-merohedral, beta 90.02"),
        Entry("9y12", "N-acetyltransferase domain protein (Bacteroides)", 2.41, "P 31", anomalous=True,
              twin_law="k,h,-l", twin_fraction=0.50, r_free_deposited=0.224, note="I(+)/I(-) only"),
        Entry("9oer", "HalA halogenase, Fe(II)/Cl intermediate", 1.72, "R 3 :H",
              twin_law="h,-h-k,-l", twin_fraction=0.46, r_free_deposited=0.201, note="mmCIF-only model"),
        # Intermediate fractions.
        Entry("9h4r", "antibody IE-3 VH/VL + ZP-N1", 1.53, "P 21 21 21",
              twin_law="k,h,-l", twin_fraction=0.30, r_free_deposited=0.233, note="pseudo-merohedral, a~b~c"),
        Entry("8ak5", "human Sirt6 + ADP-ribose + fragment", 2.12, "P 63",
              twin_law="-k,-h,-l", twin_fraction=0.298, r_free_deposited=0.222),
        Entry("8e2q", "TadA deaminase variant + ssDNA", 2.34, "P 31 2 1",
              twin_law="-h,-k,l", twin_fraction=0.28, r_free_deposited=0.205),
        Entry("9md7", "Hip1 + covalent inhibitor", 2.72, "P 31 2 1",
              twin_law="-h,-k,l", twin_fraction=0.21, r_free_deposited=0.259, note="mmCIF-only model"),
        Entry("8qkr", "PfRH5 + antibody", 3.23, "P 1", anomalous=True,
              twin_law="-h,k-l,-l", twin_fraction=0.209, r_free_deposited=0.327, note="pseudo-merohedral triclinic; low resolution"),
        # Small fractions.
        Entry("9i80", "LecA + glycomimetic", 1.95, "P 41", anomalous=True,
              twin_law="-k,-h,-l", twin_fraction=0.133, r_free_deposited=0.203, note="mmCIF-only model; raw images on Zenodo"),
        Entry("8ayj", "D-amino acid aminotransferase", 1.75, "P 1 21 1", anomalous=True,
              twin_law="-h,-k,l", twin_fraction=0.131, r_free_deposited=0.239),
        Entry("9qi4", "human PMS2 N-terminal domain + AMP-PNP", 2.19, "P 21 21 21", anomalous=True,
              twin_law="-k,-h,-l", twin_fraction=0.105, r_free_deposited=0.246),
    ]
}
ENTRIES.update(TWINNED)


def _download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "phridge/0.1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        f.write(resp.read())
    tmp.rename(dest)
    return dest


def paths(pdb_id: str) -> tuple[Path, Path, Path]:
    """Model, reflection and MTZ paths. The model is ``<id>.pdb``, or ``<id>.cif``
    for mmCIF-only entries once fetched."""
    pdb_id = pdb_id.lower()
    d = DATA_DIR / pdb_id
    model = d / f"{pdb_id}.pdb"
    if not model.exists() and (d / f"{pdb_id}.cif").exists():
        model = d / f"{pdb_id}.cif"
    return model, d / f"{pdb_id}-sf.cif", d / f"{pdb_id}.mtz"


def _free_flags(arrays, i_mean, seed: int):
    """Test-set flags on the indices of ``i_mean`` (True = free).

    Preference: ``_refln.status == 'f'``, then ``_refln.pdbx_r_free_flag``
    (minority value taken as free), then fresh 5% flags with a fixed seed.
    """
    from cctbx.array_family import flex

    def on_i(arr):
        # Flags may be stored per Bijvoet mate; Friedel mates share a flag.
        if arr.anomalous_flag():
            arr = arr.as_non_anomalous_array().map_to_asu()
            seen, keep = set(), flex.bool(arr.size(), False)
            for k, h in enumerate(arr.indices()):
                if h not in seen:
                    seen.add(h)
                    keep[k] = True
            arr = arr.select(keep)
        arr = arr.map_to_asu()
        m = i_mean.match_indices(arr)
        return arr.select(m.pairs().column(1)), m

    for a in arrays:
        labels = a.info().labels if a.info() else []
        if any(l.endswith(".status") for l in labels) and a.is_string_array():
            d = a.data()
            if (d == "f").count(True) > 0:
                sel, m = on_i(a.customized_copy(data=(d == "f")))
                if m.pairs().size() == i_mean.size():
                    return i_mean.customized_copy(data=sel.data(), sigmas=None), "status"
    for a in arrays:
        labels = a.info().labels if a.info() else []
        if any(l.endswith("pdbx_r_free_flag") for l in labels) and a.is_integer_array():
            d = a.data()
            values = sorted(set(d))
            if len(values) >= 2:
                counts = {v: (d == v).count(True) for v in values}
                free_v = min(counts, key=counts.get)
                sel, m = on_i(a.customized_copy(data=(d == free_v)))
                if m.pairs().size() == i_mean.size():
                    return i_mean.customized_copy(data=sel.data(), sigmas=None), "pdbx_r_free_flag"
    flex.set_random_seed(seed)
    return i_mean.generate_r_free_flags(fraction=0.05, max_free=None), "generated"


def build_mtz(sf_cif: Path, mtz_path: Path, seed: int = 0) -> dict:
    """Convert a deposited sf-cif into the MTZ layout used by the examples."""
    from iotbx.reflection_file_reader import any_reflection_file

    arrays = any_reflection_file(str(sf_cif)).as_miller_arrays()
    mean = [a for a in arrays if a.is_xray_intensity_array() and not a.anomalous_flag()
            and any(l.endswith("intensity_meas") for l in a.info().labels)]
    anom = [a for a in arrays if a.is_xray_intensity_array() and a.anomalous_flag()]
    if not mean and not anom:
        raise ValueError(f"no intensity columns in {sf_cif}")

    i_anom = None
    if anom:
        i_anom = anom[0].map_to_asu().remove_systematic_absences()
        i_anom.set_observation_type_xray_intensity()
        i_anom = i_anom.select(i_anom.sigmas() > 0)
        if not i_anom.is_unique_set_under_symmetry():
            i_anom = i_anom.merge_equivalents().array()
    if mean:
        i_mean = mean[0].map_to_asu().remove_systematic_absences()
        i_mean = i_mean.select(i_mean.sigmas() > 0)
    else:
        i_mean = i_anom.average_bijvoet_mates()
    i_mean.set_observation_type_xray_intensity()

    free, free_source = _free_flags(arrays, i_mean, seed)

    ds = i_mean.as_mtz_dataset(column_root_label="IOBS")
    if i_anom is not None:
        ds.add_miller_array(i_anom, column_root_label="I")
    ds.add_miller_array(free.customized_copy(data=free.data().as_int()), column_root_label="FreeR_flag")
    mtz_path.parent.mkdir(parents=True, exist_ok=True)
    ds.mtz_object().write(str(mtz_path))

    return {
        "n_iobs": int(i_mean.size()),
        "n_free": int(free.data().count(True)),
        "free_source": free_source,
        "n_anomalous": int(i_anom.size()) if i_anom is not None else 0,
        "d_min": round(float(i_mean.d_min()), 3),
        "space_group": str(i_mean.space_group_info()),
        "n_negative_i": int((i_mean.data() < 0).count(True)),
        "n_absent_removed": int(mean[0].size() - mean[0].remove_systematic_absences().size()) if mean else 0,
    }


def fetch(pdb_id: str, force: bool = False) -> tuple[Path, Path]:
    """Download model + reflections for ``pdb_id`` and write the MTZ."""
    pdb_id = pdb_id.lower()
    pdb_path, cif_path, mtz_path = paths(pdb_id)
    if force:
        for p in (pdb_path, cif_path, mtz_path):
            p.unlink(missing_ok=True)
    try:
        _download(f"{RCSB}/{pdb_id}.pdb", pdb_path)
    except urllib.error.HTTPError as err:
        # Entries too large or with ligand codes too long for PDB format are
        # distributed as mmCIF only; iotbx.pdb.input reads either.
        if err.code != 404:
            raise
        pdb_path = _download(f"{RCSB}/{pdb_id}.cif", pdb_path.with_suffix(".cif"))
    _download(f"{RCSB}/{pdb_id}-sf.cif", cif_path)
    if not mtz_path.exists() or mtz_path.stat().st_size == 0:
        info = build_mtz(cif_path, mtz_path)
        (mtz_path.parent / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    return pdb_path, mtz_path


def check(pdb_id: str) -> dict:
    """R-work / R-free of the deposited model against the converted data.

    Uses mmtbx f_model with bulk solvent and anisotropic scaling; intensities
    are converted to amplitudes (French-Wilson) only for this check. Values
    close to the deposited R factors confirm the model/data pairing and the
    free-set transfer. Twinned entries are checked with their deposited twin law
    (twin fraction refined) and also without it.
    """
    import iotbx.pdb
    import mmtbx.f_model
    import mmtbx.utils  # noqa: F401  (needed by f_model twin_law)
    from cctbx import french_wilson
    from iotbx.reflection_file_reader import any_reflection_file
    from libtbx.utils import null_out

    pdb_path, _, mtz_path = paths(pdb_id)
    arrays = {a.info().label_string(): a for a in any_reflection_file(str(mtz_path)).as_miller_arrays()}
    i_obs = arrays["IOBS,SIGIOBS"]
    free = arrays["FreeR_flag"]
    xrs = iotbx.pdb.input(file_name=str(pdb_path)).xray_structure_simple(
        crystal_symmetry=i_obs.crystal_symmetry())
    f_obs = french_wilson.french_wilson_scale(miller_array=i_obs, log=null_out())
    f_obs, free = f_obs.common_sets(free)
    flags = free.customized_copy(data=free.data() == 1)
    fmodel = mmtbx.f_model.manager(f_obs=f_obs, r_free_flags=flags, xray_structure=xrs)
    fmodel.update_all_scales(log=null_out())
    out = {"r_work": round(fmodel.r_work(), 4), "r_free": round(fmodel.r_free(), 4)}
    entry = ENTRIES.get(pdb_id.lower())
    if entry is not None and entry.twin_law:
        tw = mmtbx.f_model.manager(f_obs=f_obs, r_free_flags=flags, xray_structure=xrs,
                                   twin_law=entry.twin_law)
        tw.update_all_scales(log=null_out())
        out.update({"r_work_untwinned": out["r_work"], "r_free_untwinned": out["r_free"],
                    "r_work": round(tw.r_work(), 4), "r_free": round(tw.r_free(), 4),
                    "twin_fraction_refined": round(float(tw.twin_fraction), 3)})
    return out


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("ids", nargs="*", help="PDB ids (default: none; see --all)")
    p.add_argument("--all", action="store_true", help="fetch every curated entry")
    p.add_argument("--twinned", action="store_true", help="fetch the deposited-twinned entries")
    p.add_argument("--list", action="store_true", help="list curated entries and exit")
    p.add_argument("--force", action="store_true", help="re-download and rebuild")
    p.add_argument("--check", action="store_true", help="report R-work/R-free of the deposited model")
    args = p.parse_args(argv)

    if args.list or not (args.ids or args.all or args.twinned):
        for e in ENTRIES.values():
            flags = ("anom " if e.anomalous else "") + ("" if e.deposited_free else "no-free ")
            if e.twin_law:
                flags += f"twin {e.twin_law} {e.twin_fraction:.2f} "
            print(f"{e.pdb_id}  {e.d_min:5.2f} A  {e.space_group:<11} {flags:<28} {e.protein}  {e.note}")
        return 0

    ids = list(ENTRIES) if args.all else list(TWINNED) if args.twinned else [i.lower() for i in args.ids]
    for pdb_id in ids:
        fetch(pdb_id, force=args.force)
        info = json.loads((paths(pdb_id)[2].parent / "summary.json").read_text())
        if args.check:
            info.update(check(pdb_id))
        print(pdb_id, json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
