"""SARS-CoV-2 NSP3 macrodomain (Mac1), P4_3: DMSO-only control soaks from the Fraser lab.

The PanDDA deposits on Zenodo share a set of datasets that are never hits: UCSF-P0067 to
P0103 in all three zip deposits (10981836, 6974665, 7231822), and P0107-P0113 in the two
later ones. The FrankenROCS README names UCSF-P0075 as "a crystal soaked in 10% DMSO" used
as the starting model, and that deposit carries a DMSO-background event map, so these are
read as the DMSO-only controls (inference from the deposits; the papers' SI tables would
confirm it).

Only the needed members are read from the remote zip (HTTP range requests on the central
directory and on each member), so nothing like the 11.5 GB archive is downloaded:

    {dset}_original.mtz          scaled and merged intensities (IMEAN, SIGIMEAN, FreeR_flag)
    {dset}_dimple_refined.mtz    Dimple output (map coefficients, prior to ligand modelling)
    {dset}_dimple_refined.pdb    Dimple model

plus the reference model UCSF-P0110_phenix_refined_dimple-input.pdb (Dimple input for all).
Data: Gahbauer et al. 2022, Zenodo 10.5281/zenodo.6974665, CC BY 4.0.

    python -m examples.datasets.mac1_dmso            # fetch and summarise
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

RECORD = "6974665"
ARCHIVE = "mac1_pandda.zip"
DEFAULT_DIR = Path(__file__).resolve().parent / "data" / "mac1_dmso"
SHARED_RANGE = (67, 113)


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests."""

    def __init__(self, url: str):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.url = r.geturl()
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def open_archive() -> zipfile.ZipFile:
    url = f"https://zenodo.org/records/{RECORD}/files/{ARCHIVE}?download=1"
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 20))


def control_ids(z: zipfile.ZipFile) -> list[str]:
    """Datasets in the shared ID range with no PanDDA event map (no hit)."""
    import re

    by: dict[str, list[str]] = {}
    for n in z.namelist():
        m = re.match(r"(UCSF-P(\d+))/([^/]+)$", n)
        if m and SHARED_RANGE[0] <= int(m.group(2)) <= SHARED_RANGE[1]:
            by.setdefault(m.group(1), []).append(m.group(3))
    return sorted(k for k, files in by.items() if not any("event" in f for f in files))


def fetch(out: Path = DEFAULT_DIR) -> list[str]:
    z = open_archive()
    ids = control_ids(z)
    names = set(z.namelist())
    out.mkdir(parents=True, exist_ok=True)
    ref = "UCSF-P0110/UCSF-P0110_phenix_refined_dimple-input.pdb"
    for member in [ref] + [f"{d}/{d}{s}" for d in ids for s in ("_original.mtz", "_dimple_refined.mtz",
                                                                   "_dimple_refined.pdb")]:
        dest = out / member
        if member not in names:
            print(f"  missing in archive: {member}")
            continue
        if dest.exists() and dest.stat().st_size == z.getinfo(member).file_size:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(z.read(member))
    (out / "controls.json").write_text(json.dumps({"record": RECORD, "archive": ARCHIVE, "ids": ids}, indent=1) + "\n")
    return ids


def summarise(out: Path = DEFAULT_DIR) -> list[dict]:
    import iotbx.mtz
    import numpy as np

    ids = json.loads((out / "controls.json").read_text())["ids"]
    rows = []
    for d in ids:
        m = iotbx.mtz.object(str(out / d / f"{d}_original.mtz"))
        ma = {a.info().label_string(): a for a in m.as_miller_arrays()}
        i_arr = next(a for k, a in ma.items() if k.startswith("IMEAN"))
        I, s = np.asarray(i_arr.data()), np.asarray(i_arr.sigmas())
        dsp = np.asarray(i_arr.d_spacings().data())
        outer = dsp <= np.quantile(dsp, 0.05)
        cell = i_arr.unit_cell().parameters()
        rows.append({"id": d, "d_min": round(float(dsp.min()), 3), "n_refl": int(I.size),
                     "completeness": round(float(i_arr.completeness()), 3),
                     "i_sig": round(float(np.mean(I / s)), 2), "i_sig_outer": round(float(np.mean(I[outer] / s[outer])), 2),
                     "neg_frac_outer": round(float(np.mean(I[outer] < 0)), 3),
                     "cell": [round(x, 3) for x in cell], "space_group": str(i_arr.space_group_info())})
    (out / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fetch the Mac1 DMSO-only control soaks (Zenodo 6974665)")
    p.add_argument("--out", default=str(DEFAULT_DIR))
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args(argv)
    out = Path(args.out)
    if not args.summary_only:
        ids = fetch(out)
        print(f"{len(ids)} control datasets fetched into {out}")
    rows = summarise(out)
    import numpy as np

    cells = np.array([r["cell"] for r in rows])
    ref = np.median(cells, axis=0)
    for r in rows:
        dev = 100 * np.max(np.abs(np.array(r["cell"][:3]) - ref[:3]) / ref[:3])
        print(f"{r['id']}  {r['space_group']:<5} d_min {r['d_min']:.2f}  n {r['n_refl']:6d}  compl {r['completeness']:.3f}  "
              f"<I/s> {r['i_sig']:6.1f}  outer {r['i_sig_outer']:5.2f}  neg(outer) {r['neg_frac_outer']:.3f}  "
              f"cell {r['cell'][0]:.2f} {r['cell'][2]:.2f}  dev {dev:.2f}%")
    print(f"median cell {ref[0]:.3f} {ref[2]:.3f}; max edge deviation "
          f"{100 * np.max(np.abs(cells[:, :3] - ref[:3]) / ref[:3]):.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
