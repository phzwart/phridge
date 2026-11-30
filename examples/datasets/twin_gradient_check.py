"""End-to-end check of the twinned target gradient: F_model at unmeasured mates and atoms.

On a host entry the measured set is extended with its unmeasured twin mates, whose F_model
comes from the structure-factor engine. The twinned target (complete pairs, incomplete
pairs, singles; twin-consistent free set) is differentiated to atomic coordinates through
the engine and compared with central differences of the target in Cartesian coordinates
(bulk-solvent mask held fixed). The engine computes in single precision and is not
bit-reproducible, so the finite differences use double-precision cctbx direct summation for
the change in F_calc from the reference structure; the analytic gradient is the engine's.
The intensities are the deposited ones read as if twinned
at fraction alpha, which is enough for a gradient check.

    python -m examples.datasets.twin_gradient_check 6ql8 --alpha 0.2
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import xray  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.model  # noqa: F401

import argparse
import sys

import numpy as np

from examples.datasets.deposited_intensities import fetch
from examples.datasets.twin_screen import HOSTS


def main(argv: list[str] | None = None) -> int:
    from cctbx.array_family import flex

    from phridge.client.intensity.cli import from_files
    from phridge.contrib.intensity_ll import twin
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    p = argparse.ArgumentParser()
    p.add_argument("pdb_id", nargs="?", default="6ql8")
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--atoms", type=int, default=4)
    p.add_argument("--step", type=float, default=2e-3)
    args = p.parse_args(argv)

    pdb, mtz = fetch(args.pdb_id)
    m = from_files(str(pdb), str(mtz), target="intensity", device="cpu", use_bulk_solvent=True)
    m.estimate_sigma_a()
    io = m.i_obs
    ext, mate, n = twin.extend_with_mates(io, HOSTS[args.pdb_id]["law"])
    arr = ext.array(data=flex.double(ext.size(), 0.0))
    F = m.f_model_on(ext)
    fmeas = np.asarray(m.f_model.data(), np.complex128)
    print(f"{args.pdb_id}: {n} measured, {ext.size() - n} unmeasured mates appended; "
          f"F_model_on reproduces the measured set to {np.abs(F[:n] - fmeas).max() / np.abs(fmeas).max():.2e} (rel)")

    eps = np.asarray(arr.epsilons().data().as_double(), np.float64)
    s2 = np.asarray(arr.d_star_sq().data(), np.float64)
    sw_meas = np.asarray(m.mean_i_per_refl, np.float64)
    sw = np.interp(s2, np.sort(s2[:n]), sw_meas[np.argsort(s2[:n])])
    sw[:n] = sw_meas
    scale = eps * sw
    cen = np.asarray(arr.centric_flags().data(), bool)
    I = np.asarray(io.data(), np.float64)
    sI = np.asarray(io.sigmas(), np.float64)
    td = twin.from_observations(I / scale[:n], sI / scale[:n], scale, mate, args.alpha, n_meas=n)
    shell = equal_count_shells(s2, 10)
    sa = twin.fit_sigma_a(td, np.abs(F) / np.sqrt(scale), cen, shell, 10, twin.TwinQuadrature(n_theta=32, n_u=24))[shell]
    r_free = np.zeros(ext.size(), bool)
    r_free[:n] = np.asarray(m.r_free_flags.data(), bool)
    print(f"units: {td.meta}")

    def fc_direct(xrs) -> np.ndarray:
        return np.asarray(arr.structure_factors_from_scatterers(xrs, algorithm="direct").f_calc().data(),
                          np.complex128)

    fc0 = fc_direct(m.xray_structure)

    def target(xrs) -> float:
        # change in F_calc from the reference, double precision; mask and scale fixed
        return twin.twin_target(td, F + m.k_total * (fc_direct(xrs) - fc0), scale, sa, cen, r_free).value

    t = twin.twin_target(td, F, scale, sa, cen, r_free)
    print(f"target work {t.value:.6f}  free {t.value_free:.6f}  (n_obs work {t.n_obs_work}, free {t.n_obs_free}); "
          f"|grad| at unmeasured mates / measured: "
          f"{np.abs(t.d_target_d_f_model[n:]).mean() / np.abs(t.d_target_d_f_model[:n]).mean():.3f}")
    g = m.gradients_on(ext, t.d_target_d_f_model)
    gc = np.asarray(g.d_target_d_site_cart())
    xrs = m.xray_structure
    sites = np.asarray(xrs.sites_cart())
    rng = np.random.default_rng(0)
    worst = 0.0
    for a in rng.choice(sites.shape[0], args.atoms, replace=False):
        for ax in range(3):
            vals = []
            for sgn in (1, -1):
                sc = sites.copy()
                sc[a, ax] += sgn * args.step
                x2 = xrs.deep_copy_scatterers()
                x2.set_sites_cart(flex.vec3_double(sc))
                vals.append(target(x2))
            fd = (vals[0] - vals[1]) / (2 * args.step)
            rel = abs(fd - gc[a, ax]) / max(abs(fd), abs(gc[a, ax]), 1e-12)
            worst = max(worst, rel)
            print(f"  atom {a:5d} axis {'xyz'[ax]}  analytic {gc[a, ax]: .6e}  finite diff {fd: .6e}  rel {rel:.1e}")
    print(f"worst relative error {worst:.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
