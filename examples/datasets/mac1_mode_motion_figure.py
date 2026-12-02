"""Figure for mac1_mode_motion: each series term around residues 96-109 (chains A and B) as a projected
density change with the fitted atomic displacements drawn as arrows (exaggerated)."""
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from PIL import Image

MOUT = pathlib.Path(__file__).resolve().parent / "data" / "mac1_ground_state" / "series" / "mode_motion"
L = np.load(MOUT / "local_maps.npz")
J = json.loads((MOUT / "mode_motion.json").read_text())
step = L["step"]
EXAG = 40.0
ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L",
           LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


def sample(m, pts):
    return map_coordinates(m, (pts / step).T, order=1, mode="grid-wrap")


def ca_coords(ch):
    return np.array([next(r["xyz"] for r in J["terms"]["t1"] if r["chain"] == ch and r["resseq"] == rs
                          and r["name"] == "CA") for rs in range(98, 109)])


_ca = {ch: ca_coords(ch) for ch in "AB"}
_U, _, _Vt = np.linalg.svd((_ca["B"] - _ca["B"].mean(0)).T @ (_ca["A"] - _ca["A"].mean(0)))
ROT = {"A": np.eye(3), "B": _U @ np.diag([1, 1, np.sign(np.linalg.det(_U @ _Vt))]) @ _Vt}
CEN = {ch: _ca[ch].mean(0) for ch in "AB"}
_xa = np.array([r["xyz"] for r in J["terms"]["t1"] if r["chain"] == "A"]) - CEN["A"]
FRAME = np.linalg.svd(_xa - _xa.mean(0))[2]          # common view: chain A's principal axes


def to2d(x, ch):
    return ((np.asarray(x) - CEN[ch]) @ ROT[ch]) @ FRAME[:2].T


def vec2d(u, ch):
    return (np.asarray(u) @ ROT[ch]) @ FRAME[:2].T


def projected(m, chain, half=2.5):
    xyz = np.array([r["xyz"] for r in J["terms"]["t1"] if r["chain"] == chain])
    p2 = to2d(xyz, chain)
    lo, hi = p2.min(0) - 3.0, p2.max(0) + 3.0
    gx, gy = np.arange(lo[0], hi[0], 0.2), np.arange(lo[1], hi[1], 0.2)
    dz = ((xyz - CEN[chain]) @ ROT[chain]) @ FRAME[2]
    gz = np.arange(dz.min() - 3, dz.max() + 3.01, 0.3)
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    Q = X[..., None] * FRAME[0] + Y[..., None] * FRAME[1] + Z[..., None] * FRAME[2]
    P = (Q.reshape(-1, 3) @ ROT[chain].T) + CEN[chain]
    near = cKDTree(xyz).query(P)[0] < 2.2
    v = np.where(near, sample(m, P), 0.0).reshape(X.shape)
    wsum = near.reshape(X.shape).sum(2)
    img = np.where(wsum > 0, v.sum(2) / np.maximum(wsum, 1), np.nan)
    return gx, gy, img


BB = ("N", "CA", "C", "O")
RES = range(98, 109)


def residue_shifts(key, chain):
    """Mean backbone displacement per residue (A per sd) and its jackknife SNR."""
    rows = [r for r in J["terms"][key] if r["chain"] == chain and r["name"] in BB and r["resseq"] in RES]
    out = {}
    for rs in RES:
        rr = [r for r in rows if r["resseq"] == rs]
        u = np.mean([r["u"] for r in rr], 0)
        un = np.mean([r["u_noise"] for r in rr], 0)            # (6, 3)
        sd = np.sqrt(np.sum(un**2, 0))
        ca = next(r["xyz"] for r in rr if r["name"] == "CA")
        out[rs] = (np.array(ca), u, float(np.linalg.norm(u) / np.sqrt(np.sum(sd**2) / 3)))
    return out


def superpose_B_on_A():
    ca = {ch: np.array([next(r["xyz"] for r in J["terms"]["t1"] if r["chain"] == ch and r["resseq"] == rs
                             and r["name"] == "CA") for rs in RES]) for ch in "AB"}
    a, b = ca["A"] - ca["A"].mean(0), ca["B"] - ca["B"].mean(0)
    U, _, Vt = np.linalg.svd(b.T @ a)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R  # b @ R ~ a


names = [("t1", "Term 1"), ("t2", "Term 2"), ("t3", "Term 3"), ("loop", "Loop combination")]
R_BA = superpose_B_on_A()
agree = {}
for key, _ in names:
    sa, sb = residue_shifts(key, "A"), residue_shifts(key, "B")
    cos = [float(np.dot(sa[r][1], sb[r][1] @ R_BA) / (np.linalg.norm(sa[r][1]) * np.linalg.norm(sb[r][1]) + 1e-12))
           for r in RES]
    agree[key] = cos
    print(f"{key}: chain A vs B per-residue shift cosine (after superposition) median {np.median(cos):.2f}",
          np.round(cos, 2))
apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(4, 2, figsize=(7.2, 10.4), gridspec_kw={"hspace": 0.18, "wspace": 0.04})
letters = iter("abcdefgh")
EXAG = 150.0
for i, (key, label) in enumerate(names):
    umax = max(np.linalg.norm(v[1]) for ch in "AB" for v in residue_shifts(key, ch).values())
    EXAG = 3.5 / umax                                    # largest residue shift drawn 3.5 A long
    imgs = {ch: projected(L[key], ch) for ch in "AB"}
    vmax = np.nanpercentile(np.abs(np.concatenate([imgs[ch][2].ravel() for ch in "AB"])), 99)
    for j, ch in enumerate("AB"):
        ax = axes[i, j]
        gx, gy, img = imgs[ch]
        im = ax.imshow(img.T, origin="lower", extent=(gx[0], gx[-1], gy[0], gy[-1]), cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, interpolation="bilinear")
        rows = [r for r in J["terms"][key] if r["chain"] == ch]
        xyz = np.array([r["xyz"] for r in rows])
        p2 = to2d(xyz, ch)
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
        for a, b in np.argwhere((d < 1.9) & (d > 0.1)):
            if a < b:
                bb = rows[a]["name"] in BB and rows[b]["name"] in BB
                ax.plot(p2[[a, b], 0], p2[[a, b], 1], color="k" if bb else "0.45", lw=1.5 if bb else 0.5,
                        solid_capstyle="round", zorder=3)
        sh = residue_shifts(key, ch)
        cen2 = p2.mean(0)
        for rs, (ca, u, snr) in sh.items():
            q = to2d(ca, ch)
            v = vec2d(u, ch) * EXAG
            col = "#1a7f37" if snr > 3 else "0.6"
            ax.annotate("", xy=q + v, xytext=q, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8,
                                                                 mutation_scale=8), zorder=5)
            if rs not in (98, 101, 104, 107):
                continue
            out_dir = (q - cen2) / (np.linalg.norm(q - cen2) + 1e-9)
            rname = next(r["resname"] for r in rows if r["resseq"] == rs)
            ax.annotate(f"{ONE.get(rname, '?')}{rs}", q, xytext=tuple(out_dir * 11), textcoords="offset points",
                        fontsize=7, color="0.1", ha="center", va="center", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
        x0, y0 = gx[0] + 0.8, gy[0] + 0.8
        ax.annotate("", xy=(x0 + 0.01 * EXAG, y0), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color="#1a7f37", lw=1.8, mutation_scale=8))
        ax.text(x0 + 0.01 * EXAG + 0.4, y0, "0.01 Å", fontsize=7, va="center")
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"   {label} · chain {ch}", fontsize=8)
        panel_letter(ax, next(letters), dx=-0.02, dy=1.01)
    cb = fig.colorbar(im, ax=axes[i, :], fraction=0.025, pad=0.01)
    cb.set_label("density change\nper sd", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    cb.locator = matplotlib.ticker.MaxNLocator(3)
    cb.update_ticks()
out = MOUT / "modes_96_109.png"
fig.savefig(out)
found = render_check(fig, final_width_in=7.2, min_pt=7)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open(out).info.get("dpi", (0,))[0], 1) or 400
print(f"layout check: {round(Image.open(out).size[0] / saved_dpi, 2)} in wide (target 7.2 in);",
      f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
scratch = pathlib.Path("/tmp/figcheck"); scratch.mkdir(exist_ok=True)
for stale in scratch.glob("*.png"):
    stale.unlink()
im_ = Image.open(out); w = 720
im_.resize((w, round(im_.height * w / im_.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open(out).crop(box).save(scratch / f"crop_{letter}.png")
print(out)
