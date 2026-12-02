"""2D figure of the coupled 99-101 / Ile131-loop motion: the two extreme states (+-2 sd, exaggerated) drawn
from the view that shows the motion best, and the torsion changes per sd that carry it.

    python examples/datasets/mac1_motion_2d_figure.py <data.json with torsion_model>
"""
import glob as _glob, os, pathlib, sys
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
from matplotlib.lines import Line2D
from PIL import Image

D = json.loads(open(sys.argv[1]).read())
OUTDIR = pathlib.Path(__file__).resolve().parent / "data" / "mac1_ground_state" / "series" / "mode_motion"
atoms = D["atoms"]
TM = D["torsion_model"]
EX = "50"
F = np.array(TM["frames"][EX])                       # (24, n, 3)
plus, minus = F[6], F[18]                           # sin = +1 and -1: +2 sd and -2 sd
X0 = np.array([a["xyz"] for a in atoms])
show = np.array([(97 <= a["resseq"] <= 103) or (129 <= a["resseq"] <= 133) for a in atoms])
U = plus - minus

# view: keep the spread of the atoms and of their motion in the picture plane
P = X0[show] - X0[show].mean(0)
C = P.T @ P / np.trace(P.T @ P) + 2 * (U[show].T @ U[show]) / np.trace(U[show].T @ U[show])
w, V = np.linalg.eigh(C)
e1, e2, e3 = V[:, 2], V[:, 1], V[:, 0]
c0 = X0[show].mean(0)
proj = lambda Y: np.stack([(Y - c0) @ e1, (Y - c0) @ e2], -1)
depth = lambda Y: (Y - c0) @ e3

dd = np.linalg.norm(X0[:, None] - X0[None], axis=2)
bonds = [(i, j) for i, j in np.argwhere((dd < 1.9) & (dd > 0.1)) if i < j and show[i] and show[j]]
BB = ("N", "CA", "C", "O")
C_MINUS, C_PLUS = "#2c6fbb", "#d9822b"
ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", GLN="Q", GLU="E", GLY="G", ILE="I", LEU="L", LYS="K", PHE="F",
           PRO="P", SER="S", THR="T", VAL="V")

apply_figure_style(sizes=(9, 8, 7))
fig = plt.figure(figsize=(7.2, 4.4))
gsp = fig.add_gridspec(1, 2, width_ratios=[1.7, 1], wspace=0.3)
ax = fig.add_subplot(gsp[0])
dmin, dmax = depth(X0[show]).min(), depth(X0[show]).max()
order = sorted(bonds, key=lambda b: depth(X0[list(b)]).mean())
p_ref = proj(X0)
for i, j in order:
    ax.plot(p_ref[[i, j], 0], p_ref[[i, j], 1], color="0.82", lw=3.2 if (atoms[i]["name"] in BB and atoms[j]["name"] in BB) else 1.4,
            solid_capstyle="round", zorder=1)
for state, col in ((minus, C_MINUS), (plus, C_PLUS)):
    p2 = proj(state)
    for i, j in order:
        bb = atoms[i]["name"] in BB and atoms[j]["name"] in BB
        loop = 129 <= atoms[i]["resseq"] <= 133
        z = (depth(X0[[i, j]]).mean() - dmin) / (dmax - dmin)       # 0 far .. 1 near
        ax.plot(p2[[i, j], 0], p2[[i, j], 1], color=col, lw=(2.4 if bb else 1.1) * (0.7 + 0.5 * z),
                alpha=0.45 + 0.5 * z, solid_capstyle="round", ls="-" if not loop else (0, (4, 1.2)), zorder=2 + z)
p0 = proj(X0)
for h in D["hbonds"]:
    f = lambda s: next(k for k, a in enumerate(atoms) if a["resname"] + str(a["resseq"]) == s.split(":")[0]
                       and a["name"] == s.split(":")[1])
    i, j = f(h["a"]), f(h["b"])
    ax.plot(p0[[i, j], 0], p0[[i, j], 1], color="0.35", lw=0.9, ls=(0, (1.2, 1.5)), zorder=1)
for k, a in enumerate(atoms):
    if a["name"] == "CA" and show[k]:
        if a["resseq"] not in (98, 100, 102, 130, 132):
            continue
        off = (6, 6)
        ax.annotate(f"{ONE.get(a['resname'], '?')}{a['resseq']}", p0[k], xytext=off, textcoords="offset points",
                    fontsize=7, color="0.15", zorder=6)
ax.set_aspect("equal")
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.margins(0.08)
ax.set_title("Loops 97–103 and 129–133 move as one unit")
ax.legend(handles=[Line2D([], [], color=C_MINUS, lw=2.4, label="−2 sd"), Line2D([], [], color=C_PLUS, lw=2.4, label="+2 sd"),
                   Line2D([], [], color="0.82", lw=3.2, label="model"),
                   Line2D([], [], color="0.3", lw=2.0, label="97–103"),
                   Line2D([], [], color="0.3", lw=2.0, ls=(0, (4, 1.2)), label="129–133"),
                   Line2D([], [], color="0.35", lw=0.9, ls=(0, (1.2, 1.5)), label="H-bond")],
          loc="lower left", fontsize=7, ncol=3, bbox_to_anchor=(0.0, -0.16), handlelength=2.2)
ax.text(1.0, -0.02, f"shifts ×{EX}", transform=ax.transAxes, ha="right", va="top", fontsize=7, color="0.35")
panel_letter(ax, "a", dx=-0.06, dy=1.04)

ax2 = fig.add_subplot(gsp[1])
rows = []
for seg, rep in TM["segments"].items():
    for k, v in rep["torsions_deg_per_sd"].items():
        rows.append((k, v, seg))
rows = sorted(rows, key=lambda r: -abs(r[1]))[:10][::-1]
lab = []
for k, v, seg in rows:
    import re
    kind, num = re.match(r"^(phi|psi|chi1|chi2)(\d+)$", k).groups()
    resn = next(a["resname"] for a in atoms if a["resseq"] == int(num))
    lab.append({"phi": "φ", "psi": "ψ", "chi1": "χ1", "chi2": "χ2"}[kind] + " " + ONE.get(resn, "?") + num)
y = np.arange(len(rows))
cols = ["#7b4fa8" if r[2] == "128-133" else "0.25" for r in rows]
ax2.hlines(y, 0, [r[1] for r in rows], color=cols, lw=1.6)
ax2.plot([r[1] for r in rows], y, "o", ms=4.5, color=None, mfc="white", mec="none")
for yi, r, c in zip(y, rows, cols):
    ax2.plot(r[1], yi, "o", ms=4.5, color=c)
ax2.axvline(0, color="0.6", lw=0.8)
ax2.set_yticks(y, lab)
ax2.set_xlabel("torsion change per sd (°)")
ax2.set_title("A crank at Val100–Asn101", pad=14)
ax2.margins(x=0.12, y=0.04)
panel_letter(ax2, "b", dx=-0.28)
ax2.text(1.0, 1.0, "grey 96–104 · purple 128–133", transform=ax2.transAxes, ha="right", va="bottom", fontsize=7,
         color="0.3")

out = OUTDIR / "loop_motion_2d.png"
fig.savefig(out)
found = render_check(fig, final_width_in=7.2, min_pt=7)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open(out).info.get("dpi", (0,))[0], 1) or 400
print(f"layout check: {round(Image.open(out).size[0] / saved_dpi, 2)} in wide (target 7.2 in);",
      f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
scratch = pathlib.Path("/tmp/figcheck"); scratch.mkdir(exist_ok=True)
for stale in scratch.glob("*.png"):
    stale.unlink()
im = Image.open(out); wpx = 720
im.resize((wpx, round(im.height * wpx / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open(out).crop(box).save(scratch / f"crop_{letter}.png")
print(out)
