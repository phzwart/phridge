"""Figure for mac1_wobble_views: per-residue wobble vs series spread, region rms, null wobble coefficients."""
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
from PIL import Image

VOUT = pathlib.Path(__file__).resolve().parent / "data" / "mac1_ground_state" / "series" / "wobble_views"
d = json.loads((VOUT / "wobble_residues.json").read_text())
res = d["residues"]
C_SER, C_WOB = "#1f4e79", "#d9822b"
apply_figure_style(sizes=(9, 8, 7))
fig = plt.figure(figsize=(7.2, 6.2))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.15], hspace=0.62, wspace=0.32)
axA = fig.add_subplot(gs[0, :])
axB = fig.add_subplot(gs[1, :], sharey=axA)
for ax, ch, let in ((axA, "A", "a"), (axB, "B", "b")):
    rr = [x for x in res if x["chain"] == ch]
    n = np.array([x["resseq"] for x in rr])
    ax.plot(n, [x["series_rms"] for x in rr], color=C_SER, lw=1.2)
    ax.plot(n, [x["wobble_rms"] for x in rr], color=C_WOB, lw=1.2)
    ax.set_xlim(n.min() - 1, n.max() + 1)
    ax.set_ylim(0, None)
    ax.margins(y=0.04)
    ax.set_ylabel("rms at atoms")
    ax.set_title({"A": "Chain A: spread highest at the N-terminus and near 100–105; wobble flat",
                  "B": "Chain B: spread peaks in two loops; wobble flat"}[ch])
    panel_letter(ax, let, dx=-0.07)
    for lab, col, key in (("series spread", C_SER, "series_rms"), ("wobble", C_WOB, "wobble_rms")):
        y = rr[-1][key]
        ax.text(n.max() + 2, y, lab, color=col, va="center", fontsize=8, clip_on=False)
axB.set_xlabel("residue number")
for lab, ch, r in (("98–107", "B", 103), ("129–134", "B", 131)):
    y = max(x["series_rms"] for x in res if x["chain"] == ch and abs(x["resseq"] - r) <= 3)
    axB.annotate(lab, (r, y), xytext=(r + 12, y * 0.98), fontsize=8, color=C_SER, va="center",
                 arrowprops=dict(arrowstyle="-", lw=0.6, color=C_SER))

axC = fig.add_subplot(gs[2, 0])
rg = d["region_rms"]
names = list(rg)
x = np.arange(2)
for off, key, col, lab in ((-0.12, "series", C_SER, "series spread"), (0.12, "wobble", C_WOB, "wobble")):
    vals = [rg[nm][key] for nm in names]
    axC.vlines(x + off, 0, vals, color="0.6", lw=1)
    axC.plot(x + off, vals, "o", color=col, ms=5, label=lab)
axC.set_xticks(x, ["protein\n(≤1.5 Å from atoms)", "solvent\n(>4 Å from atoms)"])
axC.set_xlim(-0.6, 1.6)
axC.set_ylim(0, max(rg[nm]["series"] for nm in names) * 1.25)
axC.set_ylabel("rms per voxel")
axC.set_title("Wobble is equal in protein and solvent")
axC.legend(loc="upper right", fontsize=8)
panel_letter(axC, "c", dx=-0.2)

axD = fig.add_subplot(gs[2, 1])
bb = np.array(list(d["null_wobble_b"].values()))
strip_with_median(axD, [f"mode {j + 1}" for j in range(bb.shape[1])], [bb[:, j] for j in range(bb.shape[1])],
                  colors=[C_WOB] * bb.shape[1])
for yv in (-1, 1):
    axD.axhline(yv, color="0.6", lw=0.7, ls="--", zorder=0)
axD.axhline(0, color="0.6", lw=0.7, zorder=0)
axD.set_ylabel("fitted coefficient b")
axD.set_title("Null crystals use the wobble within its prior")
axD.margins(y=0.06)
panel_letter(axD, "d", dx=-0.2)

out = VOUT / "wobble_real_space.png"
fig.savefig(out)
found = render_check(fig, final_width_in=7.2, min_pt=7)
findings = {k: v for k, v in found.items() if v}
saved_dpi = round(Image.open(out).info.get("dpi", (0,))[0], 1) or 400
print(f"layout check: {round(Image.open(out).size[0] / saved_dpi, 2)} in wide (target 7.2 in);",
      f"found {findings}" if findings else "not checked" if () in found.values() else "nothing found")
scratch = pathlib.Path("/tmp/figcheck"); scratch.mkdir(exist_ok=True)
for stale in scratch.glob("*.png"):
    stale.unlink()
im = Image.open(out); w = 720
im.resize((w, round(im.height * w / im.width))).save(scratch / "whole.png")
for letter, box in panel_crops(fig, dpi=saved_dpi).items():
    Image.open(out).crop(box).save(scratch / f"crop_{letter}.png")
print(out)
