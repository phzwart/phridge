"""Figure for mac1_series_localisation: per-residue rms of each series term against its estimation noise."""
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

LOUT = pathlib.Path(__file__).resolve().parent / "data" / "mac1_ground_state" / "series" / "localisation"
d = json.loads((LOUT / "localisation.json").read_text())
keys = d["keys"]
chain = np.array([k[0] for k in keys])
num = np.array([int(k[1:]) for k in keys])
GAP = 12
xpos = np.where(chain == "A", num, num + num[chain == "A"].max() + GAP)
xB0 = num[chain == "A"].max() + GAP
C_T, C_N, C_HI = "#1f4e79", "0.55", "#d9822b"
titles = {"t1": "Term 1: mostly diffuse; above noise in 42 residues (25% of its energy)",
          "t2": "Term 2: chain B surface; above noise in 55 residues (33%)",
          "t3": "Term 3: the 98–107 and 129–134 loops and the A N-terminus; 72 residues (49%)"}
apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True, sharey=True, gridspec_kw={"hspace": 0.45})
for ax, (tk, rec), let in zip(axes, d["terms"].items(), "abc"):
    t = np.array(rec["raw"]["per_residue_rms"])
    nz = np.array(rec["noise"]["per_residue_rms"])
    for ch in "AB":
        m = chain == ch
        ax.fill_between(xpos[m], 0, 2 * nz[m], color=C_N, alpha=0.35, lw=0)
        ax.plot(xpos[m], t[m], color=C_T, lw=1.0)
        hi = m & (t > 2 * nz)
        ax.plot(xpos[hi], t[hi], "o", ms=2.6, color=C_HI, zorder=3)
    ax.set_title(titles[tk])
    ax.set_ylabel("rms at atoms")
    ax.margins(x=0.01)
    panel_letter(ax, let, dx=-0.1)
ymax = max(max(np.max(r["raw"]["per_residue_rms"]), 2 * np.max(r["noise"]["per_residue_rms"])) for r in d["terms"].values())
axes[0].set_ylim(0, ymax * 1.3)
ax = axes[-1]
ticks = [1, 50, 100, 150, xB0 + 1, xB0 + 50, xB0 + 100, xB0 + 150]
ax.set_xticks(ticks, ["1", "50", "100", "150", "1", "50", "100", "150"])
ax.set_xlabel("residue number (chain A, then chain B)")
for a in axes:
    a.axvline(xB0 - GAP / 2, color="0.8", lw=0.8)
axes[0].text(0.25, 0.97, "chain A", transform=axes[0].transAxes, ha="center", va="top", fontsize=8, color="0.35")
axes[0].text(0.78, 0.97, "chain B", transform=axes[0].transAxes, ha="center", va="top", fontsize=8, color="0.35")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
axes[-1].legend(handles=[Line2D([], [], color=C_T, lw=1.0, label="term (√ψ·t) at residue"),
                         Patch(color=C_N, alpha=0.35, label="2 × estimation noise (fold jackknife)"),
                         Line2D([], [], color=C_HI, marker="o", lw=0, ms=3, label="above 2 × noise")],
                loc="upper center", fontsize=8, ncol=3, bbox_to_anchor=(0.5, -0.42))
out = LOUT / "series_terms_localisation.png"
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
print(out)
