"""Figure for mac1_motion_map: crystal-to-crystal backbone motion per residue with secondary structure."""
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
from matplotlib.patches import Rectangle, FancyArrow
from PIL import Image

MOUT = pathlib.Path(__file__).resolve().parent / "data" / "mac1_ground_state" / "series" / "mode_motion"
R = json.loads((MOUT / "motion_map.json").read_text())
# secondary structure of the reference model (mmtbx find_ss_from_ca; identical in both chains)
HEL = [(22, 31), (48, 58), (59, 72), (105, 120), (135, 147), (157, 169)]
STR = [(9, 12), (15, 21), (33, 38), (79, 84), (90, 96), (121, 125), (150, 156)]


def ss(n):
    if any(a <= n <= b for a, b in STR):
        return "strand"
    if any(a <= n <= b for a, b in HEL):
        return "helix"
    return "loop"


C_LINE, C_HI, C_LO = "#1f4e79", "#d9822b", "0.6"
apply_figure_style(sizes=(9, 8, 7))
fig = plt.figure(figsize=(7.2, 6.0))
gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.05], hspace=0.55)
ymax = max(r["debiased"] for r in R) * 1.18
axes = []
for i, ch in enumerate("AB"):
    ax = fig.add_subplot(gs[i], sharex=axes[0] if axes else None)
    axes.append(ax)
    rr = [r for r in R if r["chain"] == ch]
    n = np.array([r["resseq"] for r in rr]); d = np.array([r["debiased"] for r in rr]); s = np.array([r["snr"] for r in rr])
    nz = np.array([r["noise"] for r in rr])
    ax.fill_between(n, 0, nz, step="mid", color="0.88", lw=0, zorder=0)
    ax.plot(n, d, color=C_LINE, lw=1.0, zorder=2)
    ax.plot(n[s > 3], d[s > 3], "o", ms=3.2, color=C_HI, zorder=3)
    ax.plot(n[s < 1.5], d[s < 1.5], "o", ms=3.2, mfc="white", mec=C_LINE, mew=0.8, zorder=3)
    top = ymax * 0.97
    for a, b in HEL:
        ax.add_patch(Rectangle((a - 0.5, top - ymax * 0.05), b - a + 1, ymax * 0.05, color="0.45", lw=0))
    for a, b in STR:
        ax.add_patch(FancyArrow(a - 0.5, top - ymax * 0.025, b - a + 1, 0, width=ymax * 0.03, head_width=ymax * 0.06,
                                head_length=1.2, length_includes_head=True, color="#6a51a3", lw=0))
    ax.set_ylim(0, ymax)
    ax.set_xlim(0, 171)
    ax.set_ylabel("backbone rms\nshift (Å)")
    ax.set_title({"A": "Chain A: quiet in strands 33–38 and 90–96 and helix 48–58",
                  "B": "Chain B: quiet in strand 121–125 and around 142–151"}[ch])
    panel_letter(ax, "ab"[i], dx=-0.09)
axes[1].set_xlabel("residue number")
axes[0].text(1.0, 1.02, "helix ▬  strand ➜", transform=axes[0].transAxes, ha="right", va="bottom", fontsize=7,
             color="0.3")
axC = fig.add_subplot(gs[2])
classes = ["strand", "helix", "loop"]
vals = [[r["debiased"] for r in R if ss(r["resseq"]) == c] for c in classes]
strip_with_median(axC, [f"{c}\n(n = {len(v)})" for c, v in zip(classes, vals)], vals,
                  colors=["#6a51a3", "0.45", C_LINE])
frac = [np.mean([r["snr"] > 3 for r in R if ss(r["resseq"]) == c]) for c in classes]
for x, f in enumerate(frac):
    axC.text(x, ymax * 0.95, f"{100 * f:.0f}% > 3× noise", ha="center", fontsize=7, color=C_HI)
axC.set_ylim(0, ymax)
axC.set_ylabel("backbone rms\nshift (Å)")
axC.set_title("The central β-sheet is the quiet core of the domain")
panel_letter(axC, "c", dx=-0.09)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
axes[0].legend(handles=[Line2D([], [], color=C_LINE, lw=1, label="debiased rms shift"),
                        Patch(color="0.88", label="estimation noise"),
                        Line2D([], [], marker="o", lw=0, color=C_HI, ms=3.2, label="> 3× noise"),
                        Line2D([], [], marker="o", lw=0, mfc="white", mec=C_LINE, ms=3.2, label="< 1.5× noise")],
               loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=7)
out = MOUT / "motion_map.png"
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
