"""Figure: the 99-101 variation straight from the data (two reflection halves), its match to series term 1,
and term 1 against the unit-cell c axis measured at indexing."""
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
from scipy.stats import pearsonr, spearmanr
from PIL import Image

BASE = pathlib.Path(__file__).resolve().parent / "data"
J = json.loads((BASE / "mac1_ground_state" / "series" / "mode_motion" / "model_free_coupling_g0.json").read_text())
ids = json.loads((BASE / "mac1_dmso" / "controls.json").read_text())["ids"]
cell_c = np.array([np.load(BASE / "mac1_ground_state" / "stage1" / f"{i}.npz")["cell"][2] for i in ids])
sA, sA2, t1 = np.array(J["sA"]), np.array(J["sA_h2"]), np.array(J["term1"])
sA2 = sA2 * np.sign(np.corrcoef(sA, sA2)[0, 1])
sA = sA * np.sign(np.corrcoef(sA, t1)[0, 1]); sA2 = sA2 * np.sign(np.corrcoef(sA2, t1)[0, 1])
C = "#1f4e79"
apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.45})
panels = [(sA, sA2, "99–101 score, reflection half 1", "99–101 score, reflection half 2",
           "Independent halves agree"),
          (sA, t1, "99–101 score, reflection half 1", "term-1 coefficient (series fit)",
           "The fit follows the data"),
          (cell_c, t1, "unit-cell c (Å), from indexing", "term-1 coefficient (series fit)",
           "Term 1 tracks cell c")]
for ax, (x, y, xl, yl, title), let in zip(axes, panels, "abc"):
    ax.plot(x, y, "o", ms=4, color=C, alpha=0.85)
    r = pearsonr(x, y)[0]; rho, p = spearmanr(x, y)
    right = r < 0
    ax.text(0.97 if right else 0.03, 0.97, f"r = {r:.2f}\nρ = {rho:.2f}", transform=ax.transAxes, va="top",
            ha="right" if right else "left", fontsize=7)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    ax.set_title(title, fontsize=8)
    ax.margins(0.08)
    panel_letter(ax, let, dx=-0.3)
out = BASE / "mac1_ground_state" / "series" / "mode_motion" / "model_free_checks.png"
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
print("n =", len(sA), out)
