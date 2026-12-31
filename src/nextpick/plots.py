"""Draw why top-p adapts, what each method writes like, and how fast speculative decoding is."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, PURPLE, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#7b4aa3", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})


def main():
    m = json.loads(Path("results/methods.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (key, title) in zip(axes, (("sure", "“Once upon a ___”: the model is sure"), ("unsure", "“She loved to play in the ___”: many words fit"))):
        words, chances = zip(*[(w.strip() or "(space)", 100 * c) for w, c in m[key]])
        kept = m["kept_by_top_p"][key == "unsure"]
        ax.bar(range(len(words)), chances, color=[BLUE if i < kept else "#d5d9df" for i in range(len(words))])
        ax.set_xticks(range(len(words)), words, rotation=50, ha="right", fontsize=9)
        ax.set(title=title, ylabel="chance (%)" if key == "sure" else "")
        ax.text(0.98, 0.9, f"top-p (0.9) keeps {kept} of 4,000", transform=ax.transAxes, ha="right", color=BLUE)
    fig.tight_layout()
    fig.savefig("results/sure-or-unsure.png")

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4), width_ratios=[1, 1.15])
    colours = {"real stories": GREEN, "greedy": ORANGE, "beam search (5)": ORANGE}
    for name, v in m["methods"].items():
        a.scatter(100 * v["repeated"], 100 * v["variety"], s=130 if name == "real stories" else 55, marker="*" if name == "real stories" else "o", color=colours.get(name, BLUE), zorder=3)
        a.annotate(name, (100 * v["repeated"], 100 * v["variety"]), xytext=(12, {"real stories": 3, "plain sampling": -6, "top-k (40)": -6, "top-p (0.9)": -7}.get(name, -3)),
                   textcoords="offset points", fontsize=9, color=colours.get(name, BLUE))
    a.set(xlabel="Repeats itself within a story (%)", ylabel="Variety across all stories (%)", title="Close to the star is good")
    a.margins(x=0.25, y=0.12)
    for name, colour in (("beam search (5)", ORANGE), ("real stories", GREEN)):
        line = np.array(m["chances_piece_by_piece"][name]) * 100
        b.plot(line, color=colour, lw=0.8, alpha=0.25)
        b.plot(np.arange(5, len(line) - 5), np.convolve(line, np.ones(11) / 11, "valid"), color=colour, lw=2.6, label=name)  # average of 11 neighbours
    b.set(xlabel="Position in one story", ylabel="How much the model expected this piece (%)", title="Real writing keeps surprising. Beam search does not", ylim=(0, 102))
    b.legend(frameon=True, framealpha=0.9, loc="lower right")
    fig.tight_layout()
    fig.savefig("results/methods.png")

    speed = json.loads(Path("results/speed.json").read_text())
    fig, axes = plt.subplots(1, len(speed), figsize=(12, 3.7), sharey=True)
    for ax, (device, runs) in zip(np.atleast_1d(axes), speed.items()):
        rows = [(k, v["pieces_per_second"]) for k, v in runs.items()][::-1]
        bars = ax.barh([k for k, _ in rows], [v for _, v in rows], color=[GREEN if k.startswith("spec") else BLUE if k == "top-p, big model" else "#c5ccd6" for k, _ in rows], height=0.68)
        ax.bar_label(bars, fmt="%.0f", padding=4, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
        ax.axvline(runs["top-p, big model"]["pieces_per_second"], color=BLUE, lw=1, ls=":")
        ax.set(xlabel="Word pieces per second (higher is better)", title={"cuda": "On the graphics card", "cpu": "On the processor"}[device])
        ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig("results/speed.png")


if __name__ == "__main__":
    main()
