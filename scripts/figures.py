"""Figures for the final report, from results/lopo/results.json and sweeps.json.

  python scripts/figures.py            # writes reports/final/figures/*.pdf (+ .png previews)
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

# fixed color per method (categorical slots 1-4 of the reference palette), never by rank
METHODS = ["Prototypical encoder (ours)", "Prototypical, no threshold", "Per-user MLP", "k-NN on keypoints"]
SHORT = {"Prototypical encoder (ours)": "Ours", "Prototypical, no threshold": "Ours, no threshold",
         "Per-user MLP": "Per-user MLP", "k-NN on keypoints": "k-NN"}
COLOR = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
MARKER = dict(zip(METHODS, ["o", "s", "^", "D"]))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print(f"wrote {out}/{name}.pdf")


def f1_vs_k(res, out):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for m in METHODS:
        s = res["summary"].get(m)
        if not s:
            continue
        ks = sorted(int(k) for k in s)
        mu = np.array([s[str(k)][0] for k in ks]); sd = np.array([s[str(k)][1] for k in ks])
        ax.plot(ks, mu, marker=MARKER[m], color=COLOR[m], label=SHORT[m])
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks); ax.minorticks_off()
    ax.set_xlabel("Enrollment repetitions per gesture ($K$)"); ax.set_ylabel("Macro-F1")
    ax.legend(loc="lower right", ncol=2)
    ax.set_ylim(0.4, 0.8)
    save(fig, out, "f1_vs_k")


def tradeoff(sw, out):
    """False triggers vs. onset delay as n_on varies (ours, K=5)."""
    h = sw["hysteresis"]
    pids = list(h)
    n_ons = sorted(int(n) for n in h[pids[0]])
    ft = [np.mean([h[p][str(n)]["false_triggers_per_min"] for p in pids]) for n in n_ons]
    hit = [np.mean([h[p][str(n)]["rep_hit_rate"] for p in pids]) for n in n_ons]
    delay = [np.nanmean([h[p][str(n)]["onset_delay_ms"] if h[p][str(n)]["onset_delay_ms"] is not None else np.nan for p in pids]) for n in n_ons]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    c = COLOR[METHODS[0]]
    ax.plot(delay, ft, marker="o", color=c)
    for i, (n, x, y, r) in enumerate(zip(n_ons, delay, ft, hit)):
        ax.annotate(f"$n_{{on}}={n}$\nhit {r:.2f}", (x, y), textcoords="offset points",
                    xytext=(6, 4) if i % 2 == 0 else (-8, -24), fontsize="x-small", color=TEXT)
    ax.set_xlabel("Chord onset delay (ms)"); ax.set_ylabel("False triggers / min")
    ax.set_ylim(0, max(ft) * 1.25)
    ax.set_xlim(min(delay) - 20, max(delay) + 60)
    save(fig, out, "tradeoff_n_on")


def tremor_plot(sw, out):
    t = sw["tremor"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for m in METHODS:
        if m not in t:
            continue
        amps = sorted(float(a) for a in t[m])
        key = {float(a): a for a in t[m]}
        mu = [np.mean(list(t[m][key[a]].values())) for a in amps]
        ax.plot(amps, mu, marker=MARKER[m], color=COLOR[m], label=SHORT[m])
    ax.set_xlabel("Synthetic tremor amplitude (palm units / rad)"); ax.set_ylabel("Macro-F1 ($K=5$)")
    ax.set_ylim(0.45, 0.8)
    if plt.rcParams["font.size"] > 10:  # poster: larger text, legend below the axes
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    else:
        ax.legend(loc="center", bbox_to_anchor=(0.5, 0.6), ncol=2)
    save(fig, out, "tremor")


def alpha_plot(res, out):
    """Macro-F1 vs threshold scale, from the nested-LOPO grid in results.json ("None" = no threshold)."""
    g = res["alpha_grid"]
    pids = list(g)
    ks = sorted(int(k) for k in g[pids[0]])
    keys = list(g[pids[0]][str(ks[0])])
    finite = sorted(float(a) for a in keys if a != "None")
    x_inf = finite[-1] + 1.0
    xs = finite + [x_inf]
    key = {float(a): a for a in keys if a != "None"}
    key[x_inf] = "None"
    ramp = ["#a9cdf4", "#6aa6ea", "#257de0", "#164c8a"]  # sequential blue, light -> dark = small -> large K
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for K, col in zip(ks, ramp):
        mu = [np.mean([g[p][str(K)][key[x]] for p in pids]) for x in xs]
        ax.plot(xs[:-1], mu[:-1], marker="o", color=col, label=f"$K={K}$")
        ax.plot(xs[-2:], mu[-2:], color=col, linestyle=":", linewidth=1.5)
        ax.plot([x_inf], [mu[-1]], marker="o", color=col)
    ax.set_xticks([1, 2, 3, 4, x_inf]); ax.set_xticklabels(["1", "2", "3", "4", r"$\infty$"])
    ax.set_xlabel(r"Threshold scale $\alpha$ ($\infty$ = no threshold)"); ax.set_ylabel("Macro-F1")
    ax.legend(loc="lower right", ncol=2)
    save(fig, out, "alpha")


def stream_bars(runs, out):
    """False triggers per minute per method (K=5 streaming replay, mean over seed runs), for the poster."""
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ms = [m for m in reversed(METHODS) if runs[0]["stream"].get(m)]
    vals = [np.mean([np.mean([r["false_triggers_per_min"] for r in res["stream"][m]]) for res in runs]) for m in ms]
    bars = ax.barh([SHORT[m] for m in ms], vals, height=0.6, color=[COLOR[m] for m in ms])
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.1f}", (v, b.get_y() + b.get_height() / 2), textcoords="offset points",
                    xytext=(4, 0), va="center", fontsize="small", color=TEXT)
    ax.set_xlabel(f"False triggers / min ($K=5$, {len(runs)} seeds)"); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.15)
    save(fig, out, "stream_bars")


def errors_plot(er, out):
    """(a) false triggers per minute by phase; (b) per gesture, closeness to rest vs false triggers."""
    s = er["summary"]
    phases = ["rest", "transition", "free movement"]
    labels = ["Prompted\nrest", "Transitions", "Free\nmovement"]
    c = COLOR[METHODS[0]]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    vals = [s["false_triggers_per_min_by_phase"][p] for p in phases]
    bars = ax.bar(labels, vals, width=0.55, color=c)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize="small", color=TEXT)
    ax.set_ylabel("False triggers / min"); ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(vals) * 1.2)
    save(fig, out, "errors_phase")

    g = er["per_gesture"]
    z, ft = [], []
    for p in er["participants"]:
        d = np.array([x["rest_distance"] for x in g if x["participant"] == p])
        z.extend((d - d.mean()) / (d.std() + 1e-9))
        mins = sum(er["participants"][p]["minutes"].values())
        ft.extend(x["false_triggers"] / mins for x in g if x["participant"] == p)
    rho = s["rest_distance_correlation"]["false_triggers"]["rho"]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.scatter(z, ft, s=22, color=c, edgecolors="white", linewidths=0.6)
    ax.set_xlabel("Distance to rest prototype (z-score)")
    ax.set_ylabel("False triggers / min")
    ax.text(0.97, 0.93, rf"Spearman $\rho={rho:.2f}$", transform=ax.transAxes, ha="right", fontsize="small", color=TEXT)
    save(fig, out, "errors_rest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/lopo/results.json")
    ap.add_argument("--sweeps", default="results/lopo/sweeps.json")
    ap.add_argument("--errors", default="results/lopo/errors.json")
    ap.add_argument("--out", default="reports/final/figures")
    ap.add_argument("--seed-runs", nargs="*", default=["results/lopo_s1/results.json", "results/lopo_s2/results.json"],
                    help="other seeds' results, averaged into the streaming bars")
    ap.add_argument("--poster", action="store_true", help="larger text, written to reports/poster/figures")
    args = ap.parse_args()
    os.chdir(ROOT)
    if args.poster:
        plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
                             "legend.fontsize": 10.5, "xtick.labelsize": 11, "ytick.labelsize": 11,
                             "lines.markersize": 6.5})
        if args.out == ap.get_default("out"):
            args.out = "reports/poster/figures"
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(args.results):
        res = json.load(open(args.results))
        f1_vs_k(res, args.out)
        seeds = [res] + [json.load(open(p)) for p in args.seed_runs if os.path.exists(p)]
        stream_bars(seeds, args.out)
        alpha_plot(res, args.out)
    if os.path.exists(args.sweeps):
        sw = json.load(open(args.sweeps))
        if "hysteresis" in sw:
            tradeoff(sw, args.out)
        if "tremor" in sw:
            tremor_plot(sw, args.out)
    if os.path.exists(args.errors):
        errors_plot(json.load(open(args.errors)), args.out)


if __name__ == "__main__":
    main()
