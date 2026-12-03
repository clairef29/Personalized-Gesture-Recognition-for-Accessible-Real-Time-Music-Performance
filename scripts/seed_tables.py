"""Report tables averaged over the three training seeds (results/lopo, lopo_s1, lopo_s2).

Per participant, values are first averaged over seeds; tables show mean +- std over the 9
participants. The ablation table shows mean +- std over seeds (see scripts/seeds.py).

  python scripts/seeds.py && python scripts/seed_tables.py
"""
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = ["results/lopo", "results/lopo_s1", "results/lopo_s2"]
KS = ["1", "3", "5", "10"]
METHODS = ["k-NN on keypoints", "Per-user MLP", "Prototypical, no threshold",
           "Prototypical, fixed $\\alpha=1.5$", "Prototypical encoder (ours)"]
STREAM = ["k-NN on keypoints", "Per-user MLP", "Prototypical, no threshold", "Prototypical encoder (ours)"]
PROBE = "Pretrained + linear head"


def pm(m, s, fmt="{:.2f}", bold=False, sfmt=None):
    v = fmt.format(m)
    return (rf"\textbf{{{v}}}" if bold else v) + r"\,{\scriptsize$\pm$" + (sfmt or fmt).format(s) + "}"


def main():
    os.chdir(ROOT)
    rs = [json.load(open(os.path.join(d, "results.json"))) for d in RUNS]
    pids = sorted(rs[0]["per_participant"])
    # F1 table: per participant, mean over seeds
    f1 = {m: {k: np.mean([[r["per_participant"][p][m][k]["f1"] for p in pids] for r in rs], 0) for k in KS}
          for m in METHODS if m in rs[0]["per_participant"][pids[0]]}
    if len(f1) < len(METHODS):  # per_participant only stores some methods: fall back to summaries
        f1 = {}
    rows = []
    best = {k: max(round(np.mean([r["summary"][m][k][0] for r in rs]), 2) for m in METHODS) for k in KS}
    probe = [l for l in open("reports/final/results_table.tex") if l.strip().startswith(PROBE)]
    for m in METHODS:
        cells = []
        for k in KS:
            mu = np.mean([r["summary"][m][k][0] for r in rs])
            sd = np.mean([r["summary"][m][k][1] for r in rs])  # spread over participants, avg over seeds
            cells.append(pm(mu, sd, bold=round(mu, 2) == best[k]))
        rows.append(f"    {m:<30} & " + " & ".join(cells) + r" \\")
        if m == "Per-user MLP" and probe:
            rows.append(probe[0].rstrip("\n"))
    tab = "\n".join([
        r"\begin{table}[h]", r"  \centering", r"  \begin{tabular}{lcccc}", r"    \toprule",
        r"    Method & $K=1$ & $K=3$ & $K=5$ & $K=10$ \\", r"    \midrule", *rows, r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Macro-F1 over each participant's gestures plus ``no gesture'', on held-out participants "
        r"(leave-one-participant-out, 20 episodes each), averaged over 3 training seeds; $\pm$ is the std over "
        r"the 9 participants. Our encoder is trained on the other participants only, without public data. Ours "
        r"selects the threshold scale $\alpha$ for each $K$ on the other participants (nested; no threshold at "
        r"$K=1$). The linear-probe row (one run) uses an encoder trained with cross-entropy on HaGRID only. "
        r"Best per column in bold.}",
        r"  \label{tab:results}", r"\end{table}", ""])
    # streaming table: per participant mean over seeds, then mean +- std over participants
    srows = []
    for m in STREAM:
        ft = np.mean([[s["false_triggers_per_min"] for s in r["stream"][m]] for r in rs], 0)
        hit = np.mean([[s["rep_hit_rate"] for s in r["stream"][m]] for r in rs], 0)
        wr = np.mean([[s["wrong_gesture_triggers"] for s in r["stream"][m]] for r in rs], 0)
        srows.append(f"    {m:<30} & {pm(ft.mean(), ft.std(), '{:.1f}')} & {pm(hit.mean(), hit.std())} & {wr.mean():.1f}" + r" \\")
    stab = "\n".join([
        r"\begin{table}[h]", r"  \centering", r"  \begin{tabular}{lccc}", r"    \toprule",
        r"    Method & False triggers/min $\downarrow$ & Hit rate $\uparrow$ & Wrong triggers $\downarrow$ \\",
        r"    \midrule", *srows, r"    \bottomrule", r"  \end{tabular}",
        r"  \caption{Streaming replay of each held-out recording frame by frame with hysteresis "
        r"($n_\text{on} = n_\text{off} = 3$), $K=5$. False triggers are chord onsets during rest, transitions "
        r"or free movement, per minute of that time; hit rate is the fraction of held-out gesture repetitions "
        r"that triggered the right chord; wrong triggers are onsets of another gesture while a gesture is "
        r"performed, per recording. Averaged over 3 training seeds; $\pm$ is the std over the 9 participants.}",
        r"  \label{tab:stream}", r"\end{table}", ""])
    # ablation table: mean +- std over seeds
    sd = json.load(open("results/seeds.json"))
    names = [("ours", "Ours (TCN, prototypical)"), ("gru", "GRU encoder"), ("supcon", "Contrastive loss"),
             ("rest_every_episode", "``No gesture'' in every episode"), ("hagrid", "Pretrained on HaGRID first$^*$")]
    arows = []
    for key, name in names:
        o = sd[key]
        one = o["n_seeds"] == 1
        cell = (lambda v, f="{:.2f}": f.format(v[0])) if one else (lambda v, f="{:.2f}": pm(v[0], v[1], f, sfmt=f if f == "{:.1f}" else "{:.3f}"))
        arows.append(f"    {name} & " + " & ".join(cell(o[f"f1_K{k}"]) for k in KS)
                     + f" & {cell(o['ft'], '{:.1f}')} & {cell(o['hit'])}" + r" \\")
        if key == "ours":
            arows.append(r"    \midrule")
    atab = "\n".join([
        r"\begin{table}[h]", r"  \centering", r"  \setlength{\tabcolsep}{4pt}", r"  \small",
        r"  \begin{tabular}{lcccccc}", r"    \toprule",
        r"    & \multicolumn{4}{c}{Macro-F1} & \multicolumn{2}{c}{Streaming, $K=5$} \\",
        r"    \cmidrule(lr){2-5} \cmidrule(lr){6-7}",
        r"    Variant & $K=1$ & $K=3$ & $K=5$ & $K=10$ & False/min & Hit rate \\",
        r"    \midrule", *arows, r"    \bottomrule", r"  \end{tabular}",
        r"  \caption{Ablations, each changing one component of our method and rerunning the full "
        r"leave-one-participant-out protocol (9 participants, nested $\alpha_K$). Mean $\pm$ std over 3 "
        r"training seeds. The contrastive encoder is evaluated on L2-normalized embeddings, the space its loss "
        r"is defined in. $^*$One seed (seed 0, for which ours gives 0.76 and 4.5).}",
        r"  \label{tab:ablation}", r"\end{table}", ""])
    for name, t in (("results_table.tex", tab), ("results_stream.tex", stab), ("results_ablation.tex", atab)):
        with open(os.path.join("reports/final", name), "w") as f:
            f.write(t)
        print(t)


if __name__ == "__main__":
    main()
