"""LaTeX ablation table for the final report, from the LOPO result files.

  python scripts/ablation_table.py     # writes reports/final/results_ablation.tex
"""
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OURS = "Prototypical encoder (ours)"
KS = ["1", "3", "5", "10"]


def from_lopo(path):
    r = json.load(open(path))
    st = r["stream"][OURS]
    return ([r["summary"][OURS][k][0] for k in KS], np.mean([s["false_triggers_per_min"] for s in st]),
            np.mean([s["rep_hit_rate"] for s in st]))


def from_normalized(path):
    r = json.load(open(path))
    return [r["per_K"][k][0] for k in KS], r["false_triggers_per_min"], r["hit_rate"]


def main():
    os.chdir(ROOT)
    rows = [
        (r"Ours (TCN, prototypical)", from_lopo("results/lopo/results.json")),
        (r"GRU encoder",from_lopo("results/lopo_gru/results.json")),
        (r"Contrastive loss", from_normalized("results/lopo_supcon/results_normalized.json")),
        (r"Pretrained on HaGRID first", from_lopo("results/lopo_hagrid/results.json")),
    ]
    lines = []
    for name, (f1, ft, hit) in rows:
        lines.append(f"    {name} & " + " & ".join(f"{v:.2f}" for v in f1) + f" & {ft:.1f} & {hit:.2f}" + r" \\")
        if name.startswith("Ours"):
            lines.append(r"    \midrule")
    tex = "\n".join([
        r"\begin{table}[h]", r"  \centering", r"  \begin{tabular}{lcccccc}", r"    \toprule",
        r"    & \multicolumn{4}{c}{Macro-F1} & \multicolumn{2}{c}{Streaming, $K=5$} \\",
        r"    \cmidrule(lr){2-5} \cmidrule(lr){6-7}",
        r"    Variant & $K=1$ & $K=3$ & $K=5$ & $K=10$ & False/min & Hit rate \\",
        r"    \midrule", *lines, r"    \bottomrule", r"  \end{tabular}",
        r"  \caption{Ablations, each changing one component of our method and rerunning the full "
        r"leave-one-participant-out protocol (9 participants, nested $\alpha_K$). The contrastive "
        r"encoder is evaluated on L2-normalized embeddings, the space its loss is defined in.}",
        r"  \label{tab:ablation}", r"\end{table}", ""])
    with open("reports/final/results_ablation.tex", "w") as f:
        f.write(tex)
    print(tex)


if __name__ == "__main__":
    main()
