"""Capitolo 4, sezione 4.8: figure in stile uniforme dai CSV già calcolati (nessun riaddestramento,
test set non letto). Numeri verificati in v47_48_verifiche.py (CAP4-08).
Output in docs/analytics/capitolo4/ (PDF + PNG a 300 dpi).
  fig4_10_nhanes_parita     [PREDITTIVO] NHANES, Random Forest stimata sui Jinuo e trasportata: positivi
                            KDIGO trovati a parità di esami con la regola R-a (A); positivi trovati da uno
                            solo dei due, per criterio KDIGO (B)
  fig4_11_filtrazione       [PREDITTIVO] NHANES, filtrazione ridotta: AUROC con IC di DeLong (A); casi
                            trovati esaminando il 5, 10 e 20% con il punteggio più alto (B)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "analisi_impatto/04_esperimenti"
FIG = ROOT / "docs" / "analytics" / "capitolo4"
FIG.mkdir(parents=True, exist_ok=True)

BLU, ARANCIO, VERDE, GIALLO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID, CHIARO = "#2b2b2b", "#6b6b6b", "#e4e4e4", "#c9c9c9"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "axes.axisbelow": True,
})


def virg(d):
    def f(v, _):
        s = f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
        return s.replace("-", "−")
    return FuncFormatter(f)


def salva(fig, nome):
    fig.savefig(FIG / f"{nome}.pdf")
    fig.savefig(FIG / f"{nome}.png")
    plt.close(fig)


def lettera(ax, s, x=-0.14):
    ax.text(x, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=11)


# ---------------- Figura 4.10: parità di esami su NHANES ----------------
p = pd.read_csv(EXP / "capitolo4/v48_figura_parita.csv").set_index("gruppo")
com, so_r, so_m = p.loc["entrambi", "positivi"], p.loc["solo regola", "positivi"], p.loc["solo modello", "positivi"]
lo, hi = p.ic_basso.iloc[0], p.ic_alto.iloc[0]
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.45})
h = 0.55
a.barh(1, com, h, color=CHIARO)
a.barh(1, so_r, h, left=com, color=ARANCIO)
a.barh(0, com, h, color=CHIARO)
a.barh(0, so_m, h, left=com, color=VERDE)
tot_r = com + so_r
a.errorbar(tot_r + (so_m - so_r), 0, xerr=[[(so_m - so_r) - lo], [hi - (so_m - so_r)]], fmt="none",
           ecolor=INK, elinewidth=1.4, capsize=4)
a.axvline(tot_r, ls=":", color=MUTED, lw=1)
a.set_yticks([1, 0], ["Regola R-a", "Random Forest\ntrasportata"])
a.set_ylim(-0.6, 1.6)
a.set_xlabel("Positivi KDIGO trovati, a parità di esami")
a.xaxis.set_major_formatter(virg(0))
a.grid(axis="y", visible=False)
a.legend(handles=[Patch(color=CHIARO, label="trovati da entrambi"), Patch(color=ARANCIO, label="solo dalla regola"),
                  Patch(color=VERDE, label="solo dal modello")], loc="upper center", bbox_to_anchor=(0.5, -0.22),
         ncol=3, fontsize=8)

eg_r, eg_m = p.loc["solo regola", "con_egfr_basso"], p.loc["solo modello", "con_egfr_basso"]
x = np.array([0, 1])
b.bar(x, [eg_r, eg_m], 0.6, color=[ARANCIO, VERDE])
b.bar(x, [so_r - eg_r, so_m - eg_m], 0.6, bottom=[eg_r, eg_m], color=[ARANCIO, VERDE], alpha=0.35)
b.set_xticks(x, ["Solo regola", "Solo modello"])
b.set_ylabel("Positivi trovati da uno solo dei due")
b.set_ylim(0, so_m * 1.25)
b.yaxis.set_major_formatter(virg(0))
b.grid(axis="x", visible=False)
b.legend(handles=[Patch(color=MUTED, label="con filtrazione ridotta"), Patch(color=MUTED, alpha=0.35, label="con sola albuminuria")],
         loc="upper left", fontsize=8)
lettera(a, "A", x=-0.2), lettera(b, "B", x=-0.3)
salva(fig, "fig4_10_nhanes_parita")

# ---------------- Figura 4.11: filtrazione ridotta su NHANES ----------------
t1 = pd.read_csv(EXP / "filtrazione/T1_trasporto_discriminazione.csv")
t5 = pd.read_csv(EXP / "filtrazione/T5_trasporto_parita_di_esami.csv").query("bersaglio == 'G'").set_index("quota")
NOMI = {"C3 SCORED-5": ("SCORED", MUTED), "C4 SCORED-5 + SUA": ("SCORED con acido urico", BLU),
        "Random Forest (14 variabili, come al punto 6B)": ("Random Forest", VERDE),
        "logistica (14 variabili)": ("Logistica a 14 variabili", GIALLO), "XGBoost (14 variabili)": ("XGBoost", ARANCIO)}
blocchi = [("Tutti", "G", ["C3 SCORED-5", "C4 SCORED-5 + SUA", "Random Forest (14 variabili, come al punto 6B)",
                           "logistica (14 variabili)", "XGBoost (14 variabili)"]),
           ("Sotto i 60 anni", "G, età < 60", ["C3 SCORED-5", "C4 SCORED-5 + SUA", "XGBoost (14 variabili)"]),
           ("Da 60 anni", "G, età ≥ 60", ["C3 SCORED-5", "C4 SCORED-5 + SUA", "XGBoost (14 variabili)"])]
fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.6), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.75})
yy, ticks, labels, heads = 0, [], [], []
for titolo, berg, modelli in blocchi:
    heads.append((yy, titolo))
    yy -= 1
    tab = t1[t1.bersaglio == berg].set_index("modello")
    for mo in modelli:
        nome, col = NOMI[mo]
        auc, l_, h_ = tab.loc[mo, ["auroc", "ic_basso", "ic_alto"]]
        a.errorbar(auc, yy, xerr=[[auc - l_], [h_ - auc]], fmt="o", color=col, ms=5, elinewidth=1.4, capsize=0)
        ticks.append(yy)
        labels.append(nome)
        yy -= 1
    yy -= 0.4
for yh, titolo in heads:
    a.text(-0.03, yh, titolo, transform=a.get_yaxis_transform(), ha="right", va="center", fontweight="bold", color=INK)
a.set_yticks(ticks, labels)
a.set_ylim(yy + 0.6, 0.6)
a.set_xlabel("AUROC sulla filtrazione ridotta")
a.xaxis.set_major_formatter(virg(2))
a.grid(axis="y", visible=False)

quote = [0.05, 0.10, 0.20]
serie = [("C3 SCORED-5", "SCORED", MUTED), ("C4 SCORED-5 + SUA", "SCORED con acido urico", BLU),
         ("XGBoost (14 variabili)", "XGBoost", ARANCIO)]
w = 0.26
for i, (col_, nome, colr) in enumerate(serie):
    b.bar(np.arange(3) + (i - 1) * w, [t5.loc[q, col_] for q in quote], w, color=colr, label=nome)
b.set_xticks(range(3), ["5%", "10%", "20%"])
b.set_xlabel("Quota di NHANES esaminata, dal punteggio più alto")
b.set_ylabel("Casi di filtrazione ridotta trovati")
b.set_ylim(0, t5["C4 SCORED-5 + SUA"].max() * 1.2)
b.yaxis.set_major_formatter(virg(0))
b.grid(axis="x", visible=False)
b.legend(loc="upper left", fontsize=8)
lettera(a, "A", x=-0.75), lettera(b, "B", x=-0.2)
salva(fig, "fig4_11_filtrazione")
print("figure scritte in", FIG)
