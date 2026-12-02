"""Capitolo 4, sezione 4.9: figura in stile uniforme dai CSV aggregati di v49_verifiche.py (CAP4-09).
  fig4_12_sotto_soglia  [ESPLICATIVO] NHANES. (A) hazard ratio di morte contro ACR (spline, età, sesso, eGFR),
                        riferimento ACR 5; (B) sani KDIGO: HR per DS del punteggio non supervisionato e della
                        Random Forest, per causa, età e sesso; incidenti = controllo negativo.
Le cause con meno di 30 morti (malattie renali) restano fuori, come da regola fissata prima.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "analisi_impatto/04_esperimenti/capitolo4"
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


def virg(v, _):
    return f"{v:g}".replace(".", ",")


def lettera(ax, s, x=-0.14):
    ax.text(x, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=11)


cur = pd.read_csv(EXP / "v49_figura_curva.csv")
cau = pd.read_csv(EXP / "v49_figura_cause.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.2), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.55})

for esito, col, lab in [("morte", BLU, "tutte le cause"), ("morte_cv", ARANCIO, "cause cardiovascolari")]:
    c = cur[cur.esito == esito]
    a.fill_between(c.acr, c.ic_basso, c.ic_alto, color=col, alpha=0.18, lw=0)
    a.plot(c.acr, c.hr, color=col, lw=1.8, label=lab)
a.axvline(30, ls=":", color=INK, lw=1.2)
a.axhline(1, color=MUTED, lw=0.8)
a.set_xscale("log")
a.xaxis.set_major_locator(FixedLocator([2, 5, 10, 30, 100, 300, 1000]))
a.xaxis.set_major_formatter(FuncFormatter(virg))
a.xaxis.set_minor_formatter(NullFormatter())
a.yaxis.set_major_formatter(FuncFormatter(virg))
a.set_xlabel("ACR (mg/g, scala logaritmica)")
a.set_ylabel("Hazard ratio di morte rispetto ad ACR 5")
a.legend(loc="upper left", fontsize=8)

ordine = ["Tutte le cause", "Cardiovascolari (1, 5)", "Cuore (1)", "Cerebrovascolari (5)", "Diabete (7)", "Tumori (2)",
          "Incidenti (4) - controllo negativo"]
nomi = {"Tutte le cause": "Tutte le cause", "Cardiovascolari (1, 5)": "Cardiovascolari",
        "Cuore (1)": "   cuore", "Cerebrovascolari (5)": "   cerebrovascolari", "Diabete (7)": "Diabete",
        "Tumori (2)": "Tumori", "Incidenti (4) - controllo negativo": "Incidenti (controllo negativo)"}
serie = [("non supervisionato (k-means, nessuna etichetta)", BLU, "o", -0.15, "punteggio non supervisionato"),
         ("supervisionato (Random Forest, confronto)", CHIARO, "s", 0.15, "Random Forest")]
for nome, col, mk, off, _ in serie:
    g = cau[cau.modello == nome].set_index("causa").loc[ordine]
    yy = -np.arange(len(ordine)) + off
    for i, (causa, r) in enumerate(g.iterrows()):
        cc = ARANCIO if ("controllo" in causa and col == BLU) else col
        b.errorbar(r.hr, yy[i], xerr=[[r.hr - r.ic_basso], [r.ic_alto - r.hr]], fmt=mk, color=cc, ms=5,
                   elinewidth=1.4, capsize=0, mec=INK if col == CHIARO else cc, mew=0.5)
b.axvline(1, color=INK, lw=1)
b.set_xscale("log")
b.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 6]))
b.xaxis.set_major_formatter(FuncFormatter(virg))
b.xaxis.set_minor_formatter(NullFormatter())
b.set_yticks(-np.arange(len(ordine)), [nomi[c] for c in ordine])
b.set_ylim(-len(ordine) + 0.4, 0.6)
b.grid(axis="y", visible=False)
b.set_xlabel("Hazard ratio per deviazione standard del punteggio")
b.legend(handles=[Line2D([], [], marker=mk, ls="", color=col, mec=INK if col == CHIARO else col, mew=0.5, label=lab)
                  for _, col, mk, _, lab in serie], loc="upper right", fontsize=8)
lettera(a, "A", x=-0.17), lettera(b, "B", x=-0.55)
fig.savefig(FIG / "fig4_12_sotto_soglia.pdf")
fig.savefig(FIG / "fig4_12_sotto_soglia.png")
plt.close(fig)
print("figura scritta in", FIG)
