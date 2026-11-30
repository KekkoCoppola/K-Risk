"""Capitolo 4, sezioni 4.5 e 4.6: figure in stile uniforme dai CSV già calcolati (nessun riaddestramento,
test set non letto).
Output in docs/analytics/capitolo4/ (PDF + PNG a 300 dpi).
  fig4_7_gruppi_kdigo   [ESPLICATIVO] accordo dei gruppi con KDIGO e con età e sesso (A); AUROC contro
                        KDIGO senza e con etichetta, insiemi G e T (B)
  fig4_8_fasce_acr      [ESPLICATIVO] punteggio non supervisionato per fascia di ACR, insieme G
  fig4_9_parita         [PREDITTIVO] ΔN a parità di esami contro le regole cliniche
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
NS = EXP / "non_supervisionato"
FIG = ROOT / "docs" / "analytics" / "capitolo4"
FIG.mkdir(parents=True, exist_ok=True)

BLU, ARANCIO, VERDE, GIALLO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e4e4"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def virg(d, segno=False):
    def f(v, _):
        s = f"{v:+.{d}f}" if segno and v != 0 else f"{v:.{d}f}"
        return s.replace(".", ",").replace("-", "−")
    return FuncFormatter(f)


def salva(fig, nome):
    fig.savefig(FIG / f"{nome}.pdf")
    fig.savefig(FIG / f"{nome}.png")
    plt.close(fig)


def lettera(ax, s, x=-0.14):
    ax.text(x, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=11)


# ---------------- Figura 4.7: gruppi contro KDIGO (esplicativa) ----------------
g = pd.read_csv(NS / "parteB/G/B5_confronto_kdigo.csv").set_index("configurazione")
t = pd.read_csv(NS / "parteB/T/B5_confronto_kdigo.csv").set_index("configurazione")
abl = pd.read_csv(NS / "parteB/T/posthoc_ablazione_target.csv").set_index(["configurazione", "variante"])
sup = pd.read_csv(NS / "parteB/G/B7_supervisionato_auroc.csv").set_index("modello")

righe_a = [("G", g, "kmeans_k2", "k-means, 2 gruppi"), ("G", g, "kmeans_k4", "k-means, 4 gruppi"),
           ("G", g, "kmeans_gap", "k-means, gruppi da gap statistic"),
           ("T", t, "kmeans_k2", "k-means, 2 gruppi"), ("T", t, "kmeans_k4", "k-means, 4 gruppi"),
           ("T", t, "kmeans_gap", "k-means, gruppi da gap statistic")]
righe_b = [  # etichetta, auroc, basso, alto, colore
    ("G, k-means, 4 gruppi", *g.loc["kmeans_k4", ["auroc", "ic_basso", "ic_alto"]], BLU),
    ("G, autoencoder", *g.loc["autoencoder", ["auroc", "ic_basso", "ic_alto"]], BLU),
    ("G, Random Forest con etichetta", *sup.loc["random_forest", ["auroc", "ic_basso", "ic_alto"]], VERDE),
    ("G, XGBoost con etichetta", *sup.loc["xgboost", ["auroc", "ic_basso", "ic_alto"]], VERDE),
    ("T, k-means, 4 gruppi", *t.loc["kmeans_k4", ["auroc", "ic_basso", "ic_alto"]], ARANCIO),
    ("T, autoencoder", *t.loc["autoencoder", ["auroc", "ic_basso", "ic_alto"]], ARANCIO),
    ("T senza le 18 colonne renali, k-means", *abl.loc[("kmeans_k4", "senza_colonne_del_target"),
                                                       ["auroc_unita_z", "ic_basso", "ic_alto"]], GIALLO),
    ("T con le sole 18 colonne renali, k-means", *abl.loc[("kmeans_k4", "solo_colonne_del_target"),
                                                          ["auroc_unita_z", "ic_basso", "ic_alto"]], GIALLO),
]

fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.95})
ya = np.arange(len(righe_a))[::-1]
h = 0.36
for y_, (ins, tab, cfg, nome) in zip(ya, righe_a):
    a.barh(y_ + h / 2, tab.loc[cfg, "ari_kdigo"], h, color=BLU)
    a.barh(y_ - h / 2, tab.loc[cfg, "ari_eta_sesso"], h, color=ARANCIO)
a.set_yticks(ya, [f"{ins}, {nome}" for ins, _, _, nome in righe_a])
a.set_xlim(0, 1)
a.set_xlabel("Accordo fra partizioni, corretto per il caso")
a.xaxis.set_major_formatter(virg(1))
a.grid(axis="y", visible=False)
a.legend(handles=[Patch(color=BLU, label="con i livelli KDIGO"), Patch(color=ARANCIO, label="con età e sesso")],
         loc="lower right", fontsize=8)

yb = np.arange(len(righe_b))[::-1]
for y_, (nome, auc, lo, hi, col) in zip(yb, righe_b):
    b.errorbar(auc, y_, xerr=[[auc - lo], [hi - auc]], fmt="o", color=col, ms=5, elinewidth=1.4, capsize=0)
b.set_yticks(yb, [r[0] for r in righe_b])
b.axvline(0.5, ls=":", color=MUTED, lw=1)
b.set_xlim(0.45, 1.02)
b.set_xlabel("AUROC contro il bersaglio KDIGO")
b.xaxis.set_major_formatter(virg(1))
b.grid(axis="y", visible=False)
lettera(a, "A", x=-0.62), lettera(b, "B", x=-0.75)
salva(fig, "fig4_7_gruppi_kdigo")

# ---------------- Figura 4.8: punteggio per fascia di ACR (esplicativa) ----------------
f4 = pd.read_csv(NS / "figure/fig4_punteggio_per_fascia_di_acr.csv").query("split == 'G'")
fig, ax = plt.subplots(figsize=(8.2, 3.6))
for cfg, col, nome, dx in [("kmeans_k4", BLU, "k-means, 4 gruppi", -0.12), ("autoencoder", ARANCIO, "autoencoder", 0.12)]:
    d = f4[f4.configurazione == cfg]
    x = np.arange(len(d)) + dx
    ax.vlines(x, d.ic_basso, d.ic_alto, color=col, lw=1.2, alpha=0.7)
    ax.plot(x, d.punteggio_medio_z, "-o", color=col, lw=1.6, ms=4.5, label=nome)
fasce = list(f4[f4.configurazione == "kmeans_k4"].fascia_acr_mg_g)
xs = fasce.index("30–34") - 0.5
ax.axvline(xs, ls="--", color=MUTED, lw=1)
ax.text(xs + 0.12, 1.75, "soglia KDIGO", color=MUTED, fontsize=8, va="top")
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(range(len(fasce)), [f.replace("≥ ", "≥") for f in fasce], rotation=45, ha="right", fontsize=8)
ax.set_xlabel("Fascia di ACR (mg/g)")
ax.set_ylabel("Punteggio medio standardizzato")
ax.yaxis.set_major_formatter(virg(1))
ax.set_ylim(-0.4, 2.15)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", fontsize=8)
salva(fig, "fig4_8_fasce_acr")

# ---------------- Figura 4.9: ΔN a parità di esami (predittiva) ----------------
p5 = pd.read_csv(EXP / "confine_ai/punto5/P5_eta_nice.csv")
p5 = p5[p5.dataset.str.startswith("Jinuo")]
p0 = pd.read_csv(NS / "passo0/01_modelli_contro_regola.csv")
rb = p0[(p0.id == "phase_a/main/random_forest") & (p0.regola == "R-b_DM")].iloc[0]


def riga(budget, inizio):
    r = p5[(p5.budget == budget) & p5.strategia.str.startswith(inizio)].iloc[0]
    return r.diff_vs_regola, r.ic_basso, r.ic_alto


gruppi = [
    ("R-a", [("Sola età", *riga("budget R-a", "solo età"), MUTED),
             ("Logistica a quattro variabili", *riga("budget R-a", "logistica"), BLU),
             ("Random Forest", *riga("budget R-a", "AI"), VERDE)]),
    ("R-a o età ≥ 60", [("Logistica a quattro variabili", *riga("budget R-a + età", "logistica"), BLU),
                        ("Random Forest", *riga("budget R-a + età", "AI"), VERDE)]),
    ("R-b", [("Random Forest", rb.diff_pos, rb.diff_ic_basso, rb.diff_ic_alto, VERDE)]),
]
fig, ax = plt.subplots(figsize=(7.6, 4.0))
y, ticks, labels, heads = 0, [], [], []
for regola, punti in gruppi:
    heads.append((y, regola))
    y -= 1
    for nome, d, lo, hi, col in punti:
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ms=6, elinewidth=1.6, capsize=0)
        ticks.append(y)
        labels.append(nome)
        y -= 1
    y -= 0.4
ax.axvline(0, color=MUTED, lw=1, ls="--")
for yh, regola in heads:
    ax.text(-0.02, yh, regola, transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontweight="bold", color=INK)
ax.set_yticks(ticks, labels)
ax.set_ylim(y + 0.6, 0.6)
ax.set_xlabel("Positivi trovati in più rispetto alla regola, a parità di esami")
ax.xaxis.set_major_formatter(virg(0, segno=True))
ax.grid(axis="y", visible=False)
salva(fig, "fig4_9_parita")
print("figure scritte in", FIG)
