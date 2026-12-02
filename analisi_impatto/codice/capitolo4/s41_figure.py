"""Capitolo 4, sezione 4.1: figure in stile uniforme (italiano, virgola decimale, senza titoli
interni: la didascalia sta nel LaTeX). Riusa previsioni e CSV già calcolati, nessun riaddestramento.

Figure prodotte in analisi_impatto/capitolo4/figure/ (PDF vettoriale + PNG):
  fig4_1_roc_pr      curve ROC e precision-recall dei 4 modelli (composito)
  fig4_2_criteri     ROC della Random Forest per criterio + AUROC con IC per modello e criterio
  fig4_3_calibrazione curve di calibrazione dei 4 modelli (tutti i soggetti)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.data.kidney import egfr, target  # noqa: E402

FIG = ROOT / "docs" / "analytics" / "capitolo4"
FIG.mkdir(parents=True, exist_ok=True)
RES = ROOT / "analisi_impatto" / "04_esperimenti" / "capitolo4"

# palette categoriale (skill dataviz, ordine fisso, modo chiaro)
C = {"lr_scored": "#2a78d6", "lr_penalized": "#eb6834", "random_forest": "#1baf7a", "xgboost": "#eda100"}
NOMI = {"lr_scored": "Logistica SCORED", "lr_penalized": "Logistica penalizzata",
        "random_forest": "Random Forest", "xgboost": "XGBoost"}
CRIT = {"composito": ("Composito KDIGO", "#2a78d6"),
        "sola_albuminuria": ("Sola albuminuria", "#eb6834"),
        "egfr_sotto_60": ("Filtrazione ridotta (eGFR < 60)", "#1baf7a")}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e4e4"
ORDER = ["lr_scored", "lr_penalized", "random_forest", "xgboost"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
virgola = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))


def fmt(ax):
    ax.xaxis.set_major_formatter(virgola)
    ax.yaxis.set_major_formatter(virgola)


def salva(fig, nome):
    fig.savefig(FIG / f"{nome}.pdf")
    fig.savefig(FIG / f"{nome}.png")
    plt.close(fig)


def n(v, d=3):
    t = f"{v:.{d}f}"
    if float(t) == 0:
        t = t.lstrip("-")
    return t.replace(".", ",").replace("-", "−")


train = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
y = target(train).to_numpy()
low = (egfr(train) < 60).to_numpy()
acr = (train["UMAUCR"] >= 30).to_numpy()
oof = pd.read_csv(ROOT / "analytics" / "phase_a" / "oof_predictions.csv")
oof = oof[oof["feature_set"] == "main"]
P = {}
for m, d in oof.groupby("model"):
    p = np.full(len(train), np.nan)
    p[d["row"].to_numpy()] = d["probability"].to_numpy()
    P[m] = p
crit = pd.read_csv(RES / "s41_criteri.csv")
prev = y.mean()

# ---------- Figura 4.1: ROC e PR ----------
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.9))
for m in ORDER:
    fpr, tpr, _ = roc_curve(y, P[m])
    auc = crit.query("modello == @m and criterio == 'composito'").auroc.item()
    a.plot(fpr, tpr, color=C[m], lw=1.6, label=f"{NOMI[m]}  ({n(auc)})")
    pr, rc, _ = precision_recall_curve(y, P[m])
    b.plot(rc, pr, color=C[m], lw=1.6, label=NOMI[m])
a.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="Maggioranza  (0,500)")
a.axhline(0.9, ls=":", color=MUTED, lw=1)
a.text(0.02, 0.915, "sensibilità 0,90", ha="left", va="bottom", color=MUTED, fontsize=8)
a.set(xlabel="1 − specificità", ylabel="Sensibilità", xlim=(0, 1), ylim=(0, 1.02))
a.legend(loc="lower right", fontsize=8, title="AUROC", title_fontsize=8)
b.axhline(prev, ls="--", color=MUTED, lw=1)
b.text(0.99, prev - 0.015, f"prevalenza {n(prev, 3)}", ha="right", va="top", color=MUTED, fontsize=8)
b.set(xlabel="Sensibilità (recall)", ylabel="Precisione", xlim=(0, 1), ylim=(0, 0.8))
b.legend(loc="upper right", fontsize=8)
a.text(-0.12, 1.04, "A", transform=a.transAxes, fontweight="bold", fontsize=11)
b.text(-0.12, 1.04, "B", transform=b.transAxes, fontweight="bold", fontsize=11)
fmt(a), fmt(b)
salva(fig, "fig4_1_roc_pr")

# ---------- Figura 4.2: i due criteri ----------
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.55})
masks = {"composito": np.ones(len(y), bool), "sola_albuminuria": (acr & ~low) | (y == 0),
         "egfr_sotto_60": low | (y == 0)}
for k, (lab, col) in CRIT.items():
    mk = masks[k]
    fpr, tpr, _ = roc_curve(y[mk], P["random_forest"][mk])
    r = crit.query("modello == 'random_forest' and criterio == @k").iloc[0]
    a.plot(fpr, tpr, color=col, lw=1.7, label=f"{lab.split(' (')[0]}  {n(r.auroc)} ({r.positivi})")
a.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1)
a.set(xlabel="1 − specificità", ylabel="Sensibilità", xlim=(0, 1), ylim=(0, 1.02))
a.legend(loc="lower right", fontsize=7.5, title="Random Forest: AUROC (positivi)", title_fontsize=8)
fmt(a)

off = {"composito": 0.22, "sola_albuminuria": 0.0, "egfr_sotto_60": -0.22}
for i, m in enumerate(ORDER[::-1]):
    for k, (lab, col) in CRIT.items():
        r = crit.query("modello == @m and criterio == @k").iloc[0]
        yy = i + off[k]
        b.plot([r.ic_basso, r.ic_alto], [yy, yy], color=col, lw=2, solid_capstyle="round")
        b.plot(r.auroc, yy, "o", color=col, ms=6, mec="white", mew=1.2,
               label=lab if i == 0 else None)
b.set_yticks(range(len(ORDER)), [NOMI[m] for m in ORDER[::-1]])
b.set_xlim(0.6, 0.92)
b.set_xlabel("AUROC con intervallo al 95% (DeLong)")
b.grid(axis="y", visible=False)
b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
h, l = b.get_legend_handles_labels()
b.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.5)
a.text(-0.12, 1.04, "A", transform=a.transAxes, fontweight="bold", fontsize=11)
b.text(-0.36, 1.04, "B", transform=b.transAxes, fontweight="bold", fontsize=11)
salva(fig, "fig4_2_criteri")

# ---------- Figura 4.3: calibrazione ----------
cur = pd.read_csv(ROOT / "analytics" / "quality" / "evaluation" / "calibration_curves.csv")
bins = pd.read_csv(ROOT / "analytics" / "quality" / "evaluation" / "calibration_bins.csv")
cal = pd.read_csv(ROOT / "analytics" / "quality" / "evaluation" / "calibration.csv")
fig, axs = plt.subplots(1, 4, figsize=(10, 2.9), sharey=True)
for ax, m in zip(axs, ORDER):
    c = cur.query("group == 'tutti' and model == @m").sort_values("predicted")
    bn = bins.query("group == 'tutti' and model == @m")
    s = cal.query("group == 'tutti' and model == @m").iloc[0]
    ax.fill_between(c.predicted, c.low, c.high, color=C[m], alpha=0.18, lw=0)
    ax.plot(c.predicted, c.observed, color=C[m], lw=1.6)
    ax.plot(bn.predicted, bn.observed, "o", color=C[m], ms=4, mec="white", mew=0.8)
    ax.plot([0, 0.6], [0, 0.6], ls="--", color=MUTED, lw=1)
    ax.set(xlim=(0, 0.6), ylim=(0, 0.6), xlabel="Probabilità stimata")
    ax.set_title(NOMI[m], fontsize=9, color=INK)
    ax.text(0.03, 0.57, f"pendenza {n(s.slope, 2)}\nintercetta {n(s.intercept, 2)}",
            va="top", fontsize=7.5, color=INK)
    fmt(ax)
axs[0].set_ylabel("Frequenza osservata")
salva(fig, "fig4_3_calibrazione")
print("figure in", FIG)
