"""Capitolo 4, sezioni 4.2-4.4: figure in stile uniforme dai CSV già calcolati (nessun riaddestramento,
test set non letto). Sostituiscono le figure delle Fasi A, B, E che avevano titoli interni con commenti
e punti decimali. Output in docs/analytics/capitolo4/ (PDF + PNG).
  fig4_4_livelli        probabilità media e sensibilità per livello KDIGO (Fase A)
  fig4_5_bilanciamento  sensibilità a 0,5, casi gravi a sensibilità 0,90, probabilità media (Fase B)
  fig4_6_esplorativi    differenza di AUROC dalla Random Forest per i 29 candidati (Fasi D ed E)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "analytics"
FIG = ROOT / "docs" / "analytics" / "capitolo4"
FIG.mkdir(parents=True, exist_ok=True)

C = {"lr_scored": "#2a78d6", "lr_penalized": "#eb6834", "random_forest": "#1baf7a", "xgboost": "#eda100"}
NOMI = {"lr_scored": "Logistica SCORED", "lr_penalized": "Logistica penalizzata",
        "random_forest": "Random Forest", "xgboost": "XGBoost"}
ORDER = list(C)
MARK = {"lr_scored": "o", "lr_penalized": "s", "random_forest": "D", "xgboost": "^"}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e4e4"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
PREV = 0.0977


def virg(d):
    return FuncFormatter(lambda v, _: f"{v:.{d}f}".replace(".", ",").replace("-", "−"))


def salva(fig, nome):
    fig.savefig(FIG / f"{nome}.pdf")
    fig.savefig(FIG / f"{nome}.png")
    plt.close(fig)


def lettera(ax, s, x=-0.14):
    ax.text(x, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=11)


# ---------------- Figura: livelli KDIGO ----------------
LIV = ["basso", "moderato", "alto", "molto alto"]
lv = pd.read_csv(A / "phase_a/evaluation/q2_levels.csv").query("feature_set == 'main' and model != 'dummy'")
se = pd.read_csv(A / "phase_a/evaluation/q3_sensitivity.csv").query("feature_set == 'main'")
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.8))
for j, m in enumerate(ORDER):
    d = lv[lv.model == m].set_index("level").loc[LIV]
    x = np.arange(4) + (j - 1.5) * 0.09
    a.errorbar(x, d.mean_probability, yerr=[d.mean_probability - d.low, d.high - d.mean_probability],
               color=C[m], marker=MARK[m], ms=5, lw=1.4, capsize=0, label=NOMI[m])
    s = se[se.model == m].set_index("level").loc[LIV[1:]]
    x = np.arange(3) + (j - 1.5) * 0.12
    b.errorbar(x, s.sensitivity, yerr=[s.sensitivity - s.low, s.high - s.sensitivity], color=C[m],
               marker=MARK[m], ms=5, lw=0, elinewidth=1.4, capsize=0, label=NOMI[m])
a.axhline(PREV, ls="--", color=MUTED, lw=1)
a.text(3.35, PREV - 0.006, "prevalenza", ha="right", va="top", color=MUTED, fontsize=8)
a.set_xticks(range(4), ["Basso\n(3.925)", "Moderato\n(354)", "Alto\n(50)", "Molto alto\n(21)"])
a.set_ylabel("Probabilità media stimata")
a.yaxis.set_major_formatter(virg(2))
a.legend(loc="upper left", fontsize=8)
b.axhline(0.9, ls=":", color=MUTED, lw=1)
b.set_xticks(range(3), ["Moderato\n(354)", "Alto\n(50)", "Molto alto\n(21)"])
b.set_ylabel("Sensibilità alla soglia")
b.set_ylim(0.6, 1.0)
b.yaxis.set_major_formatter(virg(2))
lettera(a, "A"), lettera(b, "B")
salva(fig, "fig4_4_livelli")

# ---------------- Figura: bilanciamento ----------------
TEC = ["none", "class_weight", "level_weight", "undersampling", "oversampling", "smote_nc", "smote_nc_level",
       "ctgan", "ctgan_level"]
TNOME = {"none": "Nessuna correzione", "class_weight": "Pesi di classe", "level_weight": "Pesi per livello",
         "undersampling": "Sottocampionamento", "oversampling": "Sovracampionamento", "smote_nc": "SMOTE-NC",
         "smote_nc_level": "SMOTE-NC per livello", "ctgan": "CTGAN", "ctgan_level": "CTGAN per livello"}
E = A / "phase_b/evaluation"
nv = pd.read_csv(E / "naive.csv").query("model != 'dummy'")
pe = pd.read_csv(E / "primary_endpoint.csv")
cal = pd.read_csv(E / "calibration.csv").query("model != 'dummy' and probabilities == 'grezza'")
fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.0), sharey=True)
y = np.arange(len(TEC))[::-1]
pannelli = [(nv, "recall", "Sensibilità alla soglia 0,5", (0, 1)),
            (pe, "detected", "Casi gravi trovati su 71", (55, 71)),
            (cal, "mean_probability", "Probabilità media stimata", (0, 0.6))]
for ax, (df, col, lab, lim) in zip(axs, pannelli):
    for j, m in enumerate(ORDER):
        d = df[df.model == m].set_index("technique").loc[TEC]
        ax.scatter(d[col], y + (1.5 - j) * 0.16, color=C[m], marker=MARK[m], s=26, edgecolor="white", lw=0.6, zorder=3, label=NOMI[m])
    ax.axhspan(y[0] - 0.45, y[0] + 0.45, color="#f2f2f2", zorder=0)
    ax.set_xlim(*lim)
    ax.set_xlabel(lab)
    ax.grid(axis="y", visible=False)
axs[0].xaxis.set_major_formatter(virg(1))
axs[2].xaxis.set_major_formatter(virg(1))
axs[2].axvline(PREV, ls="--", color=MUTED, lw=1)
axs[2].text(PREV + 0.01, y[-1] - 0.35, "prevalenza", color=MUTED, fontsize=8)
axs[0].set_yticks(y, [TNOME[t] for t in TEC])
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.55, -0.11))
for ax, s in zip(axs, "ABC"):
    lettera(ax, s, -0.06)
salva(fig, "fig4_5_bilanciamento")

# ---------------- Figura: modelli esplorativi ----------------
CN = {"ensemble_mean": "Media dei tre riferimenti", "xgboost_native_nan": "XGBoost, mancanti nativi",
      "xgboost_extended": "XGBoost, spazio allargato", "target_decomposition": "Bersaglio scomposto",
      "catboost": "CatBoost", "lightgbm": "LightGBM", "ebm": "EBM", "tabpfn": "TabPFN v2",
      "xgboost_no_pruner": "XGBoost senza interruzione", "lr_all_scaled": "Logistica tutta standardizzata",
      "tri_ensemble_top21": "Tri-ensemble su 21 variabili", "extra_trees": "Extra Trees",
      "hist_gb": "Gradient boosting a istogrammi", "svm_rbf": "SVM a kernel RBF", "knn": "k vicini",
      "naive_bayes": "Naive Bayes", "lda": "Analisi discriminante lineare",
      "qda": "Analisi discriminante quadratica", "mlp": "Rete neurale MLP", "adaboost": "AdaBoost",
      "spline_lr": "Logistica su spline", "lr_interactions": "Logistica con interazioni",
      "combinato_lgbm": "ACR ed eGFR continui, LightGBM",
      "combinato_lgbm_etero": "ACR ed eGFR continui, scala per soggetto",
      "combinato_mlp": "ACR ed eGFR continui, rete neurale", "margine_kdigo": "Margine KDIGO",
      "stacking": "Stacking", "continuous_target": "Bersaglio continuo (ACR)", "rank_mean": "Media dei ranghi"}
d1 = pd.read_csv(A / "phase_d/comparison.csv")
ct = pd.read_csv(A / "phase_d/continuous_target/comparison.csv").query("reference == 'random_forest'")
d1 = pd.concat([d1, ct[["candidate", "reference", "difference", "low", "high", "p_holm"]]])
d2 = pd.read_csv(A / "phase_e/comparison.csv").query("metric == 'auc'")
cmp = pd.concat([d1.assign(serie=1), d2.assign(serie=2)])[["candidate", "difference", "low", "high", "p_holm", "serie"]]
cmp = cmp.sort_values("difference").reset_index(drop=True)
cmp.to_csv(ROOT / "analisi_impatto/04_esperimenti/capitolo4/s44_candidati.csv", index=False)
fig, ax = plt.subplots(figsize=(7.2, 7.4))
for i, r in cmp.iterrows():
    col = "#2a78d6" if r.serie == 1 else "#eb6834"
    ax.plot([r.low, r.high], [i, i], color=col, lw=1.8, solid_capstyle="round")
    ax.plot(r.difference, i, "o", color=col, ms=5, mec="white", mew=0.8)
ax.axvline(0, color=INK, lw=1)
ax.axvline(0.01, color=MUTED, lw=1, ls="--")
ax.set_yticks(range(len(cmp)), [CN[c] for c in cmp.candidate])
ax.set_ylim(-0.7, len(cmp) - 0.3)
ax.set_xlabel("Differenza di AUROC dalla Random Forest")
ax.xaxis.set_major_formatter(virg(2))
ax.grid(axis="y", visible=False)
ax.plot([], [], "o-", color="#2a78d6", label="Prima serie (12 candidati)")
ax.plot([], [], "o-", color="#eb6834", label="Seconda serie (17 candidati)")
ax.plot([], [], ls="--", color=MUTED, label="Soglia di miglioramento")
ax.legend(loc="upper left", fontsize=8)
salva(fig, "fig4_6_esplorativi")
print(cmp.round(4).to_string())
