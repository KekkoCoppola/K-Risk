"""Capitolo 4, sezione 4.1: AUROC dei 4 modelli della Fase A sui due criteri KDIGO separati.

Analisi predittiva (nessuna variabile renale fra i predittori): si riusano le previsioni
out-of-fold della Fase A (insieme principale), senza riaddestrare nulla.
Per ogni modello:
  - composito: tutti i 4.350 soggetti (controllo: deve coincidere con la Fase A);
  - eGFR < 60: soggetti con eGFR < 60 (qualunque ACR) contro i negativi KDIGO;
  - sola albuminuria: ACR >= 30 con eGFR >= 60 contro i negativi KDIGO.
Stessa definizione "contro i negativi" della Fase E. Output: solo statistiche aggregate.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.data.kidney import egfr, target  # noqa: E402
from src.models.evaluation import delong  # noqa: E402

OUT = ROOT / "analisi_impatto" / "04_esperimenti" / "capitolo4"
OUT.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
oof = pd.read_csv(ROOT / "analytics" / "phase_a" / "oof_predictions.csv")
oof = oof[oof["feature_set"] == "main"]

y = target(train).to_numpy()
low_egfr = (egfr(train) < 60).to_numpy()
high_acr = (train["UMAUCR"] >= 30).to_numpy()
assert y.sum() == 425, y.sum()

groups = {
    "composito": np.ones(len(train), bool),
    "egfr_sotto_60": low_egfr | (y == 0),
    "sola_albuminuria": (high_acr & ~low_egfr) | (y == 0),
}

rows = []
for model, d in oof.groupby("model"):
    if model == "dummy":
        continue
    p = np.full(len(train), np.nan)
    p[d["row"].to_numpy()] = d["probability"].to_numpy()
    assert not np.isnan(p).any()
    for name, mask in groups.items():
        yy = y[mask]
        auc, lo, hi = delong(yy, p[mask])
        rows.append(dict(modello=model, criterio=name, positivi=int(yy.sum()),
                         negativi=int((yy == 0).sum()), auroc=auc, ic_basso=lo, ic_alto=hi))

res = pd.DataFrame(rows)
res.to_csv(OUT / "s41_criteri.csv", index=False)
print(res.round(4).to_string(index=False))
