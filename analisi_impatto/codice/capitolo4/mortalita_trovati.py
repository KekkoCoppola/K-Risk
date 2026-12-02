"""Mortalità dei casi trovati in più dal modello trasportato in NHANES. PREDITTIVO per la selezione.

Modello: RF a 14 variabili stimata sui 4.350 Jinuo e applicata a NHANES senza riaddestramento
(identica al punto 6B). Selezione a parità di esami con la regola R-a. Confronti V1 (positivi) e
V2 (tutti i selezionati): solo modello contro solo regola, Cox aggiustato per età e sesso, per causa.
Output: solo statistiche aggregate.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "analisi_impatto" / "codice" / "confine_ai"))
import punto4_nhanes as p4  # noqa: E402
import punto6_nonsup_e_validazione as p6  # noqa: E402

OUT = ROOT / "analisi_impatto" / "04_esperimenti" / "capitolo4"
CAUSE = {"Tutte le cause": None, "Cuore": [1], "Cerebrovascolari": [5], "Diabete": [7],
         "Malattie renali": [9], "Tumori": [2], "Incidenti (controllo negativo)": [4]}

Xj, yj, _ = p6.jinuo_comuni()
model = p6.rf().fit(Xj.to_numpy(), yj)
d, _ = p4.load()
s = model.predict_proba(p6.nhanes_comuni(d).to_numpy())[:, 1]
y = d["y"].to_numpy()
rule = (d["diab_noto"].eq(1) | d["iper_nota"].eq(1)).to_numpy()
tiebreak = np.random.default_rng(p4.SEED).permutation(len(d))
sel = np.asarray(p4.p0.select_at_parity(s, np.zeros(len(d), int), rule, tiebreak), bool)

# controllo: deve riprodurre il +410 del punto 6B
diff = int((sel & (y == 1)).sum() - (rule & (y == 1)).sum())
print("selezionati", int(sel.sum()), "regola", int(rule.sum()), "diff positivi", diff)
assert sel.sum() == rule.sum() and diff == 410, diff

solo_m, solo_r = sel & ~rule, rule & ~sel
gruppi = {"V1 positivi KDIGO": (solo_m & (y == 1), solo_r & (y == 1)),
          "V2 tutti i selezionati": (solo_m, solo_r)}

rows, desc = [], []
for g, (a, b) in gruppi.items():
    sub = d[a | b].copy()
    ind = a[a | b].astype(float)
    for nome, mask in [("solo modello", a), ("solo regola", b)]:
        dd = d[mask]
        desc.append({"confronto": g, "gruppo": nome, "n": int(mask.sum()), "morti": int(dd["morte"].sum()),
                     "eta_mediana": float(dd["RIDAGEYR"].median()),
                     "quota_donne": float(dd["female"].mean()),
                     "followup_mediano_mesi": float(dd["permth"].median()),
                     "morti_cuore_o_cerebro": int((dd["mortstat"].eq(1) & dd["ucod"].isin([1, 5])).sum())})
    for causa, cod in CAUSE.items():
        e = sub["morte"].to_numpy() if cod is None else \
            (sub["mortstat"].eq(1) & sub["ucod"].isin(cod)).astype(int).to_numpy()
        m = p4.cox(np.column_stack([ind, sub["RIDAGEYR"], sub["female"].astype(float)]), sub["t"].to_numpy(), e)
        b0, se = m["b"][0], m["se"][0]
        rows.append({"confronto": g, "causa": causa, "morti_solo_modello": int(e[ind == 1].sum()),
                     "morti_solo_regola": int(e[ind == 0].sum()), "HR": np.exp(b0),
                     "ic_basso": np.exp(b0 - 1.96 * se), "ic_alto": np.exp(b0 + 1.96 * se),
                     "solo_descrittivo": bool(e.sum() < 30)})

desc, res = pd.DataFrame(desc), pd.DataFrame(rows)
desc.to_csv(OUT / "M1_descrizione_gruppi.csv", index=False)
res.to_csv(OUT / "M2_hr_per_causa.csv", index=False)
pd.set_option("display.width", 200)
print(desc.round(3).to_string(index=False))
print(res.round(3).to_string(index=False))
