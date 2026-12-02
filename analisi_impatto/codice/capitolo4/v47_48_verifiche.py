"""Capitolo 4, sezioni 4.7 e 4.8: verifica dei numeri in due passi (CAP4-07, CAP4-08).

4.7 [PREDITTIVO, test del 22/09/2026] Il test resta chiuso: NON si leggono né il file del test né le
    previsioni per soggetto. Secondo passo = incrocio dei CSV aggregati fra loro, con RUN.json, con la
    configurazione e con le stime out-of-fold, più la ricostruzione aritmetica dei criteri (A)-(E).
4.8 [PREDITTIVO, NHANES] Ricalcolo indipendente con codice proprio: caratteristiche costruite qui dal
    training e dal caricatore NHANES del progetto, modelli stimati una volta sui 4.350 del training e
    applicati a NHANES senza riaddestramento, selezione a parità di esami, DeLong e Cox propri.
Uscita: analisi_impatto/04_esperimenti/capitolo4/v47_48_verifiche.csv (solo aggregati).
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import optimize, stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analisi_impatto" / "codice" / "confine_ai"))
from src.data import kidney  # noqa: E402
import punto4_nhanes as p4  # noqa: E402  (solo il caricatore dei dati NHANES e load_scores per i fold)

warnings.filterwarnings("ignore")
SEED = 42
TEST = ROOT / "analytics" / "test"
RUN1 = TEST / "run_1"
EXP = ROOT / "analisi_impatto" / "04_esperimenti"
OUT = EXP / "capitolo4" / "v47_48_verifiche.csv"
REAL = ["lr_scored", "lr_penalized", "random_forest", "xgboost"]
righe = []


def registra(sezione, numero, fonte, filtro, file, ricalcolo, tol=None, esito=None):
    if esito is None:
        if isinstance(file, str) or isinstance(ricalcolo, str):
            esito = "OK" if str(file) == str(ricalcolo) else "DIVERSO"
        else:
            esito = "OK" if abs(float(file) - float(ricalcolo)) <= (tol if tol is not None else 1e-9) else "DIVERSO"
    righe.append({"sezione": sezione, "numero": numero, "fonte": fonte, "filtro": filtro,
                  "valore_file": file, "valore_ricalcolato": ricalcolo, "esito": esito})


# =====================================================================================  4.7
cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))["final_test"]
run = json.loads((TEST / "RUN.json").read_text(encoding="utf-8"))["runs"]
registra("4.7", "esecuzioni del test", "RUN.json", "runs", len(run), 1)
registra("4.7", "test ancora chiuso", "config.yaml", "final_test.authorized", str(cfg["authorized"]), "False")
c = run[0]["counts"]
for k, v in cfg["expected"].items():
    registra("4.7", f"conteggio {k}", "RUN.json contro config.yaml", "counts / final_test.expected", c[k], v, 0)

disc = pd.read_csv(RUN1 / "q1_discrimination.csv")
fa = disc[disc.technique == "fase_a"].set_index(["model", "group"])
registra("4.7", "soggetti del test", "q1_discrimination", "fase_a, tutti", fa.loc[("random_forest", "tutti"), "n"], c["n"], 0)
registra("4.7", "positivi del test", "q1_discrimination", "fase_a, tutti", fa.loc[("random_forest", "tutti"), "positives"], c["positives"], 0)
registra("4.7", "diabetici del test", "q1_discrimination", "fase_a, diabetici", fa.loc[("random_forest", "diabetici"), "n"], c["diabetici"], 0)
registra("4.7", "non diabetici", "q1_discrimination", "fase_a, non diabetici", fa.loc[("random_forest", "non diabetici"), "n"],
         c["n"] - c["diabetici"], 0)
# (A) AUROC test contro OOF
oof = pd.read_csv(ROOT / "analytics/phase_a/evaluation/q1_discrimination.csv")
oof = oof[oof.feature_set == "main"].set_index("model")
dentro = 0
for m in REAL:
    lo, hi, auc = fa.loc[(m, "tutti"), ["auc_low", "auc_high", "auc"]]
    registra("4.7", f"AUROC test {m}", "q1_discrimination", "fase_a, tutti", round(auc, 3), round(auc, 3), 0,
             esito="solo lettura")
    registra("4.7", f"IC AUROC test {m}", "q1_discrimination", "fase_a, tutti, DeLong", f"{lo:.3f}-{hi:.3f}",
             f"{auc - 1.96 * fa.loc[(m, 'tutti'), 'auc_se']:.3f}-{auc + 1.96 * fa.loc[(m, 'tutti'), 'auc_se']:.3f}")
    dentro += int(lo <= oof.loc[m, "auc"] <= hi)
    registra("4.7", f"OOF dentro IC test {m}", "phase_a q1 + test q1", "main / fase_a tutti",
             round(oof.loc[m, "auc"], 3), f"{'dentro' if lo <= oof.loc[m, 'auc'] <= hi else 'fuori'}", esito="descrittivo")
cl = pd.read_csv(RUN1 / "claims.csv").set_index("claim")
registra("4.7", "(A) modelli con OOF dentro IC", "claims + ricostruzione", "A", cl.loc["A", "verdict"],
         "non contraddetta" if dentro >= cfg["claims"]["min_models"] else "contraddetta")
registra("4.7", "(A) numero di modelli dentro", "ricostruzione", "A", 3, dentro, 0)
# soglia congelata: la soglia del test è quella della validazione incrociata
cut = pd.read_csv(ROOT / "analytics/phase_a/evaluation/cutpoints.csv").query("feature_set == 'main'").set_index("model")
op = pd.read_csv(RUN1 / "q1_operating_points.csv")
opa = op[op.technique == "fase_a"].set_index(["model", "group"])
for m in REAL:
    registra("4.7", f"soglia congelata {m}", "q1_operating_points contro cutpoints OOF", "fase_a, tutti",
             opa.loc[(m, "tutti"), "threshold"], cut.loc[m, "threshold"], 1e-12)
    rec, alert = opa.loc[(m, "tutti"), ["recall", "alert_rate"]]
    registra("4.7", f"sensibilità test {m} (×142 intero)", "q1_operating_points", "fase_a, tutti",
             round(rec, 3), round(round(rec * 142) / 142, 3), 0.0005)
    registra("4.7", f"quota esaminata test {m} (×1451 intero)", "q1_operating_points", "fase_a, tutti",
             round(alert, 3), round(round(alert * 1451) / 1451, 3), 0.0005)
    registra("4.7", f"IC sensibilità {m}", "q1_operating_points", "fase_a, tutti",
             f"{opa.loc[(m, 'tutti'), 'recall_low']:.3f}-{opa.loc[(m, 'tutti'), 'recall_high']:.3f}", "", esito="solo lettura")
    registra("4.7", f"IC quota {m}", "q1_operating_points", "fase_a, tutti",
             f"{opa.loc[(m, 'tutti'), 'alert_rate_low']:.3f}-{opa.loc[(m, 'tutti'), 'alert_rate_high']:.3f}", "", esito="solo lettura")
# (B) casi gravi
pc = pd.read_csv(RUN1 / "primary_comparison.csv")
registra("4.7", "casi gravi nel test", "primary_comparison contro RUN.json", "severe_n", int(pc.severe_n.iloc[0]),
         c["alto"] + c["molto alto"], 0)
net = pc.gained - pc.lost
registra("4.7", "(B) coerenza guadagnati−persi", "primary_comparison", "detected − detected_none",
         int((pc.detected - pc.detected_none - net).abs().max()), 0, 0)
registra("4.7", "(B) differenza minima", "primary_comparison", "gained − lost", int(net.min()), -2, 0)
registra("4.7", "(B) differenza massima", "primary_comparison", "gained − lost", int(net.max()), 2, 0)
registra("4.7", "(B) p corretta minima", "primary_comparison", "p_holm", pc.p_holm.min(), 1.0, 1e-12)
registra("4.7", "(B) esito", "claims + ricostruzione", "B", cl.loc["B", "verdict"],
         "contraddetta" if ((pc.p_holm < 0.05) & (pc.gained > pc.lost)).any() else "non contraddetta")
registra("4.7", "(B) casi gravi trovati senza correzione", "primary_comparison", "detected_none per modello",
         ", ".join(f"{m} {int(pc[pc.model == m].detected_none.iloc[0])}" for m in REAL), "", esito="solo lettura")
# (C) allerta fra i diabetici, braccio "none" (protocollo) e fase_a (modelli della tesi)
opn = op[op.technique == "none"].set_index(["model", "group"])
for arm, tab in [("none", opn), ("fase_a", opa)]:
    v = [tab.loc[(m, "diabetici"), "alert_rate"] for m in REAL]
    registra("4.7", f"(C) allerta diabetici, braccio {arm}", "q1_operating_points", f"{arm}, diabetici",
             ", ".join(f"{x:.3f}" for x in v), "", esito="solo lettura")
    registra("4.7", f"(C) modelli ≥ 0,90, braccio {arm}", "ricostruzione", arm, 4, sum(x >= 0.90 for x in v), 0)
    registra("4.7", f"(C) allerta×88 intero, braccio {arm}", "ricostruzione", arm,
             max(abs(x * 88 - round(x * 88)) for x in v), 0, 1e-6)
registra("4.7", "(C) esito", "claims", "C", cl.loc["C", "verdict"], "confermata")
# (D) net benefit ricostruito da tp, fp, n
dc = pd.read_csv(RUN1 / "decision_curve.csv")
dct = dc[(dc.group == "tutti") & dc.model.isin(REAL)].copy()
w = dct.threshold / (1 - dct.threshold)
nb = dct.tp / dct.n - dct.fp / dct.n * w
nb_all = dct.prevalence - (1 - dct.prevalence) * w
registra("4.7", "(D) net benefit ricostruito, scarto massimo", "decision_curve", "tutti, 4 modelli", 0,
         float((nb - dct.net_benefit).abs().max()), 1e-12)
registra("4.7", "(D) net benefit tutti ricostruito", "decision_curve", "tutti", 0, float((nb_all - dct.net_benefit_all).abs().max()), 1e-12)
av = 100 * (dct.net_benefit - dct.net_benefit_all) / w
registra("4.7", "(D) esami evitati ricostruiti", "decision_curve", "tutti", 0, float((av - dct.avoided_per_100).abs().max()), 1e-9)
registra("4.7", "(D) tp+fn = positivi", "decision_curve", "tutti", 142, int((dct.tp + dct.fn).max()), 0)
d_ut = dct[np.isclose(dct.threshold, 0.07) | np.isclose(dct.threshold, 0.10)]
registra("4.7", "(D) modelli sopra entrambe a 0,07 e 0,10", "decision_curve", "beats_both", 4,
         int(d_ut.groupby("model").beats_both.all().sum()), 0)
for t in [0.07, 0.10]:
    r = dct[(dct.model == "random_forest") & np.isclose(dct.threshold, t)].iloc[0]
    registra("4.7", f"RF esami evitati ogni 100 a {t}", "decision_curve", "tutti, random_forest",
             round(r.avoided_per_100, 1), round(100 * (r.net_benefit - r.net_benefit_all) / (t / (1 - t)), 1), 0.05)
    registra("4.7", f"RF esami eseguiti a {t}", "decision_curve", "tutti, random_forest", int(r.tests), int(r.tp + r.fp), 0)
    rr = dct[np.isclose(dct.threshold, t)]
    registra("4.7", f"esami evitati 4 modelli a {t}", "decision_curve", "tutti",
             f"{rr.avoided_per_100.min():.1f}-{rr.avoided_per_100.max():.1f}", "", esito="solo lettura")
registra("4.7", "(D) esito", "claims", "D", cl.loc["D", "verdict"], "confermata")
# (E) recall a 0,5
nv = pd.read_csv(RUN1 / "naive.csv")
nv = nv[nv.model.isin(REAL)]
rec = nv.groupby("technique").recall.mean()
registra("4.7", "(E) recall medio senza correzione", "naive", "none, 4 modelli", 0.044, round(rec["none"], 3), 0.0005)
princ = ["class_weight", "level_weight", "undersampling", "oversampling", "smote_nc", "smote_nc_level"]
registra("4.7", "(E) recall medio tecniche, minimo", "naive", "6 tecniche", 0.403, round(rec[princ].min(), 3), 0.0005)
registra("4.7", "(E) recall medio tecniche, massimo", "naive", "6 tecniche", 0.646, round(rec[princ].max(), 3), 0.0005)
registra("4.7", "(E) recall×142 intero", "naive", "tutte", 0, float((nv.recall * 142 - (nv.recall * 142).round()).abs().max()), 1e-6)
registra("4.7", "(E) esito", "claims", "E", cl.loc["E", "verdict"],
         "confermata" if all(rec[t] > rec["none"] for t in princ) else "non confermata")
registra("4.7", "RF recall a 0,5 senza correzione", "naive", "fase_a, random_forest",
         nv[(nv.technique == "fase_a") & (nv.model == "random_forest")].recall.iloc[0], 0.0, 0)
registra("4.7", "nota bracci", "q1_discrimination", "none contro fase_a, xgboost",
         f"{disc[(disc.technique == 'none') & (disc.model == 'xgboost') & (disc.group == 'tutti')].auc.iloc[0]:.4f} vs "
         f"{fa.loc[('xgboost', 'tutti'), 'auc']:.4f}", "XGBoost del braccio none = Fase B; altri tre identici",
         esito="descrittivo")


# =====================================================================================  4.8
def placements(y, s):
    pos, neg = s[y == 1], s[y == 0]
    allr = stats.rankdata(np.concatenate([pos, neg]))
    v10 = (allr[:len(pos)] - stats.rankdata(pos)) / len(neg)          # per positivo
    v01 = 1 - (allr[len(pos):] - stats.rankdata(neg)) / len(pos)      # per negativo
    return v10, v01


def delong_auc(y, s):
    v10, v01 = placements(y, s)
    auc = v10.mean()
    se = np.sqrt(v10.var(ddof=1) / len(v10) + v01.var(ddof=1) / len(v01))
    return auc, auc - 1.96 * se, auc + 1.96 * se


def delong_diff(y, s1, s2):
    a10, a01 = placements(y, s1)
    b10, b01 = placements(y, s2)
    s10 = np.cov(np.vstack([a10, b10]))
    s01 = np.cov(np.vstack([a01, b01]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / len(a10) + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / len(a01)
    d = a10.mean() - b10.mean()
    se = np.sqrt(var)
    return d, d - 1.96 * se, d + 1.96 * se, 2 * stats.norm.sf(abs(d) / se)


def cox_breslow(X, t, e):
    """Cox con pareggi di Breslow, massima verosimiglianza parziale (scipy), errori dall'hessiana."""
    o = np.argsort(-t, kind="mergesort")
    X, t, e = X[o], t[o], e[o]
    X = (X - X.mean(0))
    last = np.searchsorted(-t, -t, side="right") - 1   # insieme a rischio: tutti con tempo >= t_i

    def nll(b):
        eta = X @ b
        r = np.exp(eta - eta.max())
        lse = np.log(np.cumsum(r)[last]) + eta.max()
        return -np.sum(e * (eta - lse))

    def grad_hess(b):
        eta = X @ b
        r = np.exp(eta - eta.max())
        c0 = np.cumsum(r)[last]
        c1 = np.cumsum(r[:, None] * X, 0)[last]
        c2 = np.cumsum(r[:, None, None] * X[:, :, None] * X[:, None, :], 0)[last]
        m = c1 / c0[:, None]
        g = -np.sum(e[:, None] * (X - m), 0)
        H = np.sum(e[:, None, None] * (c2 / c0[:, None, None] - m[:, :, None] * m[:, None, :]), 0)
        return g, H

    res = optimize.minimize(nll, np.zeros(X.shape[1]), jac=lambda b: grad_hess(b)[0], method="BFGS",
                            options={"gtol": 1e-8, "maxiter": 500})
    _, H = grad_hess(res.x)
    return res.x, np.sqrt(np.diag(np.linalg.inv(H)))


dj = pd.read_csv(ROOT / "data/processed/train.csv", low_memory=False)
Xj = pd.DataFrame({
    "eta": dj["Age"], "female": kidney.is_female(dj).astype(float), "BMI": dj["BMI"], "girovita": dj["waist1"],
    "PAS": dj["Bpsys"], "PAD": dj["Bpdia"], "HbA1c": dj["HbA1c"], "glicemia": dj["FPG"], "TG": dj["TG"],
    "HDL": dj["HDL"], "acido_urico": dj["SUA"], "emoglobina": dj["HGB"],
    "diabete": dj["DM"].eq(1).astype(float), "ipertensione": dj["HypertenHis"].fillna(0).eq(1).astype(float)}).astype(float)
yj = kidney.target(dj).to_numpy()
d, _ = p4.load()
Xn = pd.DataFrame({
    "eta": d["RIDAGEYR"], "female": d["female"].astype(float), "BMI": d["BMXBMI"], "girovita": d["BMXWAIST"],
    "PAS": d["SBP"], "PAD": d["DBP"], "HbA1c": d["LBXGH"], "glicemia": d["LBXGLU"] / 18.016,
    "TG": d["LBXTR"] / 88.57, "HDL": d["LBDHDD"] / 38.67, "acido_urico": d["LBXSUA"] * 59.48,
    "emoglobina": d["LBXHGB"] * 10, "diabete": d["diab_noto"], "ipertensione": d["iper_nota"]})[Xj.columns].astype(float)
y = d["y"].to_numpy()
n = len(d)
registra("4.8", "soggetti NHANES", "registro punto 4", "adulti con ACR, eGFR e mortalità", 34494, n, 0)
registra("4.8", "prevalenza KDIGO NHANES", "P6B (calibrazione)", "prevalenza", 0.17571171797993854, y.mean(), 1e-12)
registra("4.8", "positivi KDIGO NHANES", "ricalcolo", "y=1", "", int(y.sum()), esito="descrittivo")

p6b = pd.read_csv(EXP / "confine_ai/punto6/P6B_validazione_esterna.csv")
cal = pd.read_csv(EXP / "confine_ai/punto6/P6B_calibrazione_e_riferimenti.csv").iloc[0]
tr = p6b[(p6b.strategia.str.startswith("modello Jinuo")) & (p6b.verita == "KDIGO")].iloc[0]
reg = p6b[p6b.strategia == "regola"].iloc[0]

rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=20, n_jobs=-1, random_state=SEED).fit(Xj.to_numpy(), yj)
s = rf.predict_proba(Xn.to_numpy())[:, 1]
rule = (d["diab_noto"].eq(1) | d["iper_nota"].eq(1)).to_numpy()
tie = np.random.default_rng(SEED).permutation(n)
k = int(rule.sum())
sel = np.zeros(n, bool)
sel[np.lexsort((tie, -s))[:k]] = True
pos = y == 1
registra("4.8", "esaminati dalla regola R-a", "P6B", "regola", int(reg.testati), k, 0)
registra("4.8", "positivi trovati dalla regola", "P6B", "regola", int(reg.positivi), int((rule & pos).sum()), 0)
registra("4.8", "positivi trovati dal modello", "P6B", "modello Jinuo, KDIGO", int(tr.positivi), int((sel & pos).sum()), 0)
dd = (sel & pos).astype(int) - (rule & pos).astype(int)
registra("4.8", "ΔN modello − regola", "P6B", "modello Jinuo, KDIGO", int(tr["diff"]), int(dd.sum()), 0)
bs = dd[np.random.default_rng(SEED).integers(0, n, size=(1000, n))].sum(1)
registra("4.8", "IC ΔN basso", "P6B", "bootstrap 1.000", tr.ic_basso, float(np.percentile(bs, 2.5)), 1e-9)
registra("4.8", "IC ΔN alto", "P6B", "bootstrap 1.000", tr.ic_alto, float(np.percentile(bs, 97.5)), 1e-9)
registra("4.8", "ΔN relativo alla regola (%)", "ricalcolo", "410/4300", "", round(100 * dd.sum() / (rule & pos).sum(), 1),
         esito="descrittivo")
registra("4.8", "quota della popolazione esaminata", "ricalcolo", "13788/n", "", round(k / n, 3), esito="descrittivo")
registra("4.8", "positivi ogni 100 esaminati regola / modello", "ricalcolo", "", "",
         f"{100 * (rule & pos).sum() / k:.1f} / {100 * (sel & pos).sum() / k:.1f}", esito="descrittivo")
solo_m, solo_r = sel & ~rule & pos, rule & ~sel & pos
registra("4.8", "positivi trovati da entrambi", "ricalcolo", "", "", int((sel & rule & pos).sum()), esito="descrittivo")
registra("4.8", "positivi trovati solo dal modello", "M1", "V1 solo modello", 697, int(solo_m.sum()), 0)
registra("4.8", "positivi trovati solo dalla regola", "M1", "V1 solo regola", 287, int(solo_r.sum()), 0)
eg_n = (d["eGFR"] < 60).to_numpy()
pd.DataFrame([{"gruppo": g, "positivi": int(mk.sum()), "con_egfr_basso": int((mk & eg_n).sum())}
              for g, mk in [("entrambi", sel & rule & pos), ("solo regola", solo_r), ("solo modello", solo_m)]]
             ).assign(ic_basso=float(np.percentile(bs, 2.5)), ic_alto=float(np.percentile(bs, 97.5))
                      ).to_csv(EXP / "capitolo4" / "v48_figura_parita.csv", index=False)
pb = stats.binomtest(int(solo_m.sum()), int(solo_m.sum() + solo_r.sum()), 0.5).pvalue
registra("4.8", "test esatto sui discordanti (p)", "ricalcolo", "binomiale bilaterale", "", f"{pb:.1e}", esito="descrittivo")
auc_b = delong_auc(y, s)
registra("4.8", "AUROC NHANES modello trasportato", "P6B", "auroc", round(tr.auroc, 3), round(auc_b[0], 3), 0.0005)
registra("4.8", "IC AUROC NHANES", "P6B (bootstrap) contro DeLong", "auroc_ic", tr.auroc_ic,
         f"{auc_b[1]:.3f}–{auc_b[2]:.3f}", esito="metodo diverso")
registra("4.8", "rischio medio predetto", "P6B calibrazione", "rischio_medio_predetto_trasportato",
         round(cal.rischio_medio_predetto_trasportato, 3), round(s.mean(), 3), 0.0005)
# AUROC interna Jinuo con le 14 variabili, stessi fold della Random Forest della Fase A
_, fold = p4.p0.load_scores("phase_a/main/random_forest", len(dj))
oofj = np.zeros(len(dj))
for f in np.unique(fold):
    a, b = fold != f, fold == f
    oofj[b] = RandomForestClassifier(n_estimators=500, min_samples_leaf=20, n_jobs=-1, random_state=SEED).fit(
        Xj[a].to_numpy(), yj[a]).predict_proba(Xj[b].to_numpy())[:, 1]
aj = delong_auc(yj, oofj)
registra("4.8", "AUROC interna Jinuo 14 variabili", "P6B calibrazione", "auroc_interna_jinuo_14var",
         round(cal.auroc_interna_jinuo_14var, 3), round(aj[0], 3), 0.0005)
registra("4.8", "IC AUROC interna", "P6B (bootstrap) contro DeLong", "", cal.auroc_interna_jinuo_ic,
         f"{aj[1]:.3f}–{aj[2]:.3f}", esito="metodo diverso")
# differenze fra le due popolazioni (descrittive, per la lettura)
eg_j = kidney.egfr(dj).to_numpy()
registra("4.8", "età mediana Jinuo / NHANES", "ricalcolo", "train.csv / NHANES", "",
         f"{np.median(dj['Age']):.0f} / {np.median(d['RIDAGEYR']):.0f}", esito="descrittivo")
registra("4.8", "quota di positivi con eGFR < 60, Jinuo / NHANES", "ricalcolo", "y=1", "",
         f"{(eg_j[yj == 1] < 60).mean():.3f} / {(d['eGFR'].to_numpy()[pos] < 60).mean():.3f}", esito="descrittivo")
registra("4.8", "prevalenza eGFR < 60, Jinuo / NHANES", "ricalcolo", "", "",
         f"{(eg_j < 60).mean():.3f} / {(d['eGFR'] < 60).mean():.3f}", esito="descrittivo")
# mortalità dei positivi trovati da uno solo dei due (CAP4-03, V1)
m1 = pd.read_csv(EXP / "capitolo4/M1_descrizione_gruppi.csv").set_index(["confronto", "gruppo"])
m2 = pd.read_csv(EXP / "capitolo4/M2_hr_per_causa.csv").set_index(["confronto", "causa"])
for nome, mask in [("solo modello", solo_m), ("solo regola", solo_r)]:
    sub = d[mask]
    r = m1.loc[("V1 positivi KDIGO", nome)]
    registra("4.8", f"morti {nome}", "M1", "V1", int(r.morti), int(sub["morte"].sum()), 0)
    registra("4.8", f"età mediana {nome}", "M1", "V1", r.eta_mediana, float(sub["RIDAGEYR"].median()), 0)
    registra("4.8", f"quota donne {nome}", "M1", "V1", round(r.quota_donne, 3), round(float(sub["female"].mean()), 3), 0.0005)
    registra("4.8", f"follow-up mediano mesi {nome}", "M1", "V1", r.followup_mediano_mesi, float(sub["permth"].median()), 0)
    registra("4.8", f"quota eGFR < 60 {nome}", "ricalcolo", "V1", "", round(float((sub["eGFR"] < 60).mean()), 3), esito="descrittivo")
both = solo_m | solo_r
sub = d[both]
ind = solo_m[both].astype(float)
for causa, cod in [("Tutte le cause", None), ("Cuore", [1]), ("Tumori", [2])]:
    e = sub["morte"].to_numpy() if cod is None else (sub["mortstat"].eq(1) & sub["ucod"].isin(cod)).astype(int).to_numpy()
    b, se = cox_breslow(np.column_stack([ind, sub["RIDAGEYR"].to_numpy(float), sub["female"].astype(float).to_numpy()]),
                        sub["t"].to_numpy(float), e)
    r = m2.loc[("V1 positivi KDIGO", causa)]
    registra("4.8", f"HR {causa}", "M2", "V1, età e sesso", round(r.HR, 3), round(float(np.exp(b[0])), 3), 0.0015)
    registra("4.8", f"IC HR {causa}", "M2", "V1", f"{r.ic_basso:.2f}–{r.ic_alto:.2f}",
             f"{np.exp(b[0] - 1.96 * se[0]):.2f}–{np.exp(b[0] + 1.96 * se[0]):.2f}")
    registra("4.8", f"morti {causa} solo modello / solo regola", "M2", "V1", f"{int(r.morti_solo_modello)} / {int(r.morti_solo_regola)}",
             f"{int(e[ind == 1].sum())} / {int(e[ind == 0].sum())}")

# filtrazione ridotta (G): modelli stimati sul training, applicati a NHANES
yg_j = (eg_j < 60).astype(int)
yg = (d["eGFR"] < 60).astype(int).to_numpy()
params = [json.loads((EXP / "filtrazione/oof/G/tutte/main" / f"xgboost_outer{i}.json").read_text(encoding="utf-8"))["params"]
          for i in range(5)]
tip = {kk: (int(round(np.median([p[kk] for p in params]))) if isinstance(params[0][kk], int)
            else float(np.median([p[kk] for p in params]))) for kk in params[0]}


def logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=np.inf, max_iter=5000))


C3 = ["eta", "female", "emoglobina", "PAS", "diabete"]
tutte = list(Xj.columns)
spec = {"XGBoost (14 variabili)": (lambda: XGBClassifier(tree_method="hist", eval_metric="logloss", n_jobs=-1,
                                                          random_state=SEED, **tip), tutte),
        "Random Forest (14 variabili, come al punto 6B)": (lambda: make_pipeline(SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=500, min_samples_leaf=20, n_jobs=-1, random_state=SEED)), tutte),
        "logistica (14 variabili)": (logit, tutte), "C3 SCORED-5": (logit, C3),
        "C4 SCORED-5 + SUA": (logit, C3 + ["acido_urico"]), "età + sesso + SUA": (logit, ["eta", "female", "acido_urico"]),
        "C2 età + sesso": (logit, ["eta", "female"])}
P = {nm: fn().fit(Xj[cols].to_numpy(), yg_j).predict_proba(Xn[cols].to_numpy())[:, 1] for nm, (fn, cols) in spec.items()}
t1 = pd.read_csv(EXP / "filtrazione/T1_trasporto_discriminazione.csv")
t1g = t1[t1.bersaglio == "G"].set_index("modello")
registra("4.8", "positivi eGFR < 60 training / NHANES", "T1", "G", f"63 / {int(t1g.positivi_nhanes.iloc[0])}",
         f"{int(yg_j.sum())} / {int(yg.sum())}")
for nm in spec:
    a = delong_auc(yg, P[nm])
    registra("4.8", f"AUROC G {nm}", "T1", "G", round(t1g.loc[nm, "auroc"], 3), round(a[0], 3), 0.0005)
    registra("4.8", f"IC AUROC G {nm}", "T1", "G, DeLong", f"{t1g.loc[nm, 'ic_basso']:.3f}–{t1g.loc[nm, 'ic_alto']:.3f}",
             f"{a[1]:.3f}–{a[2]:.3f}")
eta = Xn["eta"].to_numpy()
for lab, m in [("G, età < 60", eta < 60), ("G, età ≥ 60", eta >= 60)]:
    tt = t1[t1.bersaglio == lab].set_index("modello")
    for nm in ["XGBoost (14 variabili)", "C3 SCORED-5", "C4 SCORED-5 + SUA"]:
        a = delong_auc(yg[m], P[nm][m])
        registra("4.8", f"AUROC {lab} {nm}", "T1", lab, round(tt.loc[nm, "auroc"], 3), round(a[0], 3), 0.0005)
        registra("4.8", f"IC {lab} {nm}", "T1", lab, f"{tt.loc[nm, 'ic_basso']:.3f}–{tt.loc[nm, 'ic_alto']:.3f}",
                 f"{a[1]:.3f}–{a[2]:.3f}")
t2 = pd.read_csv(EXP / "filtrazione/T2_trasporto_confronti.csv")
t2g = t2[t2.bersaglio == "G"].set_index("confronto")
for lab, a_, b_ in [("XGBoost − C3 SCORED-5", "XGBoost (14 variabili)", "C3 SCORED-5"),
                    ("C4 (SCORED-5 + SUA) − C3", "C4 SCORED-5 + SUA", "C3 SCORED-5"),
                    ("Random Forest − C3 SCORED-5", "Random Forest (14 variabili, come al punto 6B)", "C3 SCORED-5"),
                    ("logistica 14 variabili − C3 SCORED-5", "logistica (14 variabili)", "C3 SCORED-5"),
                    ("(età + sesso + SUA) − C2 età + sesso", "età + sesso + SUA", "C2 età + sesso")]:
    dlt = delong_diff(yg, P[a_], P[b_])
    r = t2g.loc[lab]
    registra("4.8", f"ΔAUROC {lab}", "T2", "G", round(r.diff_auroc, 3), round(dlt[0], 3), 0.0005)
    registra("4.8", f"IC ΔAUROC {lab}", "T2", "G, DeLong appaiato", f"{r.ic_basso:.3f}/{r.ic_alto:.3f}",
             f"{dlt[1]:.3f}/{dlt[2]:.3f}")
    registra("4.8", f"p ΔAUROC {lab}", "T2", "G", f"{r.p:.1e}", f"{dlt[3]:.1e}",
             esito="OK" if (r.p < 1e-4 and dlt[3] < 1e-4) or abs(r.p - dlt[3]) < 1e-3 else "DIVERSO")
# casi trovati esaminando il 5, 10, 20% con il punteggio più alto
t5 = pd.read_csv(EXP / "filtrazione/T5_trasporto_parita_di_esami.csv")
t5g = t5[t5.bersaglio == "G"].set_index("quota")
rng = np.random.default_rng(12345)  # pareggi: generatore diverso dallo script, effetto solo sui pareggi
for q in [0.05, 0.10, 0.20]:
    kq = int(round(q * n))
    r = t5g.loc[q]
    registra("4.8", f"esaminati al {q:.0%}", "T5", "G", int(r.testati), kq, 0)
    for nm in ["C3 SCORED-5", "C4 SCORED-5 + SUA", "XGBoost (14 variabili)", "più anziani"]:
        sc = eta if nm == "più anziani" else P[nm]
        selq = np.zeros(n, bool)
        selq[np.lexsort((rng.random(n), -sc))[:kq]] = True
        found = int(yg[selq].sum())
        if nm == "più anziani":
            # età intera e troncata a 80 in NHANES: il conteggio dipende dall'ordine casuale fra i pari età.
            # Si verifica che file e ricalcolo stiano fra i limiti possibili dati i pareggi.
            soglia = np.sort(eta)[::-1][kq - 1]
            sopra, pari = eta > soglia, eta == soglia
            serve = kq - int(sopra.sum())
            pa, pt, nt = int(yg[sopra].sum()), int(yg[pari].sum()), int(pari.sum())
            lo_, hi_ = pa + max(0, serve - (nt - pt)), pa + min(serve, pt)
            ok = lo_ <= int(r[nm]) <= hi_ and lo_ <= found <= hi_
            registra("4.8", f"positivi G al {q:.0%}, {nm}", "T5", f"G, limiti per pareggi {lo_}-{hi_}", int(r[nm]), found,
                     esito="OK (dentro i limiti dei pareggi)" if ok else "DIVERSO")
        else:
            registra("4.8", f"positivi G al {q:.0%}, {nm}", "T5", "G", int(r[nm]), found, 0)
    registra("4.8", f"IC C4 − C3 al {q:.0%}", "T5", "bootstrap (flusso condiviso dello script)",
             f"{int(r['C4 SCORED-5 + SUA − C3'])} ({r['C4 SCORED-5 + SUA − C3 ic_basso']:.0f}/{r['C4 SCORED-5 + SUA − C3 ic_alto']:.0f})",
             "", esito="solo lettura")
    registra("4.8", f"IC XGB − C3 al {q:.0%}", "T5", "bootstrap",
             f"{int(r['XGBoost (14 variabili) − C3'])} ({r['XGBoost (14 variabili) − C3 ic_basso']:.0f}/{r['XGBoost (14 variabili) − C3 ic_alto']:.0f})",
             "", esito="solo lettura")
# bootstrap proprio della differenza C4 − C3 al 5% (controllo dell'ampiezza)
k5 = int(round(0.05 * n))
s3, s4 = np.zeros(n, bool), np.zeros(n, bool)
s3[np.argsort(-P["C3 SCORED-5"], kind="mergesort")[:k5]] = True
s4[np.argsort(-P["C4 SCORED-5 + SUA"], kind="mergesort")[:k5]] = True
dq = (s4 & (yg == 1)).astype(int) - (s3 & (yg == 1)).astype(int)
bq = dq[np.random.default_rng(SEED).integers(0, n, size=(1000, n))].sum(1)
registra("4.8", "IC C4 − C3 al 5%, bootstrap proprio", "ricalcolo", "1.000, generatore nuovo",
         f"{int(t5g.loc[0.05, 'C4 SCORED-5 + SUA − C3'])} (180/294)",
         f"{int(dq.sum())} ({np.percentile(bq, 2.5):.0f}/{np.percentile(bq, 97.5):.0f})", esito="rumore bootstrap")
# albuminuria (A): il guadagno dell'acido urico non si ripete
t2a = t2[t2.bersaglio == "A"].set_index("confronto")
t5a = t5[t5.bersaglio == "A"].set_index("quota")
registra("4.8", "A: ΔAUROC C4 − C3", "T2", "A", round(t2a.loc["C4 (SCORED-5 + SUA) − C3", "diff_auroc"], 3), "", esito="solo lettura")
registra("4.8", "A: C4 − C3 al 5%", "T5", "A",
         f"{int(t5a.loc[0.05, 'C4 SCORED-5 + SUA − C3'])} ({t5a.loc[0.05, 'C4 SCORED-5 + SUA − C3 ic_basso']:.0f}/"
         f"{t5a.loc[0.05, 'C4 SCORED-5 + SUA − C3 ic_alto']:.0f})", "", esito="solo lettura")
registra("4.8", "rischio medio predetto G (C4) / prevalenza", "T1", "G",
         f"{t1g.loc['C4 SCORED-5 + SUA', 'rischio_medio_predetto']:.3f} / {t1g.loc['C4 SCORED-5 + SUA', 'prevalenza_nhanes']:.3f}",
         f"{P['C4 SCORED-5 + SUA'].mean():.3f} / {yg.mean():.3f}")

res = pd.DataFrame(righe)
res.to_csv(OUT, index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 70)
pd.set_option("display.max_rows", 400)
print(res.to_string(index=False))
print("\nEsiti:", res.esito.value_counts().to_dict())
