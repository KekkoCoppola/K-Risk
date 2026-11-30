"""Capitolo 4, sezione 4.9: verifica dei numeri in due passi (CAP4-09). Test set non letto.

Primo passo = valore nei CSV originali; secondo passo = ricalcolo con codice proprio:
  - SHAP: importanza media ricalcolata dai valori salvati, verso dell'effetto (Spearman valore-contributo);
  - controllo positivo, variabili-conseguenza, soglia dell'ACR: AUROC con DeLong proprio dalle previsioni OOF;
  - reni o muscoli (Jinuo): quota della creatinina urinaria e +22/+21 con selezione e bootstrap propri;
  - NHANES: Random Forest ristimata sui 4.350 Jinuo e applicata senza riaddestramento (+410/+377);
    punteggio non supervisionato (k-means sui Jinuo), pendenza e Cox propri fra i sani KDIGO;
    gradino a ACR 30 e curva del rischio con Cox e spline propri.
[ESPLICATIVO] SHAP, controllo positivo, muscoli, rischio sotto soglia, gradino a 30.
[PREDITTIVO] variabili-conseguenza, soglia dell'ACR, curva di apprendimento, riconteggi a parità di esami.
Uscite (solo aggregati): analisi_impatto/04_esperimenti/capitolo4/v49_verifiche.csv, v49_figura_curva.csv,
v49_figura_cause.csv.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analisi_impatto" / "codice" / "confine_ai"))
from src.data import kidney  # noqa: E402
import punto4_nhanes as p4  # noqa: E402  (solo il caricatore NHANES e load_scores per le OOF salvate)

warnings.filterwarnings("ignore")
SEED = 42
EXP = ROOT / "analisi_impatto" / "04_esperimenti"
CI = EXP / "confine_ai"
OUT = EXP / "capitolo4"
righe = []


def registra(numero, fonte, filtro, file, ricalcolo, tol=None, esito=None):
    if esito is None:
        if isinstance(file, str) or isinstance(ricalcolo, str):
            esito = "OK" if str(file) == str(ricalcolo) else "DIVERSO"
        else:
            esito = "OK" if abs(float(file) - float(ricalcolo)) <= (tol if tol is not None else 1e-9) else "DIVERSO"
    righe.append({"sezione": "4.9", "numero": numero, "fonte": fonte, "filtro": filtro,
                  "valore_file": file, "valore_ricalcolato": ricalcolo, "esito": esito})


def placements(y, s):
    pos, neg = s[y == 1], s[y == 0]
    allr = stats.rankdata(np.concatenate([pos, neg]))
    return (allr[:len(pos)] - stats.rankdata(pos)) / len(neg), 1 - (allr[len(pos):] - stats.rankdata(neg)) / len(pos)


def delong_auc(y, s):
    v10, v01 = placements(y, s)
    auc = v10.mean()
    se = np.sqrt(v10.var(ddof=1) / len(v10) + v01.var(ddof=1) / len(v01))
    return auc, auc - 1.96 * se, auc + 1.96 * se


def cox_breslow(X, t, e):
    """Cox con pareggi di Breslow (scipy trust-exact, gradiente ed hessiana analitici); b, se, log-verosimiglianza."""
    X, t, e = np.asarray(X, float), np.asarray(t, float), np.asarray(e, float)
    o = np.argsort(-t, kind="mergesort")
    X, t, e = X[o], t[o], e[o]
    X = X - X.mean(0)
    last = np.searchsorted(-t, -t, side="right") - 1

    def nll(b):
        eta = X @ b
        r = np.exp(eta - eta.max())
        return -np.sum(e * (eta - (np.log(np.cumsum(r)[last]) + eta.max())))

    def grad(b):
        eta = X @ b
        r = np.exp(eta - eta.max())
        c0 = np.cumsum(r)[last]
        c1 = np.cumsum(r[:, None] * X, 0)[last]
        return -np.sum(e[:, None] * (X - c1 / c0[:, None]), 0)

    def hess(b):
        eta = X @ b
        r = np.exp(eta - eta.max())
        c0 = np.cumsum(r)[last]
        c1 = np.cumsum(r[:, None] * X, 0)[last]
        c2 = np.cumsum(r[:, None, None] * X[:, :, None] * X[:, None, :], 0)[last]
        m = c1 / c0[:, None]
        return np.sum(e[:, None, None] * (c2 / c0[:, None, None] - m[:, :, None] * m[:, None, :]), 0)

    res = optimize.minimize(nll, np.zeros(X.shape[1]), jac=grad, hess=hess, method="trust-exact",
                            options={"gtol": 1e-9, "maxiter": 300})
    cov = np.linalg.inv(hess(res.x))
    return res.x, np.sqrt(np.diag(cov)), -res.fun, cov


def hr(b, se, i=0, k=1.0):
    return np.exp(b[i] * k), np.exp((b[i] - 1.96 * se[i]) * k), np.exp((b[i] + 1.96 * se[i]) * k)


def parita(score, fold, rule, tie):
    sel = np.zeros(len(score), bool)
    for f in np.unique(fold):
        idx = np.flatnonzero(fold == f)
        sel[idx[np.lexsort((tie[idx], -score[idx]))[:int(rule[idx].sum())]]] = True
    return sel


def boot_dn(sel, rule, y):
    dd = (sel & (y == 1)).astype(int) - (rule & (y == 1)).astype(int)
    bs = dd[np.random.default_rng(SEED).integers(0, len(dd), size=(1000, len(dd)))].sum(1)
    return int(dd.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ============================================================ 1. SHAP (esplicativo, modelli predittivi)
shap_csv = pd.read_csv(ROOT / "analytics/phase_a/interpretation/shap_importance.csv")
direzione = []
for mod in ["random_forest", "xgboost"]:
    z = np.load(ROOT / f"analytics/phase_a/interpretation/shap_{mod}_main.npz", allow_pickle=True)
    imp = pd.Series(np.abs(z["values"]).mean(0), index=z["columns"]).sort_values(ascending=False)
    f = shap_csv[(shap_csv.feature_set == "main") & (shap_csv.model == mod)].sort_values("mean_abs_shap", ascending=False)
    registra(f"SHAP {mod}: prime 8 variabili", "shap_importance", "main", ", ".join(f.feature.head(8)),
             ", ".join(imp.index[:8]))
    registra(f"SHAP {mod}: importanza della prima", "shap_importance", "main", round(f.mean_abs_shap.iloc[0], 6),
             round(float(imp.iloc[0]), 6), 1e-6)
    cols = list(z["columns"])
    for v in imp.index[:8]:
        j = cols.index(v)
        rho = stats.spearmanr(z["X"][:, j], z["values"][:, j], nan_policy="omit").statistic
        direzione.append(f"{v} {rho:+.2f}")
    registra(f"SHAP {mod}: verso (Spearman valore-contributo)", "ricalcolo da valori SHAP", "prime 8", "",
             "; ".join(direzione[-8:]), esito="descrittivo")
orr = pd.read_csv(ROOT / "analytics/phase_a/interpretation/odds_ratios.csv")
lp = orr[(orr.feature_set == "main") & (orr.model == "lr_penalized")].copy()
lp["peso"] = lp.coefficient.abs()
lp = lp.sort_values("peso", ascending=False)
top = pd.read_csv(ROOT / "analytics/phase_a/interpretation/top_features.csv")
registra("logistica penalizzata: prime 6 per |coefficiente|", "odds_ratios contro top_features", "main",
         ", ".join(top.lr_penalized.head(6)), ", ".join(lp.feature.head(6)))
registra("logistica penalizzata: OR prime 6", "odds_ratios", "main (penalizzata, senza IC)", "",
         "; ".join(f"{r.feature} {r.odds_ratio:.2f}/{r.per}" for r in lp.head(6).itertuples()), esito="solo lettura")

# ============================================================ 2. verifiche su pipeline ed etichetta
dj = pd.read_csv(ROOT / "data/processed/train.csv", low_memory=False)
nj = len(dj)
yj = kidney.target(dj).to_numpy()
egj = kidney.egfr(dj).to_numpy()
disc_d = pd.read_csv(ROOT / "analytics/phase_d/discrimination.csv").set_index("model")
for nome, mid in [("positive_control", "phase_d/positive_control"), ("xgboost", "phase_a/sensitivity/depth_1_12/main/xgboost")]:
    s, _ = p4.p0.load_scores(mid, nj)
    a = delong_auc(yj, s)
    r = disc_d.loc[nome]
    registra(f"controllo positivo: AUROC {nome}", "phase_d/discrimination", nome, round(r.auc, 3), round(a[0], 3), 0.0005)
    registra(f"controllo positivo: IC {nome}", "phase_d/discrimination", nome,
             f"{r.auc_low:.3f}–{r.auc_high:.3f}", f"{a[1]:.3f}–{a[2]:.3f}")
q1 = pd.read_csv(ROOT / "analytics/phase_a/evaluation/q1_discrimination.csv").set_index(["feature_set", "model"])
diffs = []
for m in ["lr_scored", "lr_penalized", "random_forest", "xgboost"]:
    for fs in ["main", "no_consequence"]:
        s, _ = p4.p0.load_scores(f"phase_a/{fs}/{m}", nj)
        a = delong_auc(yj, s)
        registra(f"AUROC {fs} {m}", "phase_a q1_discrimination", fs, round(q1.loc[(fs, m), "auc"], 3), round(a[0], 3), 0.0005)
        registra(f"IC {fs} {m}", "phase_a q1_discrimination", fs,
                 f"{q1.loc[(fs, m), 'auc_low']:.3f}–{q1.loc[(fs, m), 'auc_high']:.3f}", f"{a[1]:.3f}–{a[2]:.3f}")
    diffs.append(q1.loc[("no_consequence", m), "auc"] - q1.loc[("main", m), "auc"])
registra("variabili-conseguenza: differenze di AUROC (senza − con)", "phase_a q1_discrimination", "4 modelli", "",
         f"da {min(diffs):+.3f} a {max(diffs):+.3f}", esito="descrittivo")
sens = pd.read_csv(ROOT / "analytics/phase_d/acr_label_sensitivity.csv")
rf_oof, rf_fold = p4.p0.load_scores("phase_a/main/random_forest", nj)
acr = dj["UMAUCR"].to_numpy(float)
for t in [20.0, 30.0, 53.04, 100.0, 300.0]:
    yt = ((acr >= t) | (egj < 60)).astype(int)
    a = delong_auc(yt, rf_oof)
    r = sens[(sens.model == "random_forest") & (sens.scale == "osservata") & (sens.threshold == t) & sens.grey_zone.isna()].iloc[0]
    registra(f"soglia ACR {t:g}: AUROC Random Forest", "acr_label_sensitivity", "osservata, senza zona grigia",
             round(r.auc, 3), round(a[0], 3), 0.0005)
    registra(f"soglia ACR {t:g}: IC e positivi", "acr_label_sensitivity", "osservata",
             f"{r.auc_low:.3f}–{r.auc_high:.3f}, {int(r.positives)}", f"{a[1]:.3f}–{a[2]:.3f}, {int(yt.sum())}")
lc = pd.read_csv(ROOT / "analytics/phase_d/learning_curve.csv")
g = lc.groupby(["model", "fraction"]).agg(auc=("auc", "mean"), n=("n_train", "mean"), pos=("positives", "mean"))
for m in ["lr_penalized", "xgboost"]:
    registra(f"curva di apprendimento {m}: AUROC media 20% / 60% / 100%", "learning_curve", "media fold × estrazioni", "",
             " / ".join(f"{g.loc[(m, f), 'auc']:.3f}" for f in [0.2, 0.6, 1.0]), esito="solo lettura")
    registra(f"curva di apprendimento {m}: soggetti e positivi al 20% / 100%", "learning_curve", "per fold", "",
             f"{g.loc[(m, 0.2), 'n']:.0f} ({g.loc[(m, 0.2), 'pos']:.0f}) / {g.loc[(m, 1.0), 'n']:.0f} ({g.loc[(m, 1.0), 'pos']:.0f})",
             esito="solo lettura")

# ============================================================ 3. reni o muscoli (Jinuo, esplicativo)
fem = kidney.is_female(dj).to_numpy().astype(bool)
alb, ucre = dj["UmALB"].to_numpy(float), dj["UCRE"].to_numpy(float)
ok = (acr > 0) & (alb > 0) & (ucre > 0)
la, lu, lacr = [np.log(np.where(ok, v, np.nan)) for v in (alb, ucre, acr)]
pc = np.clip(rf_oof, 1e-6, 1 - 1e-6)
lg = np.log(pc / (1 - pc))


def quota_muscoli(i):
    """Quota della covarianza punteggio-log ACR che passa dalla creatinina urinaria: −cov(s, log UCRE)/cov(s, log ACR)."""
    return -np.cov(lg[i], lu[i])[0, 1] / np.cov(lg[i], lacr[i])[0, 1]


p3q = pd.read_csv(CI / "punto3/P3_quota_reni_muscoli.csv")
rng = np.random.default_rng(SEED)
bq = {}
for gnome, m in {"tutti": ok, "uomini": ok & ~fem, "donne": ok & fem, "eGFR ≥ 60": ok & (egj >= 60)}.items():
    idx = np.flatnonzero(m)
    bq[gnome] = np.array([quota_muscoli(rng.choice(idx, len(idx))) for _ in range(1000)])
    r = p3q[(p3q.modello == "Random Forest (Fase A)") & (p3q.gruppo == gnome)].iloc[0]
    registra(f"quota muscoli {gnome}", "P3_quota_reni_muscoli", "Random Forest", round(r.quota_denominatore, 3),
             round(quota_muscoli(idx), 3), 0.0005)
    registra(f"IC quota muscoli {gnome}", "P3_quota_reni_muscoli", "bootstrap 1.000",
             f"{r.ic_basso:.3f}–{r.ic_alto:.3f}", f"{np.percentile(bq[gnome], 2.5):.3f}–{np.percentile(bq[gnome], 97.5):.3f}")
dd_s = bq["donne"] - bq["uomini"]
e3 = pd.read_csv(CI / "punto3/P3_esito.csv").iloc[0]
registra("differenza donne − uomini", "P3_esito", "sesso_*", f"{e3.sesso_diff_donne_meno_uomini:.3f} ({e3.sesso_ic_basso:.3f}–{e3.sesso_ic_alto:.3f})",
         f"{np.median(dd_s):.3f} ({np.percentile(dd_s, 2.5):.3f}–{np.percentile(dd_s, 97.5):.3f})")
registra("regola: IC tutto sopra 0,10?", "P3_esito", "ai_vede_in_parte_i_muscoli", str(bool(e3.ai_vede_in_parte_i_muscoli)),
         str(bool(np.percentile(bq["tutti"], 2.5) > 0.10)))
acr_std = acr * ucre / np.nanmedian(ucre)
y_std = ((acr_std >= 30) | (egj < 60)).astype(int)
rule_j = (dj["DM"].eq(1) | dj["HypertenHis"].fillna(0).eq(1)).to_numpy()
sel_j = parita(rf_oof, rf_fold, rule_j, np.random.default_rng(SEED).permutation(nj))
p3v = pd.read_csv(CI / "punto3/P3_piu22_verita.csv")
for i, (nome, yy) in enumerate([("KDIGO", yj), ("ACR standardizzato", y_std)]):
    dn, lo, hi = boot_dn(sel_j, rule_j, yy)
    r = p3v.iloc[i]
    registra(f"Jinuo ΔN con verità {nome}", "P3_piu22_verita", r.verita,
             f"{int(r.pos_AI)} − {int(r.pos_regola)} = {int(r['diff'])} ({r.ic_basso:.0f}–{r.ic_alto:.0f})",
             f"{int((sel_j & (yy == 1)).sum())} − {int((rule_j & (yy == 1)).sum())} = {dn} ({lo:.0f}–{hi:.0f})")
registra("Jinuo positivi totali con ACR standardizzato", "P3_piu22_verita", "", int(p3v.positivi_totali.iloc[1]), int(y_std.sum()), 0)

# ============================================================ 4. NHANES: muscoli, rischio sotto soglia, gradino
Xj = pd.DataFrame({
    "eta": dj["Age"], "female": kidney.is_female(dj).astype(float), "BMI": dj["BMI"], "girovita": dj["waist1"],
    "PAS": dj["Bpsys"], "PAD": dj["Bpdia"], "HbA1c": dj["HbA1c"], "glicemia": dj["FPG"], "TG": dj["TG"],
    "HDL": dj["HDL"], "acido_urico": dj["SUA"], "emoglobina": dj["HGB"],
    "diabete": dj["DM"].eq(1).astype(float), "ipertensione": dj["HypertenHis"].fillna(0).eq(1).astype(float)}).astype(float)
d, _ = p4.load()
n = len(d)
Xn = pd.DataFrame({
    "eta": d["RIDAGEYR"], "female": d["female"].astype(float), "BMI": d["BMXBMI"], "girovita": d["BMXWAIST"],
    "PAS": d["SBP"], "PAD": d["DBP"], "HbA1c": d["LBXGH"], "glicemia": d["LBXGLU"] / 18.016,
    "TG": d["LBXTR"] / 88.57, "HDL": d["LBDHDD"] / 38.67, "acido_urico": d["LBXSUA"] * 59.48,
    "emoglobina": d["LBXHGB"] * 10, "diabete": d["diab_noto"], "ipertensione": d["iper_nota"]})[Xj.columns].astype(float)
acr_n, ucr_n, eg_n = d["URDACT"].to_numpy(float), d["URXUCR"].to_numpy(float), d["eGFR"].to_numpy(float)
y_n = ((acr_n >= 30) | (eg_n < 60)).astype(int)
ystd_n = ((acr_n * ucr_n / np.median(ucr_n) >= 30) | (eg_n < 60)).astype(int)
rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=20, n_jobs=-1, random_state=SEED).fit(Xj.to_numpy(), yj)
s_rf = rf.predict_proba(Xn.to_numpy())[:, 1]
rule_n = (d["diab_noto"].eq(1) | d["iper_nota"].eq(1)).to_numpy()
sel_n = parita(s_rf, np.zeros(n, int), rule_n, np.random.default_rng(SEED).permutation(n))
p6 = pd.read_csv(CI / "punto6/P6B_validazione_esterna.csv")
for ver, yy in [("KDIGO", y_n), ("corretta per i muscoli", ystd_n)]:
    r = p6[p6.strategia.str.startswith("modello Jinuo") & (p6.verita == ver)].iloc[0]
    dn, lo, hi = boot_dn(sel_n, rule_n, yy)
    registra(f"NHANES ΔN con verità {ver}", "P6B_validazione_esterna", "modello Jinuo",
             f"{int(r.positivi)} − {int(r.pos_regola_stessa_verita)} = {int(r['diff'])} ({r.ic_basso:.0f}–{r.ic_alto:.0f})",
             f"{int((sel_n & (yy == 1)).sum())} − {int((rule_n & (yy == 1)).sum())} = {dn} ({lo:.0f}–{hi:.0f})")

# punteggi: k-means (nessuna etichetta) e Random Forest, stimati sui Jinuo e applicati a NHANES
med = Xj.median()
A = Xj.fillna(med)
mu, sd = A.mean(), A.std().replace(0, 1)
km = KMeans(4, n_init=10, random_state=SEED).fit(((A - mu) / sd).to_numpy())
grande = int(np.bincount(km.labels_).argmax())
Zn = ((Xn.fillna(med) - mu) / sd).to_numpy()
punt = {"non supervisionato (k-means, nessuna etichetta)": np.log(np.linalg.norm(Zn - km.cluster_centers_[grande], axis=1) + 1e-6),
        "supervisionato (Random Forest, confronto)": np.log(np.clip(s_rf, 1e-4, 1 - 1e-4) / (1 - np.clip(s_rf, 1e-4, 1 - 1e-4)))}
sani = (acr_n < 30) & (eg_n >= 60)
ds = d[sani]
registra("sani KDIGO in NHANES", "P7a", "ACR < 30 ed eGFR ≥ 60", 28433, int(sani.sum()), 0)
p7a = pd.read_csv(CI / "punto7/P7a_gradiente_sotto_30.csv").set_index("modello")
p7b = pd.read_csv(CI / "punto7/P7b_mortalita_sani_kdigo.csv").set_index(["modello", "esito", "aggiustamento"])
p7c = pd.read_csv(CI / "punto7/P7c_cause_di_morte.csv").set_index(["modello", "causa"])
age_s, fem_s, t_s, lacr_s = ds["RIDAGEYR"].to_numpy(float), ds["female"].astype(float).to_numpy(), ds["t"].to_numpy(float), np.log(acr_n[sani])
CAUSE = {"Cuore (1)": [1], "Cerebrovascolari (5)": [5], "Diabete (7)": [7], "Tumori (2)": [2],
         "Incidenti (4) - controllo negativo": [4], "Malattie renali (9)": [9], "Tutte le cause": None}
fig_cause = []
for nome, sc in punt.items():
    zall = (sc - sc.mean()) / sc.std()
    zs = zall[sani]
    Xo = np.column_stack([np.ones(len(zs)), lacr_s, age_s, fem_s])
    b, *_ = np.linalg.lstsq(Xo, zs, rcond=None)
    res = zs - Xo @ b
    se = np.sqrt(np.diag(res @ res / (len(zs) - 4) * np.linalg.inv(Xo.T @ Xo)))
    r = p7a.loc[nome]
    registra(f"pendenza per raddoppio ACR, {nome}", "P7a", "sani KDIGO, età e sesso",
             f"{r.pendenza_z_per_raddoppio_acr:.3f} ({r.ic_basso:.3f}–{r.ic_alto:.3f})",
             f"{b[1] * np.log(2):.3f} ({(b[1] - 1.96 * se[1]) * np.log(2):.3f}–{(b[1] + 1.96 * se[1]) * np.log(2):.3f})")
    z = (zs - zs.mean()) / zs.std()
    for esito in ["morte", "morte_cv"]:
        e = ds[esito].to_numpy()
        for agg, extra in [("età, sesso", []), ("età, sesso, log ACR", [lacr_s])]:
            bb, ss, _, _ = cox_breslow(np.column_stack([z, age_s, fem_s] + extra), t_s, e)
            h = hr(bb, ss)
            if esito == "morte_cv" and agg == "età, sesso":
                fig_cause.append({"modello": nome, "causa": "Cardiovascolari (1, 5)", "morti": int(e.sum()),
                                  "hr": h[0], "ic_basso": h[1], "ic_alto": h[2]})
            r = p7b.loc[(nome, esito, agg)]
            registra(f"HR per DS {esito} ({agg}), {nome}", "P7b", f"eventi {int(r.eventi)}",
                     f"{r.HR_per_DS:.2f} ({r.ic_basso:.2f}–{r.ic_alto:.2f})", f"{h[0]:.2f} ({h[1]:.2f}–{h[2]:.2f})")
    for causa, cod in CAUSE.items():
        e = ds["morte"].to_numpy() if cod is None else (ds["mortstat"].eq(1) & ds["ucod"].isin(cod)).astype(int).to_numpy()
        bb, ss, _, _ = cox_breslow(np.column_stack([z, age_s, fem_s]), t_s, e)
        h = hr(bb, ss)
        r = p7c.loc[(nome, causa)]
        registra(f"HR per DS {causa}, {nome}", "P7c", f"morti {int(r.morti)}",
                 f"{r.HR_per_DS:.2f} ({r.ic_basso:.2f}–{r.ic_alto:.2f})", f"{h[0]:.2f} ({h[1]:.2f}–{h[2]:.2f})")
        fig_cause.append({"modello": nome, "causa": causa, "morti": int(e.sum()), "hr": h[0], "ic_basso": h[1], "ic_alto": h[2]})
pd.DataFrame(fig_cause).to_csv(OUT / "v49_figura_cause.csv", index=False)

# gradino a ACR 30 e curva del rischio (intero campione, età, sesso, eGFR/10)
lx = np.log(acr_n)
B0 = np.column_stack([d["RIDAGEYR"].to_numpy(float), d["female"].astype(float).to_numpy(), eg_n / 10])
nodi = np.percentile(lx, [5, 35, 65, 95])


def spline(x, k=nodi):
    """Spline cubica ristretta (forma troncata di Harrell), 4 nodi: x più due termini non lineari."""
    out = [x]
    for j in range(len(k) - 2):
        out.append((np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[-2], 0) ** 3 * (k[-1] - k[j]) / (k[-1] - k[-2])
                    + np.maximum(x - k[-1], 0) ** 3 * (k[-2] - k[j]) / (k[-1] - k[-2])) / (k[-1] - k[0]) ** 2)
    return np.column_stack(out)


p4a = pd.read_csv(CI / "punto4/P4a_scalino_30.csv").set_index("esito")
p4c = pd.read_csv(CI / "punto4/P4a_curva_hr_punti.csv").set_index(["esito", "acr"])
curva = []
for esito in ["morte", "morte_cv"]:
    e = d[esito].to_numpy()
    t = d["t"].to_numpy(float)
    b_l, s_l, ll_l, _ = cox_breslow(np.column_stack([B0, lx]), t, e)
    _, _, ll_g, _ = cox_breslow(np.column_stack([B0, lx, (acr_n >= 30).astype(float)]), t, e)
    S = spline(lx)
    b_s, _, ll_s, V = cox_breslow(np.column_stack([B0, S]), t, e)
    aic = {"lin": -2 * ll_l + 2 * 4, "gra": -2 * ll_g + 2 * 5, "spl": -2 * ll_s + 2 * 6}
    r = p4a.loc[esito]
    registra(f"{esito}: eventi", "P4a_scalino_30", "intero NHANES", int(r.eventi), int(e.sum()), 0)
    registra(f"{esito}: ΔAIC gradino a 30 contro lineare", "P4a_scalino_30", "regola: almeno 2",
             round(r.delta_aic_soglia30_vs_lineare, 2), round(aic["lin"] - aic["gra"], 2), 0.02)
    registra(f"{esito}: ΔAIC spline contro lineare", "P4a_scalino_30", "", round(r.aic_lineare - r.aic_spline, 1),
             round(aic["lin"] - aic["spl"], 1), 0.15)
    h = hr(b_l, s_l, -1, np.log(2))
    registra(f"{esito}: HR per raddoppio ACR", "P4a_scalino_30", "lineare",
             f"{r.HR_per_raddoppio_ACR:.2f} ({r.ic_basso:.2f}–{r.ic_alto:.2f})", f"{h[0]:.2f} ({h[1]:.2f}–{h[2]:.2f})")
    k = S.shape[1]
    bb, VV = b_s[-k:], V[-k:, -k:]
    for a_ in [10, 30]:
        D = spline(np.array([np.log(float(p4c.loc[(esito, a_), "acr_griglia"]))])) - spline(np.array([np.log(5.0)]))
        lh, se = float((D @ bb)[0]), float(np.sqrt((D @ VV @ D.T)[0, 0]))
        rr = p4c.loc[(esito, a_)]
        registra(f"{esito}: HR ad ACR {a_} contro 5", "P4a_curva_hr_punti", f"griglia {rr.acr_griglia}",
                 f"{rr.HR_vs_ACR5:.2f} ({rr.ic_basso:.2f}–{rr.ic_alto:.2f})",
                 f"{np.exp(lh):.2f} ({np.exp(lh - 1.96 * se):.2f}–{np.exp(lh + 1.96 * se):.2f})")
    xs = np.log(np.geomspace(np.percentile(acr_n, 1), np.percentile(acr_n, 99), 200))
    D = spline(xs) - spline(np.array([np.log(5.0)]))
    lh = D @ bb
    se = np.sqrt(np.einsum("ij,jk,ik->i", D, VV, D))
    curva.append(pd.DataFrame({"esito": esito, "acr": np.exp(xs), "hr": np.exp(lh),
                               "ic_basso": np.exp(lh - 1.96 * se), "ic_alto": np.exp(lh + 1.96 * se)}))
pd.concat(curva).to_csv(OUT / "v49_figura_curva.csv", index=False)

out = pd.DataFrame(righe)
out.to_csv(OUT / "v49_verifiche.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 120, "display.max_rows", 500)
print(out.esito.value_counts().to_dict())
print(out[out.esito == "DIVERSO"].to_string(index=False) if (out.esito == "DIVERSO").any() else "nessun DIVERSO")
