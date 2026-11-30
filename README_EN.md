<div align="center">

<img src="docs/K-Risk_Logo.svg" alt="K-Risk logo" width="140" />

# K-Risk

### Screening for chronic kidney disease markers without kidney tests

*A reproducible machine learning pipeline that estimates kidney risk from blood tests and routine data, with external validation on 34,494 US adults (NHANES), unsupervised learning, and mortality analysis.*

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E.svg)](https://scikit-learn.org/)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC.svg)](tests/)
[![Code: MIT](https://img.shields.io/badge/code-MIT-yellow.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Platform UI](https://img.shields.io/badge/web--ui-GitHub%20Pages-6f42c1.svg)](https://kekkocoppola.github.io/K-Risk/)

[Versione italiana](README.md) · [English version](README_EN.md)

**B.Sc. thesis in Computer Science** · *University of Salerno*  
**Candidate:** Francesco Coppola (ID 0512119837)  
*Academic year 2025/2026*

</div>

---

## Table of contents

1. [In brief](#in-brief)
2. [Highlights and contributions](#highlights-and-contributions)
3. [Clinical motivation and positioning](#clinical-motivation-and-positioning)
4. [Research questions](#research-questions)
5. [Datasets and populations](#datasets-and-populations)
6. [Target definition and KDIGO stratification](#target-definition-and-kdigo-stratification)
7. [Pipeline architecture and leakage safeguards](#pipeline-architecture-and-leakage-safeguards)
8. [Methods and experimental phases](#methods-and-experimental-phases)
   - [Phase A — Primary models and interpretability (SHAP)](#phase-a--primary-models-and-interpretability-shap)
   - [Phase B — Class balancing and the 0.5-threshold illusion](#phase-b--class-balancing-and-the-05-threshold-illusion)
   - [Phase C — Subgroup with diabetes](#phase-c--subgroup-with-diabetes)
   - [Phase D — Performance ceiling and positive control](#phase-d--performance-ceiling-and-positive-control)
   - [Phase E — Additional models](#phase-e--additional-models)
   - [Post-hoc analysis — Unsupervised learning and risk below the threshold](#post-hoc-analysis--unsupervised-learning-and-risk-below-the-threshold)
   - [Post-hoc analysis — External validation on NHANES (34,494 adults)](#post-hoc-analysis--external-validation-on-nhanes-34494-adults)
   - [Post-hoc analysis — Cardiovascular mortality](#post-hoc-analysis--cardiovascular-mortality)
   - [Post-hoc analysis — Reduced filtration and a parsimonious uric-acid model](#post-hoc-analysis--reduced-filtration-and-a-parsimonious-uric-acid-model)
9. [Main results and comparison with the state of the art](#main-results-and-comparison-with-the-state-of-the-art)
   - [Performance summary](#performance-summary)
   - [Positioning against the state of the art](#positioning-against-the-state-of-the-art)
   - [Decision curve analysis](#decision-curve-analysis)
   - [Test set and claims fixed before opening](#test-set-and-claims-fixed-before-opening)
10. [Web platform](#web-platform)
11. [Reproducibility and execution](#reproducibility-and-execution)
12. [Repository structure](#repository-structure)
13. [Stated limitations and ethics](#stated-limitations-and-ethics)
14. [Citation and license](#citation-and-license)

---

## In brief

K-Risk addresses an open clinical question: **can people with markers of chronic kidney disease (CKD) be identified from blood tests and routine data alone, without kidney tests?**

Chronic kidney disease is common and often unrecognized: most people who have it do not know it. Annual screening of creatinine and albuminuria is recommended for people with diabetes, while in the general population urine tests are not prescribed routinely. K-Risk studies a **first-level triage**: a score computed from tests that are already available, indicating who should be referred first for kidney tests.

| Aspect | Project specification |
|---|---|
| **Development population** | **5,801 eligible subjects** (survey of adults of the Jinuo ethnic group, 2012; Li et al., *Scientific Data*, 2026), median age 39 years, 6.1% with diabetes |
| **External validation population** | **34,494 US adults** (NHANES 2005–2018), multi-ethnic, linked to NCHS mortality data |
| **Model input** | **74 routine variables** (60 numeric and 14 categorical): anthropometry, blood pressure, complete blood count, glucose and insulin, lipids, liver enzymes, medical history. No kidney tests |
| **Excluded columns** | 116 of 190, including serum creatinine (`SCRE`), blood urea nitrogen (`BUN`), the dataset's eGFR (`GFR`), urinary microalbumin (`UmALB`), urinary creatinine (`UCRE`), albumin-to-creatinine ratio (`UMAUCR`) and the derived classifications |
| **Clinical target** | KDIGO 2024 criteria: `ACR ≥ 30 mg/g` or `eGFR < 60 ml/min/1.73 m²`, with eGFR recomputed with **CKD-EPI 2021** without the race coefficient |
| **Target prevalence** | 567 positives out of 5,801 (**9.77%**) |
| **Models** | 4 primary models (SCORED logistic regression, elastic-net penalized logistic regression, Random Forest, XGBoost) and a majority classifier as reference; about thirty exploratory models in Phases D and E (TabPFN, CatBoost, LightGBM, EBM, stacking, neural networks and others) |
| **Validation** | Stratified 5×5 nested cross-validation, preprocessing inside the folds, a test set of 1,451 subjects opened only once (22/09/2026) after models, thresholds and reading criteria had been fixed |

---

## Highlights and contributions

The project does not just train classifiers on a dataset: it measures how much routine data can say about kidney disease, where it stops, and what the model captures compared with the clinical rule. The figure summarizes the four main results:

<p align="center">
  <img src="docs/charts/figura_riassuntiva.png" width="95%" alt="The four main results: cases found at equal testing, unsupervised score below the threshold, mortality, simple model for filtration" />
</p>

### 1. Transportability to another population (external validation without retraining)
*A model estimated on the development cohort also works on the US adult population.*
- A Random Forest with only the **14 variables shared** by the two surveys, estimated on the 4,350 training subjects, is applied **without retraining** to **34,494 NHANES adults**: the AUROC goes from 0.690 (0.662–0.719) in the development cohort to **0.790** (0.784–0.796) in NHANES.
- At the same number of urine tests (13,788 people tested), it finds **410 more positives** than the rule *"test only people with known diabetes or hypertension"*: 4,710 versus 4,300 (95% bootstrap CI 351–469).
- The advantage does not depend on muscle mass: with the ACR rescaled to the median urinary creatinine, **377** remain (CI 317–440).

### 2. Unsupervised learning: kidney risk as a continuum
*Without labels, without the KDIGO formula and without thresholds, the algorithm still orders subjects along the albuminuria scale.*
- To understand how an algorithm reasons without the guideline constraints, an **unsupervised** model (k-means and autoencoder) was estimated without the target and without KDIGO.
- On the 74 admitted variables alone, at equal testing, k-means finds **as many positives as the guideline rule** (difference 0, 95% CI −18 to +16) without ever seeing a case.
- In NHANES, among 28,433 adults healthy according to KDIGO, the score increases by **0.092 standard deviations per doubling of ACR** (95% CI 0.080–0.104), adjusted for age and sex, **already below the 30 mg/g threshold**. Mortality rises continuously, with no jump at 30 mg/g.

### 3. Prognostic meaning: cardiovascular mortality
*The score is associated with real clinical outcomes even in people the guidelines consider healthy.*
- Among the **28,433 NHANES adults at low KDIGO risk**, each additional standard deviation of the unsupervised score corresponds to a **1.38 times higher risk of cardiovascular death** (95% CI 1.20–1.58), and 1.28 (1.12–1.47) even at equal ACR.
- For accidental deaths, used as a negative control, the association is not significant (HR 1.08; 95% CI 0.82–1.42).

### 4. Target decomposition and parsimony
*The performance ceiling depends on which of the two KDIGO criteria is being recognized.*
- The KDIGO target combines two different conditions:
  1. **Reduced filtration (`eGFR < 60`):** leaves a trace in blood tests. In the development cohort the AUROC reaches **0.862** (TabPFN, Phase E); in NHANES the transported models range from 0.832 to **0.914**. Adding **uric acid** to the five SCORED predictors raises the NHANES AUROC from 0.886 to **0.914** and, testing 5% of the population, finds **235 more cases** (95% CI 180–294).
  2. **Isolated albuminuria (`ACR ≥ 30` with `eGFR ≥ 60`):** leaves little trace in blood tests, and the AUROC tops out at **0.694**.
- This is why about thirty different models stop around **0.70** in cross-validation (0.743 on the test set) on the combined target: the limit lies in the information available without a urine test, not in the models. In the positive control, with urinary albumin among the predictors, the XGBoost AUROC rises from 0.696 to **0.933**.

---

## Clinical motivation and positioning

Chronic kidney disease is defined and staged by the **KDIGO 2024** guidelines with two complementary parameters:
1. **Estimated glomerular filtration rate (eGFR):** computed from serum creatinine; `eGFR < 60 ml/min/1.73 m²` indicates reduced filtration (categories G3a–G5).
2. **Urinary albumin-to-creatinine ratio (ACR):** measures albumin loss in urine; `ACR ≥ 30 mg/g` indicates moderately (A2) or severely (A3) increased albuminuria.

```
   ┌────────────────────────────────────────────────────────────────────────┐
   │ 1. PEOPLE WITHOUT SYMPTOMS (primary care, routine check-ups)           │
   │    Kidney screening recommended only with diabetes or risk factors     │
   └───────────────────────────────────┬────────────────────────────────────┘
                                       │
                                       ▼
   ┌────────────────────────────────────────────────────────────────────────┐
   │ 2. K-RISK: FIRST-LEVEL TRIAGE (this project)                           │
   │    Score from demographics and blood tests, without kidney tests       │
   │    At threshold 0.07: 13.1 fewer unnecessary tests per 100 people      │
   └───────────────────────────────────┬────────────────────────────────────┘
                                       │  People at higher risk
                                       ▼
   ┌────────────────────────────────────────────────────────────────────────┐
   │ 3. SECOND-LEVEL KIDNEY TESTS (diagnostic confirmation)                 │
   │    Serum creatinine (eGFR) and urinary ACR                             │
   │    CKD diagnosis if the abnormality persists over 3 months (KDIGO 2024)│
   └───────────────────────────────────┬────────────────────────────────────┘
                                       │  People with a confirmed diagnosis
                                       ▼
   ┌────────────────────────────────────────────────────────────────────────┐
   │ 4. PROGNOSIS AND NEPHROLOGY CARE (for example with the KFRE)           │
   │    Risk of kidney failure at 2 and 5 years                             │
   └────────────────────────────────────────────────────────────────────────┘
```

**Positioning:** K-Risk **does not replace the nephrologist or the laboratory**. It acts upstream, as a prioritization tool for primary care: it indicates who should be referred first for second-level tests.

---

## Research questions

The experimental plan answers six questions:

- **Q1 (Discrimination):** do models based only on routine data separate subjects with kidney damage markers better than chance and than the SCORED logistic regression?
- **Q2 (Severity gradient):** does the predicted probability increase with the KDIGO risk level (low, moderate, high, very high)?
- **Q3 (Severe cases):** at the threshold fixed for 90% sensitivity, does the model find almost all high and very high KDIGO risk cases?
- **Q4 (Agreement between bands):** do the model's risk bands agree with the KDIGO levels, measured with linearly weighted kappa?
- **Q5 (Class balancing):** do rebalancing techniques (weights, undersampling, oversampling, SMOTE-NC, CTGAN) find more severe cases at equal overall sensitivity?
- **Q6 (Subgroup with diabetes):** how does the model behave in people with diabetes compared with the general population?

---

## Datasets and populations

### 1. Development and test cohort: Jinuo adults (Li et al., 2026)
- **Origin:** population survey of adults of the Jinuo ethnic group, carried out by the Department of Diabetes and Endocrinology of a Shanghai hospital and published as an open dataset in *Scientific Data* (2026). Collected from 10 February to 7 April 2012, over 39 days.
- **Size:** 5,922 rows and 190 columns; **5,801 eligible subjects** (with creatinine, ACR, age and sex), aged 18 to 91 years (median 39), 53.1% women, 6.1% with diabetes.
- **Variables collected:** complete blood count with differential, lipids, liver function, fasting and post-load glucose, insulin and C-peptide, blood pressure, anthropometric measurements, medical history and lifestyle.
- **Prevalence:** 567 positives (9.77%), in a mostly young and healthy population, close to a screening setting.

### 2. External validation cohort: NHANES 2005–2018 (CDC NCHS)
- **Origin:** National Health and Nutrition Examination Survey of the US Centers for Disease Control and Prevention, seven consecutive two-year cycles from 2005–2006 to 2017–2018.
- **Size:** out of 70,190 participants, **34,494 adults** with ACR, computable eGFR and mortality data.
- **Characteristics:** multi-ethnic population; the KDIGO target is positive in 17.6% of subjects.
- **Mortality:** linkage to the NCHS mortality files up to 31 December 2019; median follow-up of 87 months, 3,590 deaths, of which 1,102 from cardiovascular causes.

---

## Target definition and KDIGO stratification

The target $y \in \{0, 1\}$ follows the **KDIGO 2024** criteria:

$$y = 1 \iff (\text{ACR} \geq 30\ \text{mg/g}) \lor (\text{eGFR} < 60\ \text{ml/min/1.73 m}^2)$$

The estimated glomerular filtration rate (eGFR) is computed with the **CKD-EPI 2021** equation, without the race coefficient:

$$\text{eGFR} = 142 \cdot \min\left(\frac{S_{cr}}{\kappa}, 1\right)^{\alpha} \cdot \max\left(\frac{S_{cr}}{\kappa}, 1\right)^{-1.200} \cdot 0.9938^{\text{age}} \cdot \delta_F$$

where $S_{cr}$ is serum creatinine in mg/dL, $\kappa = 0.7$ and $\alpha = -0.241$ in women, $\kappa = 0.9$ and $\alpha = -0.302$ in men, and $\delta_F = 1.012$ in women (1 in men). The dataset's `GFR` column is not used, because it does not match any standard equation.

### KDIGO risk matrix in the cohort (5,801 subjects)

<p align="center">
  <img src="analytics/dataset/01_kdigo_heatmap.png" width="65%" alt="KDIGO matrix of the development cohort" />
</p>

| Filtration / Albuminuria | A1: < 30 mg/g | A2: 30–300 mg/g | A3: > 300 mg/g | Total |
|---|:---:|:---:|:---:|:---:|
| **G1: normal or high (≥ 90)** | 4,650 (low) | 343 (moderate) | 31 (high) | **5,024** |
| **G2: mildly decreased (60–89)** | 584 (low) | 88 (moderate) | 14 (high) | **686** |
| **G3a: mildly to moderately decreased (45–59)** | 42 (moderate) | 14 (high) | 3 (very high) | **59** |
| **G3b: moderately to severely decreased (30–44)** | 8 (high) | 6 (very high) | 3 (very high) | **17** |
| **G4: severely decreased (15–29)** | 6 (very high) | 1 (very high) | 4 (very high) | **11** |
| **G5: kidney failure (< 15)** | 2 (very high) | 0 | 2 (very high) | **4** |
| **Total** | **5,292** | **452** | **57** | **5,801** |

- **Negative class ($y = 0$, low risk):** 5,234 subjects (**90.23%**)
- **Positive class ($y = 1$, moderate, high or very high risk):** 567 subjects (**9.77%**): 473 at moderate risk, 67 high, 27 very high

---

## Pipeline architecture and leakage safeguards

The pipeline is built so that information from the target or from the test set cannot enter training (*data leakage*):

```mermaid
flowchart TD
    RawData["Raw dataset (5,922 rows, 190 columns)"] --> Eligible["5,801 eligible subjects"]
    Eligible --> CleanFilter["116 columns excluded: 74 input variables"]
    CleanFilter --> PreSplit["75/25 holdout stratified on KDIGO level x diabetes (seed 42)"]

    PreSplit -->|75% - 4,350 subjects| TrainSet["Training"]
    PreSplit -->|25% - 1,451 subjects| TestSet["Test set, closed"]

    subgraph NestedCV ["Stratified 5x5 nested cross-validation"]
        direction TB
        F_Train["Training fold"] --> F_MissForest["MissForest and mode fitted in the fold"]
        F_MissForest --> F_Scale["Standardization fitted in the fold"]
        F_Scale --> F_Optuna["Hyperparameters with Optuna (TPE, PR-AUC) in the inner folds"]
        F_Optuna --> F_Model["Model (LR, RF, XGB)"]
    end

    TrainSet --> NestedCV
    NestedCV --> OOF_Metrics["Out-of-fold metrics"]

    OOF_Metrics --> Claims["Claims A-E and criteria fixed before opening"]
    Claims --> TestOpen{"Test set opened once (22/09/2026)"}
    TestSet --> TestOpen

    TestOpen --> FinalVerification["Check of the 5 claims"]
    TrainSet --> NHANES["External validation on NHANES (34,494 adults), without retraining"]
```

In Phase B the balancing techniques are applied only to the training fold, followed by a nested Platt recalibration. The file `analytics/test/RUN.json` records the opening of the test set and the SHA-256 fingerprint of the files used.

### Categories of excluded columns (116 of 190)
1. **Target leakage (16):** `SCRE`, `UMAUCR`, `UmALB`, `UCRE`, `GFR`, `DN` and 10 derived classifications, such as `highCr` and `HighUmALB`: they define the target or copy it.
2. **Kidney tests (2):** `BUN` (blood urea nitrogen) and `RF` (history of kidney failure).
3. **Administrative (5):** for example `NO` and `Data` (collection day).
4. **Undocumented (3):** `VAR00001`, `ALT.1`, `DF`.
5. **Over 50% missing, constant or filled in only for a subgroup (22):** for example `CDSMS`, `GLU`, `HPLC`, `PLCR`.
6. **Diabetes knowledge questionnaire (7):** for example `Known` and `DietExcise`.
7. **Thresholds or derived classifications (37):** for example `Age3Group`, `BMI4Class`, `overweight`.
8. **Duplicate measurements (1):** `Waist2`, second waist circumference measurement.
9. **Linear combinations (2):** `IDBIL` and `GLO`.
10. **Comorbidities with code 9 = "unknown" (15):** for example `Angina`, `Arrhythmia`, `PAD`.
11. **Unstable index (1):** `Homaβ` ($20 \times \text{FINS} / (\text{FPG} - 3.5)$, which blows up for glucose values close to 3.5 mmol/L).
12. **Over 15% missing in the training set (5):** for example `ALY` and `LC`.

A check in the code (`FORBIDDEN` in `src/data/preprocess.py`) stops execution if a column from the first two groups enters the predictors.

### Comparison of imputation methods: MissForest
In the training set, 97.9% of subjects have at least one missing value among the 74 input variables. Four methods were compared in 5-fold cross-validation, on the reconstruction error of hidden values (in standardized units) and on the performance of a fixed logistic regression:

| Method | Reconstruction RMSE | MAE | Downstream PR-AUC | Downstream AUROC | Mean time |
|---|:---:|:---:|:---:|:---:|:---:|
| Median | 1.038 ± 0.047 | 0.678 | 0.252 | 0.693 | 1.2 s |
| KNN ($k=5$) | 0.793 ± 0.057 | 0.505 | 0.259 | 0.695 | 10.7 s |
| MICE (BayesianRidge) | 1.252 ± 0.135 | 0.318 | 0.257 | 0.697 | 70.4 s |
| **MissForest (adopted)** | **0.734 ± 0.066** | **0.442** | **0.257** | **0.696** | 305.4 s |

Downstream performance is equivalent; MissForest has the lowest reconstruction error, 29.3% lower than the median.

---

## Methods and experimental phases

### Phase A — Primary models and interpretability (SHAP)

Five models, compared in 5×5 nested cross-validation:
- **Majority classifier:** reference without information (AUROC 0.500).
- **SCORED logistic regression:** unpenalized logistic regression on the five SCORED predictors available in the dataset (age, sex, hemoglobin, systolic blood pressure, diabetes), inspired by the score of Bang et al. (*Arch Intern Med*, 2007) (OOF AUROC 0.675; test 0.723).
- **Penalized logistic regression (elastic net):** SAGA solver, $\ell_1/\ell_2$ regularization with the mixing ratio chosen by Optuna (OOF AUROC 0.697; test 0.714).
- **Random Forest:** number of trees and depth chosen by Optuna (OOF AUROC 0.703; test 0.743).
- **XGBoost:** gradient boosting with depth chosen between 3 and 12, and between 1 and 12 in the sensitivity analysis (OOF AUROC 0.699; test 0.725).

<p align="center">
  <img src="analytics/phase_a/01_roc_pr.png" width="48%" alt="Phase A ROC and PR curves" />
  <img src="analytics/phase_a/11_shap_beeswarm.png" width="48%" alt="Phase A SHAP values" />
</p>

#### Most important variables according to SHAP
In the Random Forest, the top five variables by mean absolute SHAP value are:
1. **Age (`Age`)**
2. **Alkaline phosphatase (`ALP`)**
3. **FIB-4 index (`FIB4`)**, a liver fibrosis score
4. **Post-load C-peptide (`CP2h`)**
5. **Fasting C-peptide (`FCP`)**

In XGBoost, **uric acid** (`SUA`) also enters the top five. SHAP importance indicates how much a variable shifts the model's prediction, not a causal effect.

---

### Phase B — Class balancing and the 0.5-threshold illusion

With 9.77% positives, rebalancing the classes is common practice. **6 main techniques and 2 exploratory ones (CTGAN)** were compared with no correction, across the four models. In cross-validation, on the 71 severe cases of the training set, no technique finds more cases at equal overall sensitivity: the largest net gain is 3 cases, with a Holm p-value of 1 in all 24 comparisons.

The table reports the test set (mean of the four models; there are 23 severe cases):

| Technique | Sensitivity at 0.5 | Precision at 0.5 | Specificity at 0.5 | Severe cases found (min–max across models) | Difference in cases vs no correction | Holm p-value |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **No correction** | 0.044 | 0.504 | 0.994 | 20–22 | ref. | ref. |
| **Class weights** | 0.556 | 0.208 | 0.756 | 20–22 | 0 | 1 |
| **Weights by KDIGO level** | 0.570 | 0.221 | 0.768 | 19–22 | −1 to 0 | 1 |
| **Undersampling** | 0.646 | 0.194 | 0.709 | 21–22 | 0 to +1 | 1 |
| **Oversampling** | 0.502 | 0.219 | 0.781 | 20–22 | 0 | 1 |
| **SMOTE-NC** | 0.403 | 0.230 | 0.813 | 20–23 | −2 to +2 | 1 |
| **SMOTE-NC by KDIGO level** | 0.433 | 0.240 | 0.809 | 21–23 | 0 to +2 | 1 |
| **CTGAN (exploratory)** | 0.137 | 0.159 | 0.890 | — | — | — |
| **CTGAN by level (exploratory)** | 0.202 | 0.223 | 0.913 | — | — | — |

Severe cases are counted at the threshold fixed in cross-validation for a sensitivity of 0.90.

<p align="center">
  <img src="analytics/phase_b/05_naive_vs_real.png" width="60%" alt="Sensitivity at threshold 0.5 and at equal overall sensitivity" />
</p>

> **An apparent improvement only:** at the conventional 0.5 threshold, balancing looks effective. On the test set, mean sensitivity rises from 0.044 without correction to values between 0.403 and 0.646. When the models are compared at equal overall sensitivity, however, no technique finds more severe cases. The increase at 0.5 comes from shifting probabilities upwards, not from a better model.

---

### Phase C — Subgroup with diabetes

- At the single threshold fixed in cross-validation for a sensitivity of 0.90, on the test set the models refer **between 97.7% and 100% of the 88 people with diabetes** for testing.
- **Clinical meaning:** the model reproduces the guideline recommendation to test everyone with diabetes. K-Risk's added value is therefore concentrated in the **population without diabetes**: at threshold 0.07, unnecessary tests avoided per 100 people are 13.9 among people without diabetes and 1.1 among people with diabetes.

<p align="center">
  <img src="analytics/phase_c/01_discrimination_diabetici.png" width="48%" alt="Discrimination in the subgroup with diabetes" />
  <img src="analytics/phase_c/02_severe_cases.png" width="48%" alt="Severe cases in the subgroup with diabetes" />
</p>

---

### Phase D — Performance ceiling and positive control

To understand whether an AUROC around 0.70 is a limit of the models or of the data, two experiments were run:

1. **11 candidate models** against the Random Forest: TabPFN (AUROC 0.710), CatBoost (0.695), LightGBM (0.701), Explainable Boosting Machine (0.692), tri-ensemble (0.703), model average (0.708) and others. The rule fixed beforehand required at least +0.01 AUROC, a lower CI bound above 0 and a Holm p-value below 0.05: no candidate meets it (Holm p ≥ 0.994).
2. **Positive control with urinary albumin (`UmALB`)**, explanatory: with urinary albumin among the predictors, the XGBoost AUROC goes from 0.696 (0.668–0.724) to **0.933** (0.917–0.949). The pipeline picks up the signal when it is there, so the limit comes from the information missing from blood tests. This model is a diagnostic and does not estimate predictive ability.

<p align="center">
  <img src="analytics/presentation/06_sangue_vs_urina_controllo_positivo.png" width="52%" alt="Positive control: blood versus urine" />
  <img src="analytics/phase_d/01_candidates.png" width="44%" alt="Comparison of candidate models" />
</p>

---

### Phase E — Additional models

After Phases A–D, **24 more models** were compared: 11 new families (including SVM, k-nearest neighbors, naive Bayes, LDA, QDA, MLP neural network), 4 variants combining continuous ACR and eGFR without a threshold, stacking, rank averaging and 7 models already estimated in Phases A and D. The AUROC ranges from 0.626 (SVM) to 0.714 (TabPFN). None of the 17 candidates improves AUROC or PR-AUC over the Random Forest.

---

### Post-hoc analysis — Unsupervised learning and risk below the threshold

To understand what an algorithm sees without labels, the KDIGO formula and thresholds, **unsupervised** models were estimated: k-means with the number of clusters chosen by the gap statistic, Gaussian mixtures and an autoencoder. The score is the distance from the largest cluster, that is, how atypical the subject is. There are three data sets:

1. **Split G (78 columns, explanatory):** the 74 admitted variables plus raw serum creatinine, microalbumin, urinary creatinine and blood urea nitrogen. k-means reaches an AUROC of 0.706 (0.680–0.732) and the autoencoder 0.713. On the same inputs, the Random Forest trained with the label reaches 0.997: the information needed to rebuild KDIGO is there, but without the label the algorithm does not know which columns matter.
2. **Split T (189 columns, explanatory):** all columns of the file, including the precomputed diagnosis. The AUROCs rise to 0.838 (k-means) and 0.840 (autoencoder); with only the 18 kidney and diagnostic columns, k-means reaches 0.993. The algorithm reads the diagnosis already written in the file; it does not discover it.
3. **Only the 74 admitted variables (predictive):** four-cluster k-means reaches 0.648 and the autoencoder 0.657, less than the supervised models. At equal testing, however, k-means finds as many positives as the guideline rule.

<p align="center">
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto2/fig1_profilo_e_ai.png" width="48%" alt="Test profile and score along the ACR" />
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto7/fig1_ai_sotto_30.png" width="48%" alt="Unsupervised score below the 30 mg/g threshold" />
</p>

#### Risk already rises below 30 mg/g
In the guidelines, an ACR of 30 mg/g acts as a switch. In the unsupervised score:
- among the 28,433 NHANES adults healthy according to KDIGO, the score increases by **0.092 standard deviations per doubling of ACR** (95% CI 0.080–0.104), adjusted for age and sex, **within the range considered normal (< 30 mg/g)**;
- in NHANES, mortality rises continuously along the ACR, **with no jump at 30 mg/g**. The clinical threshold is an operational convention on a risk that varies continuously.

<p align="center">
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto2/fig3_punti_di_piega.png" width="55%" alt="Inflection points of the tests along the ACR" />
</p>

---

### Post-hoc analysis — External validation on NHANES (34,494 adults)

Transportability is checked with an **external validation without retraining** on another population.

- NHANES does not contain all 74 variables: the transported model is a **Random Forest with the 14 shared variables**, estimated once on the 4,350 training subjects and applied to the **34,494 NHANES 2005–2018 adults without recalibration**.
- **Discrimination:** the AUROC goes from 0.690 (0.662–0.719) in the development cohort to **0.790** (0.784–0.796) in NHANES. One reason is the different composition of the positives: in NHANES 45.1% have reduced filtration, against 14.8% in the development cohort.
- **Cases found at equal testing:** with the same number of urine tests as the *"known diabetes or hypertension"* rule (13,788), the model finds **410 more positives** (4,710 versus 4,300; 95% bootstrap CI 351–469). A model retrained on NHANES, used only as a reference, would find 526 more.

<p align="center">
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto3/fig1_reni_o_muscoli.png" width="48%" alt="Kidneys or muscles: ACR decomposition" />
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto3/fig2_piu22_muscoli.png" width="48%" alt="Extra cases with the ACR corrected for urinary creatinine" />
</p>

#### Kidneys or muscles?
ACR is a ratio: it can rise because of more albumin in the urine, a sign of kidney damage, or because of less urinary creatinine, which reflects lower muscle mass.
- The logarithm of ACR was split into its two parts, measuring how much of the association between score and ACR goes through urinary creatinine; as a check, the cases found were recounted with the ACR rescaled to the sample's median urinary creatinine.
- With this correction, 21 of the 22 extra positives in the development cohort remain (CI 6–35), and **377 of the 410** in NHANES (CI 317–440): the advantage is not an effect of muscle mass.

---

### Post-hoc analysis — Cardiovascular mortality

Linking NHANES to the NCHS mortality files (median follow-up 87 months, up to 31 December 2019) shows whether the score is associated with real clinical outcomes.

<p align="center">
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto4/fig1_mortalita_lungo_acr.png" width="48%" alt="Mortality along the ACR" />
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto7/fig2_cause_di_morte.png" width="48%" alt="Risk by cause of death" />
</p>

#### Cox model results
1. **In people healthy according to the guidelines:**
   among the **28,433 adults at low KDIGO risk** (ACR < 30 and eGFR ≥ 60), adjusted for age and sex, each additional standard deviation of the unsupervised score corresponds to a **1.38 times higher risk of cardiovascular death** (95% CI 1.20–1.58) and a 1.14 times higher risk of all-cause death (1.07–1.21).
2. **At equal albuminuria:**
   adding the logarithm of ACR to the model, the HR for cardiovascular death remains **1.28** (95% CI 1.12–1.47): the score captures a risk that ACR alone does not explain.
3. **Negative control:**
   for **accidental deaths** the HR is **1.08** (95% CI 0.82–1.42), not significant: the score does not track generic frailty.

---

### Post-hoc analysis — Reduced filtration and a parsimonious uric-acid model

Separating the two KDIGO criteria changes the picture:

<p align="center">
  <img src="docs/analytics/capitolo4/fig4_11_filtrazione.png" width="65%" alt="Reduced filtration in NHANES: AUROC and cases found" />
</p>

- **Reduced filtration (eGFR < 60):** leaves a trace in blood tests. In the development cohort the AUROC ranges from 0.781 (SCORED) to 0.837 (penalized logistic regression) among the primary models, and reaches 0.862 with TabPFN (Phase E).
- **The role of uric acid (`SUA`):**
  - added to the five SCORED predictors (age, sex, hemoglobin, systolic blood pressure, diabetes), it raises the NHANES AUROC from 0.886 to **0.914** (0.909–0.919), a gain of 0.028 (0.024 to 0.033);
  - testing the 5% of NHANES with the highest score, this model finds **1,076 people with reduced filtration versus 841 for SCORED** (+235, 95% CI 180–294);
  - the more complex model, XGBoost with 14 variables, stops at 0.832: for recognizing reduced filtration the simple model is the most robust.

---

## Main results and comparison with the state of the art

### Performance summary

Development cohort, composite KDIGO target. AUROC with 95% DeLong CI; sensitivity and share to test on the test set at the threshold fixed in cross-validation for a sensitivity of 0.90.

| Model | OOF AUROC [95% CI] | Test AUROC [95% CI] | Test sensitivity | Test share to test | Variables |
|---|:---:|:---:|:---:|:---:|:---:|
| **Majority classifier** | 0.500 | 0.500 | — | — | 0 |
| **SCORED logistic regression** | 0.675 [0.646; 0.704] | 0.723 [0.677; 0.769] | 0.937 | 0.813 | 5 |
| **Penalized logistic regression (elastic net)** | 0.697 [0.669; 0.725] | 0.714 [0.668; 0.760] | 0.894 | 0.713 | 74 |
| **Random Forest** | **0.703 [0.676; 0.731]** | **0.743 [0.699; 0.786]** | 0.894 | **0.700** | 74 |
| **XGBoost** | 0.699 [0.671; 0.726] | 0.725 [0.680; 0.771] | 0.887 | 0.734 | 74 |
| **TabPFN (Phase D)** | 0.710 [0.682; 0.737] | not evaluated | — | — | 74 |
| *Positive control: XGBoost + `UmALB` (explanatory)* | *0.933 [0.917; 0.949]* | *not evaluated* | — | — | *75* |

External validation on NHANES, with models estimated on the development cohort and applied without retraining:

| Transported model | Target | NHANES AUROC [95% CI] |
|---|---|:---:|
| Random Forest, 14 shared variables | composite KDIGO | 0.790 [0.784; 0.796] |
| XGBoost, 14 shared variables | eGFR < 60 | 0.832 [0.825; 0.839] |
| SCORED, 5 predictors | eGFR < 60 | 0.886 [0.880; 0.891] |
| **SCORED, 5 predictors + uric acid** | eGFR < 60 | **0.914 [0.909; 0.919]** |

---

### Positioning against the state of the art

| Reference model | Clinical target | Kidney tests among the inputs | Reported AUROC | Clinical role and differences from K-Risk |
|---|---|---|:---:|---|
| **K-Risk (this work)** | eGFR < 60 or ACR ≥ 30 (composite KDIGO) | **None** | 0.743 (test) / 0.790 (NHANES) | First-level triage for people without symptoms; validated on NHANES and on mortality. |
| **SCORED (Bang et al. 2007)** | eGFR < 60 ml/min/1.73 m² | **Dipstick proteinuria** | 0.88 (internal validation) / 0.71 (ARIC) | Includes a urine test among the predictors. |
| **MERWACS (Yoo et al. 2026)** | kidney disease, with both criteria in a single label | None | 0.68–0.70 (internal test) / 0.71–0.73 (KNHANES) | Limited to Korean adults aged 50 and over. |
| **Bragg-Gresham et al. (2025)** | albuminuria in adults without diabetes | None in the base model | 0.734 (0.742 with eGFR, uric acid and others) | Albuminuria screening in the United States; the extended version uses eGFR. |
| **KFRE (Tangri et al. 2016)** | kidney failure at 2 and 5 years | **eGFR and ACR** | 0.90 (2 years) / 0.88 (5 years) | Prognostic model for patients with diagnosed CKD, not a screening tool. |

---

### Decision curve analysis

AUROC does not tell whether using the model improves the decision about whom to test. **Net benefit** compares the model with the two extreme strategies, testing everyone or no one, weighting each unnecessary test by the chosen probability threshold (Van Calster et al., *Lancet Digit Health*, 2025):

<p align="center">
  <img src="analytics/quality/01_decision_curve.png" width="60%" alt="Decision curve: net benefit of K-Risk" />
</p>

- **In cross-validation**, over the 37 thresholds between 0.02 and 0.20, the Random Forest beats both strategies in 36 cases.
- **At threshold 0.07** (accepting about 13 unnecessary tests for each case found) it avoids **13.1 unnecessary tests per 100 people** compared with testing everyone, with sensitivity 0.833 and share to test 0.635. At threshold 0.05 the saving is 2.3 tests per 100, with sensitivity 0.944.
- **On the test set**, at thresholds 0.07 and 0.10 all four models beat both strategies: at 0.10 they avoid between 29.5 and 33.1 unnecessary tests per 100 people, at 0.07 between 12.8 and 19.2.
- The cost per case found, with the cost of an ACR test set in `configs/config.yaml`, is shown in [`analytics/quality/03_costs.png`](analytics/quality/03_costs.png).

---

### Test set and claims fixed before opening

The test set (1,451 subjects, 142 positives, 23 severe cases, 88 people with diabetes) was opened only once, on 22 September 2026, after models, thresholds and reading criteria had been fixed. All five claims meet the fixed criterion:

- **A (the discrimination estimated in cross-validation holds):** in three models out of four the out-of-fold AUROC falls within the 95% CI of the test set; for SCORED it falls just below the lower bound, because the model does better on the test set (Random Forest: OOF 0.703 → test 0.743).
- **B (no balancing technique recognizes more severe cases):** on the 23 severe cases the differences range from −2 to +2, with a Holm p-value of 1.
- **C (at the global threshold the model flags almost all people with diabetes):** among the 88 people with diabetes in the test set, the share referred for testing ranges from 97.7% to 100%.
- **D (the model has clinical utility):** at thresholds 0.07 and 0.10 all four models beat both "test everyone" and "test no one".
- **E (at threshold 0.5 balancing improves only in appearance):** mean sensitivity rises from 0.044 without correction to 0.403–0.646 with the six main techniques, but the advantage disappears at equal overall sensitivity.

---

## Web platform

An interactive platform presents the results of the thesis and is published with **GitHub Pages**:

**Website:** [https://kekkocoppola.github.io/K-Risk/](https://kekkocoppola.github.io/K-Risk/)  
**Source:** [`docs/index.html`](docs/index.html), [`docs/app.js`](docs/app.js), [`docs/data.js`](docs/data.js), [`docs/i18n.js`](docs/i18n.js), [`docs/app.css`](docs/app.css)

<p align="center">
  <img src="docs/analytics/prototipo/fig3_prototipo.png" width="70%" alt="Screenshot of the K-Risk web platform" />
</p>

### Platform features
1. **Fourteen tabs** following the order of the thesis: introduction, dataset, pre-processing, input features, marker recognition, KDIGO levels, balancing, exploratory models, unsupervised models, clinical utility, test set, external validation, explainability and checks, figure gallery.
2. **No framework:** hand-written JavaScript, HTML and CSS; only the fonts are loaded from outside (Google Fonts).
3. **Two languages:** texts, labels and tables in Italian and English, with a language switch.
4. **Thesis figures:** the same figures as the document, which can be enlarged to full screen from the gallery.

---

## Reproducibility and execution

The project is driven by a single configuration file ([`configs/config.yaml`](configs/config.yaml)), with the random seed fixed at `42`.

### 1. Environment setup

```bash
# Clone the repository
git clone https://github.com/KekkoCoppola/K-Risk.git
cd K-Risk

# Create the virtual environment
python -m venv .venv

# Activate the virtual environment
source .venv/bin/activate       # Linux / macOS
.venv\Scripts\activate          # Windows PowerShell

# Install the dependencies with pinned versions
pip install -r requirements-lock.txt
```

### 2. Running the experimental pipeline

The modules are run in sequence from the repository root:

```bash
# Automated tests
python -m pytest

# Split and imputation
python -m src.data.split                      # stratified train and test sets
python -m src.data.imputation                 # comparison of imputation methods
python -m src.data.imputed                    # fold cache with MissForest

# Phase A (primary models in nested cross-validation)
python -m src.models.phase_a                  # training with Optuna optimization
python -m src.models.evaluation               # out-of-fold metrics
python -m src.models.interpretation           # odds ratios and SHAP values

# Phase B (balancing techniques)
python -m src.data.augmented                  # balanced datasets for each fold
python -m src.models.phase_b                  # training with weights, SMOTE-NC and CTGAN
python -m src.models.evaluation_b             # evaluation and comparison at equal sensitivity

# Phases C, D and E and clinical utility
python -m src.models.phase_c                  # subgroup with diabetes
python -m src.models.phase_d --help           # candidates, diagnostics, positive control
python -m src.models.phase_e --help           # additional models
python -m src.models.clinical_utility         # decision curves, operating points and costs

# Test set: checks without opening it
python -m src.models.final_test --check

# Summary charts of the results
python -m src.analytics.presentation_charts
```

The post-hoc analyses (unsupervised, NHANES, mortality, filtration) and the figures of chapter 4 of the thesis are in [`analisi_impatto/`](analisi_impatto/README.md), with their execution order. NHANES data are not in the repository: the `analisi_impatto` README lists which public files to download.

---

## Repository structure

```
K-Risk/
├── analisi_impatto/           Post-hoc analyses: unsupervised, NHANES, mortality, filtration
│   ├── codice/                Scripts, grouped by analysis (including capitolo4/ for the thesis figures)
│   └── 04_esperimenti/        Aggregate results (CSV, figures, logs)
├── analytics/                 Results and charts of the main pipeline
│   ├── dataset/               Description of the dataset and the target
│   ├── split/                 Train/test stratification
│   ├── preprocessing/         Variable map, univariate AUC, imputation comparison
│   ├── phase_a/ … phase_e/    Out-of-fold results, evaluations and figures of Phases A–E
│   ├── quality/               Calibration, decision curves and costs
│   ├── presentation/          Summary figures of the results
│   └── test/                  Results of the single opening of the test set
├── configs/
│   └── config.yaml            Paths, seed, thresholds, variable groups and protocols
├── data/
│   ├── raw/                   Original dataset (CC BY 4.0) and variable dictionary
│   └── processed/             Train and test sets generated by the scripts (not versioned)
├── docs/                      Web platform (GitHub Pages) and thesis
│   ├── analytics/             Figures used by the website and the thesis
│   ├── charts/                Summary figure of the results
│   ├── thesis/                LaTeX source of the thesis (main.tex, bib.bib) and PDF
│   ├── app.js / app.css       Platform logic and style
│   ├── data.js / i18n.js      Data and texts in Italian and English
│   └── index.html             Platform page
├── src/                       Python code of the pipeline
│   ├── config.py              Configuration loading
│   ├── data/                  Loading, target, preprocessing, split, imputation
│   ├── models/                Models, nested CV, Phases A–E, evaluation, final test
│   └── analytics/             Chart and report generation
├── tests/                     Automated tests (pytest)
├── CITATION.cff               Citation metadata
├── LICENSE                    MIT license
├── README.md / README_EN.md   This document, in Italian and English
└── requirements.txt           Dependencies (exact versions in requirements-lock.txt)
```

---

## Stated limitations and ethics

In line with the transparency guidance for clinical prediction models (**TRIPOD+AI**):

1. **Cross-sectional data, a single measurement:** KDIGO requires the abnormality to persist for **at least 3 months**. With a single measurement per subject, the model estimates the **current presence of kidney damage markers**, not a diagnosis of chronic disease, and transient acute damage cannot be ruled out.
2. **Specific development cohort:** the data come from a survey of adults of a single ethnic group, mostly young and healthy. External validation on NHANES shows that the model transports, but use in another health system requires local checking and recalibration.
3. **Units and collection:** the ACR unit is not documented (`UMAUCR` = 176.8 × `UmALB` / `UCRE`), and the share of positives varies between 4.5% and 24.5% across the 39 collection days. Cross-validation does not separate the days.
4. **Albuminuria limit in blood tests:** isolated albuminuria leaves little trace in routine blood tests, and on this criterion the AUROC does not exceed 0.694.
5. **Intended use:** **K-Risk is an academic research project.** It is not a medical device (*Medical Device Software* under EU Regulation 2017/745), has no CE marking or FDA clearance, and is not intended to make diagnoses or decide treatments without a physician.

---

## Citation and license

If you use the code, methods or results of this project, please cite both this repository and the data source.

### How to cite this work

```bibtex
@mastersthesis{coppola2026krisk,
  author       = {Francesco Coppola},
  title        = {{Profili Clinici e Metabolici per l'Individuazione del Danno Renale Occulto: Modelli di Machine Learning e Stratificazione KDIGO}},
  school       = {Universit\`a degli Studi di Salerno, Dipartimento di Informatica},
  year         = {2026},
  type         = {Tesi di laurea triennale in Informatica},
  note         = {Repository: https://github.com/KekkoCoppola/K-Risk}
}
```

### Main references
- **Dataset:** Li, J. et al. *A bimodal dataset for diabetes research.* Scientific Data **13**, 652 (2026). [doi:10.1038/s41597-026-06923-y](https://doi.org/10.1038/s41597-026-06923-y)
- **NHANES:** Centers for Disease Control and Prevention (CDC). *National Health and Nutrition Examination Survey Data (2005–2018).* Hyattsville, MD: U.S. Department of Health and Human Services, CDC.
- **KDIGO guidelines:** Stevens, P. E. et al. *KDIGO 2024 Clinical Practice Guideline for the Evaluation and Management of Chronic Kidney Disease.* Kidney Int **105**(4S), S117–S314 (2024). [doi:10.1016/j.kint.2023.10.018](https://doi.org/10.1016/j.kint.2023.10.018)
- **CKD-EPI 2021 equation:** Inker, L. A. et al. *New Creatinine- and Cystatin C–Based Equations to Estimate GFR without Race.* N Engl J Med **385**(19), 1737–1749 (2021). [doi:10.1056/NEJMoa2102953](https://doi.org/10.1056/NEJMoa2102953)
- **Evaluation and net benefit:** Van Calster, B. et al. *Evaluation of performance measures in predictive artificial intelligence models to support medical decisions: overview and guidance.* Lancet Digit Health **7**(12), 100916 (2025). [doi:10.1016/j.landig.2025.100916](https://doi.org/10.1016/j.landig.2025.100916)

### Licenses
- **Source code:** [MIT](LICENSE) license © 2026 Francesco Coppola.
- **Raw dataset:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license, held by the original authors (*Li et al.*).

---

<div align="center">

**Francesco Coppola**  
*Department of Computer Science · University of Salerno*  
ORCID: [0009-0009-0758-8226](https://orcid.org/0009-0009-0758-8226) · GitHub: [@KekkoCoppola](https://github.com/KekkoCoppola)

</div>
