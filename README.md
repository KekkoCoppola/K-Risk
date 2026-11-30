<div align="center">

<img src="docs/K-Risk_Logo.svg" alt="Logo di K-Risk" width="140" />

# K-Risk

### Screening dei marcatori di malattia renale cronica senza esami renali

*Pipeline di machine learning riproducibile che stima il rischio renale da esami del sangue e dati di routine, con validazione esterna su 34.494 adulti statunitensi (NHANES), apprendimento non supervisionato e analisi della mortalità.*

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E.svg)](https://scikit-learn.org/)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC.svg)](tests/)
[![Code: MIT](https://img.shields.io/badge/code-MIT-yellow.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Platform UI](https://img.shields.io/badge/web--ui-GitHub%20Pages-6f42c1.svg)](https://kekkocoppola.github.io/K-Risk/)

[Versione italiana](README.md) · [English version](README_EN.md)

**Tesi di laurea triennale in Informatica** · *Università degli Studi di Salerno*  
**Candidato:** Francesco Coppola (Mat. 0512119837)  
*Anno accademico 2025/2026*

</div>

---

## Indice

1. [In breve](#in-breve)
2. [Punti salienti e contributi della tesi](#punti-salienti-e-contributi-della-tesi)
3. [Motivazione clinica e posizionamento](#motivazione-clinica-e-posizionamento)
4. [Domande di ricerca](#domande-di-ricerca)
5. [Dataset e popolazioni analizzate](#dataset-e-popolazioni-analizzate)
6. [Definizione del target e stratificazione KDIGO](#definizione-del-target-e-stratificazione-kdigo)
7. [Architettura della pipeline e garanzie anti-leakage](#architettura-della-pipeline-e-garanzie-anti-leakage)
8. [Metodologia e fasi sperimentali](#metodologia-e-fasi-sperimentali)
   - [Fase A — Modelli primari e interpretabilità (SHAP)](#fase-a--modelli-primari-e-interpretabilità-shap)
   - [Fase B — Tecniche di bilanciamento e illusione della soglia 0,5](#fase-b--tecniche-di-bilanciamento-e-illusione-della-soglia-05)
   - [Fase C — Sottogruppo con diabete](#fase-c--sottogruppo-con-diabete)
   - [Fase D — Tetto di prestazione e controllo positivo](#fase-d--tetto-di-prestazione-e-controllo-positivo)
   - [Fase E — Modelli aggiuntivi](#fase-e--modelli-aggiuntivi)
   - [Analisi post-hoc — Apprendimento non supervisionato e rischio sotto la soglia](#analisi-post-hoc--apprendimento-non-supervisionato-e-rischio-sotto-la-soglia)
   - [Analisi post-hoc — Validazione esterna su NHANES (34.494 adulti)](#analisi-post-hoc--validazione-esterna-su-nhanes-34494-adulti)
   - [Analisi post-hoc — Mortalità cardiovascolare](#analisi-post-hoc--mortalità-cardiovascolare)
   - [Analisi post-hoc — Filtrazione ridotta e modello parsimonioso con acido urico](#analisi-post-hoc--filtrazione-ridotta-e-modello-parsimonioso-con-acido-urico)
9. [Risultati principali e confronto con lo stato dell'arte](#risultati-principali-e-confronto-con-lo-stato-dellarte)
   - [Tabella riassuntiva delle prestazioni](#tabella-riassuntiva-delle-prestazioni)
   - [Posizionamento rispetto allo stato dell'arte](#posizionamento-rispetto-allo-stato-dellarte)
   - [Curve di decisione (decision curve analysis)](#curve-di-decisione-decision-curve-analysis)
   - [Insieme di test e affermazioni fissate prima dell'apertura](#insieme-di-test-e-affermazioni-fissate-prima-dellapertura)
10. [Piattaforma web](#piattaforma-web)
11. [Riproducibilità ed esecuzione](#riproducibilità-ed-esecuzione)
12. [Struttura del repository](#struttura-del-repository)
13. [Limiti dichiarati ed etica](#limiti-dichiarati-ed-etica)
14. [Citazione e licenza](#citazione-e-licenza)

---

## In breve

K-Risk affronta una domanda clinica aperta: **si può riconoscere chi ha i marcatori della malattia renale cronica (CKD) usando solo esami del sangue e dati di routine, senza esami renali?**

La malattia renale cronica è diffusa e spesso non riconosciuta: la maggior parte delle persone che ne sono affette non sa di averla. Lo screening annuale di creatinina e albuminuria è raccomandato nelle persone con diabete, mentre nella popolazione generale l'esame delle urine non viene prescritto di routine. K-Risk studia un **triage di primo livello**: un punteggio calcolato da esami già disponibili che indica a chi prescrivere per primo gli esami renali.

| Dimensione | Specifica del progetto |
|---|---|
| **Popolazione di sviluppo** | **5.801 soggetti eleggibili** (indagine sugli adulti di etnia Jinuo, 2012; Li et al., *Scientific Data*, 2026), età mediana 39 anni, 6,1% con diabete |
| **Popolazione di validazione esterna** | **34.494 adulti statunitensi** (NHANES 2005–2018), multietnica, collegata ai dati di mortalità del NCHS |
| **Input del modello** | **74 variabili di routine** (60 numeriche e 14 categoriche): antropometria, pressione arteriosa, emocromo, glicemia e insulina, lipidi, enzimi epatici, anamnesi. Nessun esame renale |
| **Colonne escluse** | 116 su 190, fra cui creatinina sierica (`SCRE`), azotemia (`BUN`), eGFR del dataset (`GFR`), microalbuminuria (`UmALB`), creatinina urinaria (`UCRE`), rapporto albumina/creatinina (`UMAUCR`) e le classificazioni derivate |
| **Target clinico** | Criteri KDIGO 2024: `ACR ≥ 30 mg/g` oppure `eGFR < 60 ml/min/1,73 m²`, con eGFR ricalcolato con **CKD-EPI 2021** senza coefficiente etnico |
| **Prevalenza del target** | 567 positivi su 5.801 (**9,77%**) |
| **Modelli** | 4 modelli principali (logistica SCORED, logistica penalizzata elastic net, Random Forest, XGBoost) e un classificatore di maggioranza come riferimento; una trentina di modelli esplorativi nelle Fasi D ed E (TabPFN, CatBoost, LightGBM, EBM, stacking, reti neurali e altri) |
| **Validazione** | Cross-validation annidata 5×5 stratificata, preprocessing dentro i fold, insieme di test di 1.451 soggetti aperto una sola volta (22/09/2026) dopo aver fissato modelli, soglie e criteri di lettura |

---

## Punti salienti e contributi della tesi

Il progetto non si limita ad addestrare classificatori su un dataset: misura quanto i dati di routine possano dire sulla malattia renale, dove si fermano e che cosa il modello coglie rispetto alla regola clinica. La figura riassume i quattro risultati principali:

<p align="center">
  <img src="docs/charts/figura_riassuntiva.png" width="95%" alt="I quattro risultati principali: casi trovati a parità di esami, punteggio non supervisionato sotto soglia, mortalità, modello semplice per la filtrazione" />
</p>

### 1. Trasportabilità su un'altra popolazione (validazione esterna senza riaddestramento)
*Un modello stimato sulla coorte di sviluppo funziona anche sulla popolazione adulta statunitense.*
- Una Random Forest con le sole **14 variabili comuni** alle due indagini, stimata sui 4.350 soggetti del training, è applicata **senza riaddestramento** a **34.494 adulti NHANES**: l'AUROC passa da 0,690 (0,662–0,719) nella coorte di sviluppo a **0,790** (0,784–0,796) in NHANES.
- A parità di esami delle urine (13.788 persone esaminate), trova **410 positivi in più** della regola *"esame solo a chi ha diabete o ipertensione noti"*: 4.710 contro 4.300 (IC 95% bootstrap 351–469).
- Il vantaggio non dipende dalla massa muscolare: con l'ACR riportato alla creatinina urinaria mediana ne restano **377** (IC 317–440).

### 2. Apprendimento non supervisionato: il rischio renale come continuo
*Senza etichette, senza la formula KDIGO e senza soglie, l'algoritmo ordina comunque i soggetti lungo la scala dell'albuminuria.*
- Per capire come ragiona un algoritmo senza i vincoli delle linee guida è stato stimato un modello **non supervisionato** (k-means e autoencoder) senza target e senza KDIGO.
- Sulle sole 74 variabili ammesse, a parità di esami, il k-means trova **tanti positivi quanti la regola delle linee guida** (differenza 0, IC 95% da −18 a +16) senza aver mai visto un caso.
- In NHANES, fra 28.433 adulti sani secondo KDIGO, il punteggio cresce di **0,092 deviazioni standard per ogni raddoppio dell'ACR** (IC 95% 0,080–0,104), a parità di età e sesso, **già sotto la soglia di 30 mg/g**. La mortalità cresce in modo continuo, senza un salto a 30 mg/g.

### 3. Significato prognostico: mortalità cardiovascolare
*Il punteggio si associa a esiti clinici reali anche nei soggetti che le linee guida considerano sani.*
- Fra i **28.433 adulti NHANES a rischio basso per KDIGO**, ogni deviazione standard in più del punteggio non supervisionato corrisponde a un rischio di **morte cardiovascolare 1,38 volte maggiore** (IC 95% 1,20–1,58), e 1,28 (1,12–1,47) anche a parità di ACR.
- Con le morti per incidente, usate come controllo negativo, l'associazione non è significativa (HR 1,08; IC 95% 0,82–1,42).

### 4. Scomposizione del target e parsimonia
*Il limite della prestazione dipende da quale dei due criteri KDIGO si vuole riconoscere.*
- Il target KDIGO unisce due condizioni diverse:
  1. **Filtrazione ridotta (`eGFR < 60`):** lascia una traccia negli esami del sangue. Nella coorte di sviluppo l'AUROC arriva a **0,862** (TabPFN, Fase E); in NHANES i modelli trasportati vanno da 0,832 a **0,914**. Aggiungere l'**acido urico** ai cinque predittori di SCORED porta l'AUROC in NHANES da 0,886 a **0,914** e, esaminando il 5% della popolazione, trova **235 casi in più** (IC 95% 180–294).
  2. **Albuminuria isolata (`ACR ≥ 30` con `eGFR ≥ 60`):** negli esami del sangue lascia poca traccia, e l'AUROC si ferma al massimo a **0,694**.
- Per questo una trentina di modelli diversi si ferma attorno a **0,70** in validazione incrociata (0,743 sul test) sul target combinato: il limite è dell'informazione disponibile senza esame delle urine, non dei modelli. Nel controllo positivo, con l'albumina urinaria fra i predittori, l'AUROC di XGBoost sale da 0,696 a **0,933**.

---

## Motivazione clinica e posizionamento

La malattia renale cronica è definita e stadiata dalle linee guida **KDIGO 2024** con due parametri complementari:
1. **Velocità di filtrazione glomerulare stimata (eGFR):** calcolata dalla creatinina sierica; `eGFR < 60 ml/min/1,73 m²` indica una filtrazione ridotta (categorie G3a–G5).
2. **Rapporto albumina/creatinina urinario (ACR):** misura la perdita di albumina con le urine; `ACR ≥ 30 mg/g` indica un'albuminuria moderatamente (A2) o gravemente (A3) aumentata.

```
   ┌────────────────────────────────────────────────────────────────────────┐
   │ 1. POPOLAZIONE SENZA SINTOMI (medicina generale, controlli periodici)  │
   │    Screening renale raccomandato solo con diabete o fattori di rischio │
   └───────────────────────────────────┬────────────────────────────────────┘
                                       │
                                       ▼
   ┌────────────────────────────────────────────────────────────────────────┐
   │ 2. K-RISK: TRIAGE DI PRIMO LIVELLO (questo progetto)                   │
   │    Punteggio da dati anagrafici ed esami del sangue, senza esami renali│
   │    A soglia 0,07: 13,1 esami inutili in meno ogni 100 persone          │
   └───────────────────────────────────┬────────────────────────────────────┘
                                       │  Persone a rischio più alto
                                       ▼
   ┌────────────────────────────────────────────────────────────────────────┐
   │ 3. ESAMI RENALI DI SECONDO LIVELLO (conferma diagnostica)              │
   │    Creatinina sierica (eGFR) e ACR urinario                            │
   │    Diagnosi di CKD se l'alterazione persiste oltre 3 mesi (KDIGO 2024) │
   └───────────────────────────────────┬────────────────────────────────────┘
                                       │  Persone con diagnosi accertata
                                       ▼
   ┌────────────────────────────────────────────────────────────────────────┐
   │ 4. PROGNOSI E GESTIONE NEFROLOGICA (per esempio con la KFRE)           │
   │    Rischio di insufficienza renale a 2 e 5 anni                        │
   └────────────────────────────────────────────────────────────────────────┘
```

**Posizionamento:** K-Risk **non sostituisce il nefrologo né il laboratorio**. Agisce a monte, come strumento di priorità per la medicina generale: indica a chi prescrivere per primo gli esami di secondo livello.

---

## Domande di ricerca

Il piano sperimentale risponde a sei domande:

- **D1 (Discriminazione):** i modelli basati solo su dati di routine distinguono i soggetti con marcatori di danno renale meglio del caso e della logistica SCORED?
- **D2 (Gradiente di gravità):** la probabilità predetta cresce con il livello di rischio KDIGO (basso, moderato, alto, molto alto)?
- **D3 (Casi gravi):** alla soglia fissata per una sensibilità del 90%, il modello trova quasi tutti i casi ad alto e molto alto rischio KDIGO?
- **D4 (Concordanza fra fasce):** le fasce di rischio del modello concordano con i livelli KDIGO, misurate con il kappa pesato a pesi lineari?
- **D5 (Bilanciamento delle classi):** le tecniche di riequilibrio (pesi, sottocampionamento, sovracampionamento, SMOTE-NC, CTGAN) fanno trovare più casi gravi a parità di sensibilità complessiva?
- **D6 (Sottogruppo con diabete):** come si comporta il modello nelle persone con diabete rispetto alla popolazione generale?

---

## Dataset e popolazioni analizzate

### 1. Coorte di sviluppo e test: adulti Jinuo (Li et al., 2026)
- **Origine:** indagine di popolazione sugli adulti di etnia Jinuo, condotta dal reparto di Diabetologia ed Endocrinologia di un ospedale di Shanghai e pubblicata come dataset aperto su *Scientific Data* (2026). Raccolta dal 10 febbraio al 7 aprile 2012, in 39 giornate.
- **Dimensioni:** 5.922 righe e 190 colonne; **5.801 soggetti eleggibili** (con creatinina, ACR, età e sesso), di età fra 18 e 91 anni (mediana 39), 53,1% donne, 6,1% con diabete.
- **Variabili raccolte:** emocromo con formula, lipidi, funzione epatica, glicemia a digiuno e dopo carico, insulina e peptide C, pressione arteriosa, misure antropometriche, anamnesi e abitudini di vita.
- **Prevalenza:** 567 positivi (9,77%), in una popolazione per lo più giovane e sana, vicina a un contesto di screening.

### 2. Coorte di validazione esterna: NHANES 2005–2018 (CDC NCHS)
- **Origine:** National Health and Nutrition Examination Survey dei Centers for Disease Control and Prevention statunitensi, sette cicli biennali consecutivi dal 2005–2006 al 2017–2018.
- **Dimensioni:** su 70.190 partecipanti, **34.494 adulti** con ACR, eGFR calcolabile e dati di mortalità.
- **Caratteristiche:** popolazione multietnica; il target KDIGO è positivo nel 17,6% dei soggetti.
- **Mortalità:** collegamento con i file di mortalità del NCHS fino al 31 dicembre 2019; follow-up mediano di 87 mesi, 3.590 morti, di cui 1.102 per cause cardiovascolari.

---

## Definizione del target e stratificazione KDIGO

Il target $y \in \{0, 1\}$ segue i criteri **KDIGO 2024**:

$$y = 1 \iff (\text{ACR} \geq 30\ \text{mg/g}) \lor (\text{eGFR} < 60\ \text{ml/min/1,73 m}^2)$$

La velocità di filtrazione glomerulare stimata (eGFR) è calcolata con l'equazione **CKD-EPI 2021**, senza coefficiente etnico:

$$\text{eGFR} = 142 \cdot \min\left(\frac{S_{cr}}{\kappa}, 1\right)^{\alpha} \cdot \max\left(\frac{S_{cr}}{\kappa}, 1\right)^{-1{,}200} \cdot 0{,}9938^{\text{età}} \cdot \delta_F$$

dove $S_{cr}$ è la creatinina sierica in mg/dL, $\kappa = 0{,}7$ e $\alpha = -0{,}241$ nelle donne, $\kappa = 0{,}9$ e $\alpha = -0{,}302$ negli uomini, e $\delta_F = 1{,}012$ nelle donne (1 negli uomini). La colonna `GFR` del dataset non si usa, perché non corrisponde a nessuna equazione standard.

### Matrice di rischio KDIGO nella coorte (5.801 soggetti)

<p align="center">
  <img src="analytics/dataset/01_kdigo_heatmap.png" width="65%" alt="Matrice KDIGO della coorte di sviluppo" />
</p>

| Filtrazione / Albuminuria | A1: < 30 mg/g | A2: 30–300 mg/g | A3: > 300 mg/g | Totale |
|---|:---:|:---:|:---:|:---:|
| **G1: normale o alta (≥ 90)** | 4.650 (basso) | 343 (moderato) | 31 (alto) | **5.024** |
| **G2: lievemente ridotta (60–89)** | 584 (basso) | 88 (moderato) | 14 (alto) | **686** |
| **G3a: lievemente-moderatamente ridotta (45–59)** | 42 (moderato) | 14 (alto) | 3 (molto alto) | **59** |
| **G3b: moderatamente-gravemente ridotta (30–44)** | 8 (alto) | 6 (molto alto) | 3 (molto alto) | **17** |
| **G4: gravemente ridotta (15–29)** | 6 (molto alto) | 1 (molto alto) | 4 (molto alto) | **11** |
| **G5: insufficienza renale (< 15)** | 2 (molto alto) | 0 | 2 (molto alto) | **4** |
| **Totale** | **5.292** | **452** | **57** | **5.801** |

- **Classe negativa ($y = 0$, rischio basso):** 5.234 soggetti (**90,23%**)
- **Classe positiva ($y = 1$, rischio moderato, alto o molto alto):** 567 soggetti (**9,77%**): 473 a rischio moderato, 67 alto, 27 molto alto

---

## Architettura della pipeline e garanzie anti-leakage

La pipeline è costruita per evitare che l'informazione del target o dell'insieme di test entri nell'addestramento (*data leakage*):

```mermaid
flowchart TD
    RawData["Dataset grezzo (5.922 righe, 190 colonne)"] --> Eligible["5.801 soggetti eleggibili"]
    Eligible --> CleanFilter["Esclusione di 116 colonne: 74 variabili in ingresso"]
    CleanFilter --> PreSplit["Holdout 75/25 stratificato su livello KDIGO x diabete (seme 42)"]

    PreSplit -->|75% - 4.350 soggetti| TrainSet["Training"]
    PreSplit -->|25% - 1.451 soggetti| TestSet["Insieme di test, chiuso"]

    subgraph NestedCV ["Cross-validation annidata 5x5 stratificata"]
        direction TB
        F_Train["Fold di addestramento"] --> F_MissForest["MissForest e moda stimati nel fold"]
        F_MissForest --> F_Scale["Standardizzazione stimata nel fold"]
        F_Scale --> F_Optuna["Iperparametri con Optuna (TPE, PR-AUC) nei fold interni"]
        F_Optuna --> F_Model["Modello (LR, RF, XGB)"]
    end

    TrainSet --> NestedCV
    NestedCV --> OOF_Metrics["Metriche out-of-fold"]

    OOF_Metrics --> Claims["Affermazioni A-E e criteri fissati prima dell'apertura"]
    Claims --> TestOpen{"Apertura del test, una sola volta (22/09/2026)"}
    TestSet --> TestOpen

    TestOpen --> FinalVerification["Verifica delle 5 affermazioni"]
    TrainSet --> NHANES["Validazione esterna su NHANES (34.494 adulti), senza riaddestramento"]
```

Nella Fase B le tecniche di bilanciamento si applicano solo al fold di addestramento, seguite da una ricalibrazione di Platt annidata. Il file `analytics/test/RUN.json` registra l'apertura del test e l'impronta SHA-256 dei file usati.

### Categorie di colonne escluse (116 su 190)
1. **Leakage del target (16):** `SCRE`, `UMAUCR`, `UmALB`, `UCRE`, `GFR`, `DN` e 10 classificazioni derivate, come `highCr` e `HighUmALB`: definiscono il target o ne sono una copia.
2. **Esami renali (2):** `BUN` (azotemia) e `RF` (insufficienza renale in anamnesi).
3. **Amministrative (5):** per esempio `NO` e `Data` (giornata di raccolta).
4. **Non documentate (3):** `VAR00001`, `ALT.1`, `DF`.
5. **Oltre il 50% di mancanti, costanti o compilate solo per un sottogruppo (22):** per esempio `CDSMS`, `GLU`, `HPLC`, `PLCR`.
6. **Questionario di conoscenza del diabete (7):** per esempio `Known` e `DietExcise`.
7. **Soglie o classificazioni derivate (37):** per esempio `Age3Group`, `BMI4Class`, `overweight`.
8. **Misure duplicate (1):** `Waist2`, seconda misura della circonferenza vita.
9. **Combinazioni lineari (2):** `IDBIL` e `GLO`.
10. **Comorbidità con codice 9 = "sconosciuto" (15):** per esempio `Angina`, `Arrhythmia`, `PAD`.
11. **Indice instabile (1):** `Homaβ` ($20 \times \text{FINS} / (\text{FPG} - 3{,}5)$, che esplode per glicemie vicine a 3,5 mmol/L).
12. **Oltre il 15% di mancanti nel training (5):** per esempio `ALY` e `LC`.

Un controllo nel codice (`FORBIDDEN` in `src/data/preprocess.py`) ferma l'esecuzione se una colonna dei primi due gruppi entra fra i predittori.

### Confronto dei metodi di imputazione: MissForest
Nel training il 97,9% dei soggetti ha almeno un valore mancante fra le 74 variabili in ingresso. Quattro metodi sono stati confrontati in cross-validation a 5 fold, sull'errore di ricostruzione di valori nascosti (in unità standardizzate) e sulle prestazioni di una regressione logistica fissa:

| Metodo | RMSE di ricostruzione | MAE | PR-AUC a valle | AUROC a valle | Tempo medio |
|---|:---:|:---:|:---:|:---:|:---:|
| Mediana | 1,038 ± 0,047 | 0,678 | 0,252 | 0,693 | 1,2 s |
| KNN ($k=5$) | 0,793 ± 0,057 | 0,505 | 0,259 | 0,695 | 10,7 s |
| MICE (BayesianRidge) | 1,252 ± 0,135 | 0,318 | 0,257 | 0,697 | 70,4 s |
| **MissForest (adottato)** | **0,734 ± 0,066** | **0,442** | **0,257** | **0,696** | 305,4 s |

Le prestazioni a valle sono equivalenti; MissForest ha l'errore di ricostruzione più basso, inferiore del 29,3% rispetto alla mediana.

---

## Metodologia e fasi sperimentali

### Fase A — Modelli primari e interpretabilità (SHAP)

Cinque modelli, confrontati in cross-validation annidata 5×5:
- **Classificatore di maggioranza:** riferimento senza informazione (AUROC 0,500).
- **Logistica SCORED:** regressione logistica non penalizzata sui cinque predittori di SCORED disponibili nel dataset (età, sesso, emoglobina, pressione sistolica, diabete), ispirata al punteggio di Bang et al. (*Arch Intern Med*, 2007) (AUROC OOF 0,675; test 0,723).
- **Logistica penalizzata (elastic net):** solver SAGA, regolarizzazione $\ell_1/\ell_2$ con proporzione scelta da Optuna (AUROC OOF 0,697; test 0,714).
- **Random Forest:** numero di alberi e profondità scelti da Optuna (AUROC OOF 0,703; test 0,743).
- **XGBoost:** gradient boosting con profondità scelta fra 3 e 12, e fra 1 e 12 nell'analisi di sensibilità (AUROC OOF 0,699; test 0,725).

<p align="center">
  <img src="analytics/phase_a/01_roc_pr.png" width="48%" alt="Curve ROC e PR della Fase A" />
  <img src="analytics/phase_a/11_shap_beeswarm.png" width="48%" alt="Valori SHAP della Fase A" />
</p>

#### Variabili più importanti secondo SHAP
Nella Random Forest le prime cinque variabili per valore SHAP medio assoluto sono:
1. **Età (`Age`)**
2. **Fosfatasi alcalina (`ALP`)**
3. **Indice FIB-4 (`FIB4`)**, punteggio di fibrosi epatica
4. **Peptide C dopo carico (`CP2h`)**
5. **Peptide C a digiuno (`FCP`)**

In XGBoost entra fra le prime cinque anche l'**acido urico** (`SUA`). L'importanza SHAP indica quanto una variabile sposta la previsione del modello, non un effetto causale.

---

### Fase B — Tecniche di bilanciamento e illusione della soglia 0,5

Con il 9,77% di positivi è frequente riequilibrare le classi. Sono state confrontate **6 tecniche principali e 2 esplorative (CTGAN)** con l'assenza di correzione, sui quattro modelli. In validazione incrociata, sui 71 casi gravi del training, nessuna tecnica fa trovare più casi a parità di sensibilità complessiva: il guadagno netto massimo è di 3 casi, con p di Holm pari a 1 in tutti i 24 confronti.

La tabella riporta l'insieme di test (media dei quattro modelli; i casi gravi sono 23):

| Tecnica | Sensibilità a 0,5 | Precisione a 0,5 | Specificità a 0,5 | Casi gravi trovati (min–max fra i modelli) | Differenza in casi rispetto a nessuna correzione | p di Holm |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Nessuna correzione** | 0,044 | 0,504 | 0,994 | 20–22 | rif. | rif. |
| **Pesi di classe** | 0,556 | 0,208 | 0,756 | 20–22 | 0 | 1 |
| **Pesi per livello KDIGO** | 0,570 | 0,221 | 0,768 | 19–22 | da −1 a 0 | 1 |
| **Sottocampionamento** | 0,646 | 0,194 | 0,709 | 21–22 | da 0 a +1 | 1 |
| **Sovracampionamento** | 0,502 | 0,219 | 0,781 | 20–22 | 0 | 1 |
| **SMOTE-NC** | 0,403 | 0,230 | 0,813 | 20–23 | da −2 a +2 | 1 |
| **SMOTE-NC per livello KDIGO** | 0,433 | 0,240 | 0,809 | 21–23 | da 0 a +2 | 1 |
| **CTGAN (esplorativa)** | 0,137 | 0,159 | 0,890 | — | — | — |
| **CTGAN per livello (esplorativa)** | 0,202 | 0,223 | 0,913 | — | — | — |

I casi gravi sono contati alla soglia fissata in validazione incrociata per una sensibilità di 0,90.

<p align="center">
  <img src="analytics/phase_b/05_naive_vs_real.png" width="60%" alt="Sensibilità alla soglia 0,5 e a parità di sensibilità complessiva" />
</p>

> **Un miglioramento solo apparente:** alla soglia convenzionale di 0,5 il bilanciamento sembra efficace. Sul test la sensibilità media sale da 0,044 senza correzione a valori fra 0,403 e 0,646. Quando però i modelli sono confrontati a parità di sensibilità complessiva, nessuna tecnica trova più casi gravi. L'aumento a 0,5 nasce dallo spostamento delle probabilità verso l'alto, non da un modello migliore.

---

### Fase C — Sottogruppo con diabete

- Alla soglia unica fissata in validazione incrociata per una sensibilità di 0,90, sul test i modelli mandano all'esame fra il **97,7% e il 100% degli 88 diabetici**.
- **Significato clinico:** il modello riproduce la raccomandazione delle linee guida di esaminare tutte le persone con diabete. Il valore aggiunto di K-Risk si concentra quindi nella **popolazione senza diabete**: alla soglia 0,07 gli esami inutili evitati ogni 100 persone sono 13,9 nei non diabetici e 1,1 nei diabetici.

<p align="center">
  <img src="analytics/phase_c/01_discrimination_diabetici.png" width="48%" alt="Discriminazione nel sottogruppo con diabete" />
  <img src="analytics/phase_c/02_severe_cases.png" width="48%" alt="Casi gravi nel sottogruppo con diabete" />
</p>

---

### Fase D — Tetto di prestazione e controllo positivo

Per capire se un'AUROC attorno a 0,70 sia un limite dei modelli o dei dati, sono stati condotti due esperimenti:

1. **11 modelli candidati** contro la Random Forest: TabPFN (AUROC 0,710), CatBoost (0,695), LightGBM (0,701), Explainable Boosting Machine (0,692), tri-ensemble (0,703), media dei modelli (0,708) e altri. La regola fissata prima richiedeva almeno +0,01 di AUROC, limite inferiore dell'IC sopra 0 e p di Holm sotto 0,05: nessun candidato la soddisfa (p di Holm ≥ 0,994).
2. **Controllo positivo con l'albumina urinaria (`UmALB`)**, esplicativo: con l'albumina urinaria fra i predittori, l'AUROC di XGBoost passa da 0,696 (0,668–0,724) a **0,933** (0,917–0,949). La pipeline riconosce il segnale quando c'è, quindi il limite viene dall'informazione assente negli esami del sangue. Questo modello è una diagnostica e non stima una capacità predittiva.

<p align="center">
  <img src="analytics/presentation/06_sangue_vs_urina_controllo_positivo.png" width="52%" alt="Controllo positivo: sangue contro urina" />
  <img src="analytics/phase_d/01_candidates.png" width="44%" alt="Confronto dei modelli candidati" />
</p>

---

### Fase E — Modelli aggiuntivi

Dopo le Fasi A–D sono stati confrontati altri **24 modelli**: 11 famiglie nuove (fra cui SVM, k-nearest neighbors, naive Bayes, LDA, QDA, rete neurale MLP), 4 varianti che combinano ACR ed eGFR continui senza soglia, stacking, media dei ranghi e 7 modelli già stimati nelle Fasi A e D. L'AUROC va da 0,626 (SVM) a 0,714 (TabPFN). Nessuno dei 17 candidati migliora l'AUROC o la PR-AUC rispetto alla Random Forest.

---

### Analisi post-hoc — Apprendimento non supervisionato e rischio sotto la soglia

Per capire che cosa vede un algoritmo senza etichette, formula KDIGO e soglie, sono stati stimati modelli **non supervisionati**: k-means con il numero di gruppi scelto dalla gap statistic, misture gaussiane e un autoencoder. Il punteggio è la distanza dal gruppo più numeroso, cioè l'atipicità del soggetto. Gli insiemi di dati sono tre:

1. **Split G (78 colonne, esplicativo):** le 74 variabili ammesse più creatinina sierica, microalbumina, creatinina urinaria e azotemia grezze. Il k-means raggiunge un'AUROC di 0,706 (0,680–0,732) e l'autoencoder di 0,713. Sugli stessi ingressi la Random Forest addestrata con l'etichetta arriva a 0,997: l'informazione per ricostruire KDIGO c'è, ma senza etichetta l'algoritmo non sa quali colonne contino.
2. **Split T (189 colonne, esplicativo):** tutte le colonne del file, compresa la diagnosi già calcolata. Le AUROC salgono a 0,838 (k-means) e 0,840 (autoencoder); con le sole 18 colonne renali e diagnostiche il k-means arriva a 0,993. L'algoritmo legge la diagnosi già scritta nel file, non la scopre.
3. **Sole 74 variabili ammesse (predittivo):** il k-means a quattro gruppi raggiunge 0,648 e l'autoencoder 0,657, meno dei modelli supervisionati. A parità di esami, però, il k-means trova tanti positivi quanti la regola delle linee guida.

<p align="center">
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto2/fig1_profilo_e_ai.png" width="48%" alt="Profilo degli esami e punteggio lungo l'ACR" />
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto7/fig1_ai_sotto_30.png" width="48%" alt="Punteggio non supervisionato sotto la soglia di 30 mg/g" />
</p>

#### Il rischio cresce già sotto i 30 mg/g
Nelle linee guida l'ACR di 30 mg/g funziona come un interruttore. Nel punteggio non supervisionato:
- fra i 28.433 adulti NHANES sani secondo KDIGO, il punteggio cresce di **0,092 deviazioni standard per ogni raddoppio dell'ACR** (IC 95% 0,080–0,104), a parità di età e sesso, **dentro la fascia considerata normale (< 30 mg/g)**;
- in NHANES la mortalità cresce in modo continuo lungo l'ACR, **senza un salto a 30 mg/g**. La soglia clinica è una convenzione operativa su un rischio che varia con continuità.

<p align="center">
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto2/fig3_punti_di_piega.png" width="55%" alt="Punti di piega degli esami lungo l'ACR" />
</p>

---

### Analisi post-hoc — Validazione esterna su NHANES (34.494 adulti)

La trasportabilità è verificata con una **validazione esterna senza riaddestramento** su un'altra popolazione.

- NHANES non contiene tutte le 74 variabili: il modello trasportato è una **Random Forest con le 14 variabili comuni**, stimata una sola volta sui 4.350 soggetti del training e applicata ai **34.494 adulti NHANES 2005–2018 senza ricalibrazione**.
- **Discriminazione:** l'AUROC passa da 0,690 (0,662–0,719) nella coorte di sviluppo a **0,790** (0,784–0,796) in NHANES. Una ragione è la diversa composizione dei positivi: in NHANES il 45,1% ha una filtrazione ridotta, contro il 14,8% della coorte di sviluppo.
- **Casi trovati a parità di esami:** con lo stesso numero di esami delle urine della regola *"diabete o ipertensione noti"* (13.788), il modello trova **410 positivi in più** (4.710 contro 4.300; IC 95% bootstrap 351–469). Un modello riaddestrato su NHANES, usato solo come riferimento, ne troverebbe 526 in più.

<p align="center">
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto3/fig1_reni_o_muscoli.png" width="48%" alt="Reni o muscoli: scomposizione dell'ACR" />
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto3/fig2_piu22_muscoli.png" width="48%" alt="Casi in più con l'ACR corretto per la creatinina urinaria" />
</p>

#### Reni o muscoli?
L'ACR è un rapporto: può salire per più albumina nelle urine, segno di danno renale, o per meno creatinina urinaria, che riflette una minore massa muscolare.
- Il logaritmo dell'ACR è stato scomposto nelle due parti, misurando quanta dell'associazione fra punteggio e ACR passa dalla creatinina urinaria; come controllo, i casi trovati sono stati ricontati con l'ACR riportato alla creatinina urinaria mediana del campione.
- Con questa correzione restano 21 dei 22 positivi in più nella coorte di sviluppo (IC 6–35) e **377 dei 410** in NHANES (IC 317–440): il vantaggio non è un effetto della massa muscolare.

---

### Analisi post-hoc — Mortalità cardiovascolare

Con il collegamento di NHANES ai file di mortalità del NCHS (follow-up mediano 87 mesi, fino al 31 dicembre 2019) si verifica se il punteggio si associ a esiti clinici reali.

<p align="center">
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto4/fig1_mortalita_lungo_acr.png" width="48%" alt="Mortalità lungo l'ACR" />
  <img src="analisi_impatto/04_esperimenti/confine_ai/punto7/fig2_cause_di_morte.png" width="48%" alt="Rischio per causa di morte" />
</p>

#### Risultati del modello di Cox
1. **Nei soggetti sani secondo le linee guida:**
   fra i **28.433 adulti a rischio basso per KDIGO** (ACR < 30 ed eGFR ≥ 60), a parità di età e sesso, ogni deviazione standard in più del punteggio non supervisionato corrisponde a un rischio di **morte cardiovascolare 1,38 volte maggiore** (IC 95% 1,20–1,58) e di morte per tutte le cause 1,14 volte maggiore (1,07–1,21).
2. **A parità di albuminuria:**
   aggiungendo il logaritmo dell'ACR al modello, l'HR per la morte cardiovascolare resta **1,28** (IC 95% 1,12–1,47): il punteggio coglie un rischio che l'ACR da solo non spiega.
3. **Controllo negativo:**
   per le **morti per incidente** l'HR è **1,08** (IC 95% 0,82–1,42), non significativo: il punteggio non segue una fragilità generica.

---

### Analisi post-hoc — Filtrazione ridotta e modello parsimonioso con acido urico

Separare i due criteri KDIGO cambia il quadro:

<p align="center">
  <img src="docs/analytics/capitolo4/fig4_11_filtrazione.png" width="65%" alt="Filtrazione ridotta in NHANES: AUROC e casi trovati" />
</p>

- **Filtrazione ridotta (eGFR < 60):** lascia una traccia negli esami del sangue. Nella coorte di sviluppo l'AUROC va da 0,781 (SCORED) a 0,837 (logistica penalizzata) fra i modelli principali, e arriva a 0,862 con TabPFN (Fase E).
- **Il ruolo dell'acido urico (`SUA`):**
  - aggiunto ai cinque predittori di SCORED (età, sesso, emoglobina, pressione sistolica, diabete), porta l'AUROC in NHANES da 0,886 a **0,914** (0,909–0,919), con un guadagno di 0,028 (da 0,024 a 0,033);
  - esaminando il 5% di NHANES con il punteggio più alto, questo modello trova **1.076 persone con filtrazione ridotta contro le 841 di SCORED** (+235, IC 95% 180–294);
  - il modello più complesso, XGBoost con 14 variabili, si ferma a 0,832: per riconoscere la filtrazione ridotta il modello semplice è il più robusto.

---

## Risultati principali e confronto con lo stato dell'arte

### Tabella riassuntiva delle prestazioni

Coorte di sviluppo, target composito KDIGO. AUROC con IC 95% di DeLong; sensibilità e quota da esaminare sul test alla soglia fissata in validazione incrociata per una sensibilità di 0,90.

| Modello | AUROC OOF [IC 95%] | AUROC test [IC 95%] | Sensibilità sul test | Quota da esaminare sul test | Variabili |
|---|:---:|:---:|:---:|:---:|:---:|
| **Classificatore di maggioranza** | 0,500 | 0,500 | — | — | 0 |
| **Logistica SCORED** | 0,675 [0,646; 0,704] | 0,723 [0,677; 0,769] | 0,937 | 0,813 | 5 |
| **Logistica penalizzata (elastic net)** | 0,697 [0,669; 0,725] | 0,714 [0,668; 0,760] | 0,894 | 0,713 | 74 |
| **Random Forest** | **0,703 [0,676; 0,731]** | **0,743 [0,699; 0,786]** | 0,894 | **0,700** | 74 |
| **XGBoost** | 0,699 [0,671; 0,726] | 0,725 [0,680; 0,771] | 0,887 | 0,734 | 74 |
| **TabPFN (Fase D)** | 0,710 [0,682; 0,737] | non valutato | — | — | 74 |
| *Controllo positivo: XGBoost + `UmALB` (esplicativo)* | *0,933 [0,917; 0,949]* | *non valutato* | — | — | *75* |

Validazione esterna su NHANES, con modelli stimati sulla coorte di sviluppo e applicati senza riaddestramento:

| Modello trasportato | Target | AUROC NHANES [IC 95%] |
|---|---|:---:|
| Random Forest, 14 variabili comuni | composito KDIGO | 0,790 [0,784; 0,796] |
| XGBoost, 14 variabili comuni | eGFR < 60 | 0,832 [0,825; 0,839] |
| SCORED, 5 predittori | eGFR < 60 | 0,886 [0,880; 0,891] |
| **SCORED, 5 predittori + acido urico** | eGFR < 60 | **0,914 [0,909; 0,919]** |

---

### Posizionamento rispetto allo stato dell'arte

| Modello di riferimento | Target clinico | Esami renali fra gli input | AUROC riportata | Ruolo clinico e differenze rispetto a K-Risk |
|---|---|---|:---:|---|
| **K-Risk (questo lavoro)** | eGFR < 60 o ACR ≥ 30 (composito KDIGO) | **Nessuno** | 0,743 (test) / 0,790 (NHANES) | Triage di primo livello per persone senza sintomi; validato su NHANES e sulla mortalità. |
| **SCORED (Bang et al. 2007)** | eGFR < 60 ml/min/1,73 m² | **Proteinuria al dipstick** | 0,88 (validazione interna) / 0,71 (ARIC) | Include un esame delle urine fra i predittori. |
| **MERWACS (Yoo et al. 2026)** | malattia renale, con i due criteri in un'unica etichetta | Nessuno | 0,68–0,70 (test interno) / 0,71–0,73 (KNHANES) | Limitato ad adulti coreani con almeno 50 anni. |
| **Bragg-Gresham et al. (2025)** | albuminuria in adulti senza diabete | Nessuno nel modello base | 0,734 (0,742 con eGFR, acido urico e altri) | Screening dell'albuminuria negli Stati Uniti; la versione estesa usa l'eGFR. |
| **KFRE (Tangri et al. 2016)** | insufficienza renale a 2 e 5 anni | **eGFR e ACR** | 0,90 (2 anni) / 0,88 (5 anni) | Modello prognostico per pazienti con CKD già diagnosticata, non uno strumento di screening. |

---

### Curve di decisione (decision curve analysis)

L'AUROC non dice se usare il modello migliori la decisione su chi esaminare. Il **net benefit** confronta il modello con le due strategie estreme, esaminare tutti o nessuno, pesando ogni esame inutile secondo la soglia di probabilità scelta (Van Calster et al., *Lancet Digit Health*, 2025):

<p align="center">
  <img src="analytics/quality/01_decision_curve.png" width="60%" alt="Curva di decisione: net benefit di K-Risk" />
</p>

- **In validazione incrociata**, sulle 37 soglie fra 0,02 e 0,20, la Random Forest supera entrambe le strategie in 36 casi.
- **Alla soglia 0,07** (si accettano circa 13 esami inutili per ogni caso trovato) evita **13,1 esami inutili ogni 100 persone** rispetto a esaminare tutti, con sensibilità 0,833 e quota da esaminare 0,635. Alla soglia 0,05 il risparmio è di 2,3 esami ogni 100, con sensibilità 0,944.
- **Sul test**, alle soglie 0,07 e 0,10 tutti e quattro i modelli superano entrambe le strategie: a 0,10 evitano fra 29,5 e 33,1 esami inutili ogni 100 persone, a 0,07 fra 12,8 e 19,2.
- Il costo per caso trovato, con il costo di un test ACR fissato in `configs/config.yaml`, è in [`analytics/quality/03_costs.png`](analytics/quality/03_costs.png).

---

### Insieme di test e affermazioni fissate prima dell'apertura

L'insieme di test (1.451 soggetti, 142 positivi, 23 casi gravi, 88 diabetici) è stato aperto una sola volta, il 22 settembre 2026, dopo aver fissato modelli, soglie e criteri di lettura. Tutte e cinque le affermazioni superano il criterio fissato:

- **A (la discriminazione stimata in validazione incrociata si conferma):** in tre modelli su quattro l'AUROC out-of-fold cade dentro l'IC 95% del test; per SCORED resta appena sotto il limite inferiore, perché sul test il modello va meglio (Random Forest: OOF 0,703 → test 0,743).
- **B (nessuna tecnica di bilanciamento riconosce più casi gravi):** sui 23 casi gravi le differenze vanno da −2 a +2, con p di Holm pari a 1.
- **C (alla soglia globale il modello segnala quasi tutti i diabetici):** fra gli 88 diabetici del test la quota mandata all'esame va dal 97,7% al 100%.
- **D (il modello ha utilità clinica):** alle soglie 0,07 e 0,10 tutti e quattro i modelli superano sia "esaminare tutti" sia "nessuno".
- **E (alla soglia 0,5 il bilanciamento migliora solo in apparenza):** la sensibilità media sale da 0,044 senza correzione a 0,403–0,646 con le sei tecniche principali, ma il vantaggio scompare a parità di sensibilità complessiva.

---

## Piattaforma web

Una piattaforma interattiva presenta i risultati della tesi ed è pubblicata con **GitHub Pages**:

**Sito:** [https://kekkocoppola.github.io/K-Risk/](https://kekkocoppola.github.io/K-Risk/)  
**Sorgente:** [`docs/index.html`](docs/index.html), [`docs/app.js`](docs/app.js), [`docs/data.js`](docs/data.js), [`docs/i18n.js`](docs/i18n.js), [`docs/app.css`](docs/app.css)

<p align="center">
  <img src="docs/analytics/prototipo/fig3_prototipo.png" width="70%" alt="Schermata della piattaforma web di K-Risk" />
</p>

### Caratteristiche della piattaforma
1. **Quattordici schede** che seguono l'ordine della tesi: introduzione, dataset, pre-elaborazione, caratteristiche in ingresso, riconoscimento dei marcatori, livelli KDIGO, bilanciamento, modelli esplorativi, modelli non supervisionati, utilità clinica, insieme di test, validazione esterna, spiegabilità e verifiche, galleria delle figure.
2. **Nessun framework:** JavaScript, HTML e CSS scritti a mano; dall'esterno si caricano solo i font (Google Fonts).
3. **Due lingue:** testi, etichette e tabelle in italiano e in inglese, con un selettore della lingua.
4. **Figure della tesi:** le stesse figure del documento, ingrandibili a schermo intero dalla galleria.

---

## Riproducibilità ed esecuzione

Il progetto è governato da un'unica configurazione ([`configs/config.yaml`](configs/config.yaml)), con seme casuale fissato a `42`.

### 1. Installazione e configurazione dell'ambiente

```bash
# Clonazione del repository
git clone https://github.com/KekkoCoppola/K-Risk.git
cd K-Risk

# Creazione dell'ambiente virtuale
python -m venv .venv

# Attivazione dell'ambiente virtuale
source .venv/bin/activate       # Linux / macOS
.venv\Scripts\activate          # Windows PowerShell

# Installazione delle dipendenze con le versioni fissate
pip install -r requirements-lock.txt
```

### 2. Esecuzione della pipeline sperimentale

I moduli si eseguono in sequenza dalla radice del repository:

```bash
# Test automatici
python -m pytest

# Split e imputazione
python -m src.data.split                      # train e test stratificati
python -m src.data.imputation                 # confronto dei metodi di imputazione
python -m src.data.imputed                    # cache dei fold con MissForest

# Fase A (modelli primari in cross-validation annidata)
python -m src.models.phase_a                  # addestramento con ottimizzazione Optuna
python -m src.models.evaluation               # metriche out-of-fold
python -m src.models.interpretation           # odds ratio e valori SHAP

# Fase B (tecniche di bilanciamento)
python -m src.data.augmented                  # dataset bilanciati per ciascun fold
python -m src.models.phase_b                  # addestramento con pesi, SMOTE-NC e CTGAN
python -m src.models.evaluation_b             # valutazione e confronto a parità di sensibilità

# Fasi C, D ed E e utilità clinica
python -m src.models.phase_c                  # sottogruppo con diabete
python -m src.models.phase_d --help           # candidati, diagnostiche, controllo positivo
python -m src.models.phase_e --help           # modelli aggiuntivi
python -m src.models.clinical_utility         # curve di decisione, punti operativi e costi

# Insieme di test: controlli senza aprirlo
python -m src.models.final_test --check

# Grafici riassuntivi dei risultati
python -m src.analytics.presentation_charts
```

Le analisi post-hoc (non supervisionato, NHANES, mortalità, filtrazione) e le figure del capitolo 4 della tesi sono in [`analisi_impatto/`](analisi_impatto/README.md), con il loro ordine di esecuzione. I dati NHANES non sono nel repository: il README di `analisi_impatto` indica quali file pubblici scaricare.

---

## Struttura del repository

```
K-Risk/
├── analisi_impatto/           Analisi post-hoc: non supervisionato, NHANES, mortalità, filtrazione
│   ├── codice/                Script, divisi per analisi (fra cui capitolo4/ per le figure della tesi)
│   └── 04_esperimenti/        Risultati aggregati (CSV, figure, log)
├── analytics/                 Risultati e grafici della pipeline principale
│   ├── dataset/               Descrizione del dataset e del target
│   ├── split/                 Stratificazione train/test
│   ├── preprocessing/         Mappa delle variabili, AUC univariata, confronto di imputazione
│   ├── phase_a/ … phase_e/    Risultati out-of-fold, valutazioni e figure delle Fasi A–E
│   ├── quality/               Calibrazione, curve di decisione e costi
│   ├── presentation/          Figure riassuntive dei risultati
│   └── test/                  Risultati dell'unica apertura dell'insieme di test
├── configs/
│   └── config.yaml            Percorsi, seme, soglie, gruppi di variabili e protocolli
├── data/
│   ├── raw/                   Dataset originale (CC BY 4.0) e dizionario delle variabili
│   └── processed/             Train e test generati dagli script (non versionati)
├── docs/                      Piattaforma web (GitHub Pages) e tesi
│   ├── analytics/             Figure usate dal sito e dalla tesi
│   ├── charts/                Figura riassuntiva dei risultati
│   ├── thesis/                Sorgente LaTeX della tesi (main.tex, bib.bib) e PDF
│   ├── app.js / app.css       Logica e stile della piattaforma
│   ├── data.js / i18n.js      Dati e testi in italiano e inglese
│   └── index.html             Pagina della piattaforma
├── src/                       Codice Python della pipeline
│   ├── config.py              Lettura della configurazione
│   ├── data/                  Caricamento, target, preprocessing, split, imputazione
│   ├── models/                Modelli, CV annidata, Fasi A–E, valutazione, test finale
│   └── analytics/             Generazione dei grafici e dei report
├── tests/                     Test automatici (pytest)
├── CITATION.cff               Metadati di citazione
├── LICENSE                    Licenza MIT
├── README.md / README_EN.md   Questo documento, in italiano e in inglese
└── requirements.txt           Dipendenze (versioni esatte in requirements-lock.txt)
```

---

## Limiti dichiarati ed etica

In linea con le indicazioni per la trasparenza dei modelli predittivi in sanità (**TRIPOD+AI**):

1. **Dati trasversali, una sola misura:** KDIGO richiede che l'alterazione persista per **almeno 3 mesi**. Con una sola rilevazione per soggetto il modello stima la **presenza attuale di marcatori di danno renale**, non una diagnosi di malattia cronica, e non si può escludere un danno acuto transitorio.
2. **Coorte di sviluppo specifica:** i dati vengono da un'indagine su adulti di una sola etnia, per lo più giovani e sani. La validazione esterna su NHANES mostra che il modello si trasporta, ma l'uso in un altro sistema sanitario richiede una verifica e una ricalibrazione locali.
3. **Unità e raccolta:** l'unità dell'ACR non è documentata (`UMAUCR` = 176,8 × `UmALB` / `UCRE`), e la prevalenza dei positivi varia fra il 4,5% e il 24,5% nelle 39 giornate di raccolta. La validazione incrociata non separa le giornate.
4. **Limite dell'albuminuria negli esami del sangue:** l'albuminuria isolata lascia poca traccia negli esami del sangue di routine, e su questo criterio l'AUROC non supera 0,694.
5. **Dichiarazione d'uso:** **K-Risk è un progetto di ricerca accademica.** Non è un dispositivo medico (*Medical Device Software* ai sensi del Regolamento UE 2017/745), non ha marcatura CE né approvazione FDA e non è destinato a formulare diagnosi o a decidere terapie senza un medico.

---

## Citazione e licenza

Se usi il codice, la metodologia o i risultati di questo progetto, cita sia questo repository sia la fonte dei dati.

### Come citare questo lavoro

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

### Riferimenti principali
- **Dataset:** Li, J. et al. *A bimodal dataset for diabetes research.* Scientific Data **13**, 652 (2026). [doi:10.1038/s41597-026-06923-y](https://doi.org/10.1038/s41597-026-06923-y)
- **NHANES:** Centers for Disease Control and Prevention (CDC). *National Health and Nutrition Examination Survey Data (2005–2018).* Hyattsville, MD: U.S. Department of Health and Human Services, CDC.
- **Linee guida KDIGO:** Stevens, P. E. et al. *KDIGO 2024 Clinical Practice Guideline for the Evaluation and Management of Chronic Kidney Disease.* Kidney Int **105**(4S), S117–S314 (2024). [doi:10.1016/j.kint.2023.10.018](https://doi.org/10.1016/j.kint.2023.10.018)
- **Equazione CKD-EPI 2021:** Inker, L. A. et al. *New Creatinine- and Cystatin C–Based Equations to Estimate GFR without Race.* N Engl J Med **385**(19), 1737–1749 (2021). [doi:10.1056/NEJMoa2102953](https://doi.org/10.1056/NEJMoa2102953)
- **Valutazione e net benefit:** Van Calster, B. et al. *Evaluation of performance measures in predictive artificial intelligence models to support medical decisions: overview and guidance.* Lancet Digit Health **7**(12), 100916 (2025). [doi:10.1016/j.landig.2025.100916](https://doi.org/10.1016/j.landig.2025.100916)

### Licenze
- **Codice sorgente:** licenza [MIT](LICENSE) © 2026 Francesco Coppola.
- **Dataset grezzo:** licenza [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), degli autori originali (*Li et al.*).

---

<div align="center">

**Francesco Coppola**  
*Dipartimento di Informatica · Università degli Studi di Salerno*  
ORCID: [0009-0009-0758-8226](https://orcid.org/0009-0009-0758-8226) · GitHub: [@KekkoCoppola](https://github.com/KekkoCoppola)

</div>
