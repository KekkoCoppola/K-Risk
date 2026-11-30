/**
 * K-Risk · Prototipo interattivo della tesi: testi in italiano e in inglese.
 * Ogni testo è preso dalla tesi (docs/thesis/main.tex, snapshot SHA-256 a65b486d…40bc8ab);
 * il commento sopra ogni chiave indica la riga di origine ("ui" = etichetta dell'interfaccia).
 * I numeri sono scritti come token {{0.703}}: app.js li formatta per lingua
 * (IT: virgola decimale e punto delle migliaia; EN: punto decimale e virgola delle migliaia).
 * L'inglese è la traduzione dell'italiano, senza aggiunte.
 */
window.KRISK_I18N = {
  translations: {
    it: {
      // ui (titolo della pagina)
      ui_page_title: "K-Risk · Prototipo interattivo",
      // r.1069
      ui_page_description: "Per consultare i risultati senza aprire il codice è stato realizzato un prototipo interattivo.",
      // ui
      ui_nav_scroll_prev: "Scorri schede a sinistra",
      // ui
      ui_nav_scroll_next: "Scorri schede a destra",
      // ui
      ui_tour_label: "Tour del progetto",
      // ui
      ui_prev: "← Scheda precedente",
      // ui
      ui_next: "Scheda successiva →",
      // ui
      ui_counter: "Scheda {n} di {tot}",
      // r.1069
      ui_lang_btn: "Passa alla versione in inglese",
      // ui
      ui_lang_label: "EN",
      // ui
      ui_theme_btn: "Cambia tema (chiaro / scuro)",
      // ui
      ui_zoom: "Clicca per ingrandire",
      // ui
      ui_close: "Chiudi",
      // ui
      ui_figure: "Figura",
      // ui
      ui_table: "Tabella",
      // ui
      ui_in_thesis: "Nella tesi:",
      // r.1071
      ui_gallery_search: "Cerca un grafico per titolo…",
      // ui
      ui_gallery_empty: "Nessun grafico ha un titolo che contiene il testo cercato.",
      // r.1071
      ui_disclaimer: "Il prototipo non stima il rischio di una singola persona e non è uno strumento clinico.",
      // ui
      ui_nav_label: "Schede del prototipo",

      // r.70, r.80, r.83 (frontespizio)
      hero_kicker: "Tesi di laurea · Corso di Laurea Triennale in Informatica",
      // r.83
      hero_title: "Profili Clinici e Metabolici per l'Individuazione del Danno Renale Occulto: Modelli di Machine Learning e Stratificazione KDIGO",
      // r.1069
      hero_subtitle: "Per consultare i risultati senza aprire il codice è stato realizzato un prototipo interattivo.",
      // r.435
      hero_levels_label: "Soggetti eleggibili per livello di rischio KDIGO (Tabella 3.1)",
      // r.428
      hero_stat_eligible: "soggetti eleggibili",
      // r.430
      hero_stat_positives: "positivi ({{9.77}}%)",
      // r.635
      hero_stat_vars: "variabili ammesse",
      // r.529
      hero_stat_nhanes: "soggetti NHANES (popolazione esterna)",
      // r.428, r.430, r.635, r.529
      hero_n_eligible: "{{5801}}",
      hero_n_positives: "567",
      hero_n_vars: "74",
      hero_n_nhanes: "{{34494}}",

      // r.441-444 (Tabella 3.1)
      lvl_basso: "Basso",
      lvl_moderato: "Moderato",
      lvl_alto: "Alto",
      lvl_molto_alto: "Molto alto",
      // r.446
      t_totale: "Totale",

      // ui: etichette della navigazione (titoli delle sezioni della tesi, abbreviati)
      nav_intro: "Introduzione",
      nav_dataset: "Dataset",
      nav_pre: "Pre-elaborazione",
      nav_feat: "Caratteristiche in ingresso",
      nav_rec: "Riconoscimento dei marcatori",
      nav_liv: "Livelli KDIGO",
      nav_bil: "Bilanciamento",
      nav_esp: "Modelli esplorativi",
      nav_ns: "Non supervisionati",
      nav_ut: "Utilità clinica",
      nav_test: "Insieme di test",
      nav_ext: "Validazione esterna",
      nav_ver: "Spiegabilità e verifiche",
      nav_gal: "Galleria",

      // ===== Scheda: Introduzione =====
      // r.115
      intro_h2: "Introduzione",
      // ui
      intro_ref: "Capitolo 1 (Sez. 1.1, 1.4) · Capitolo 3 (Sez. 3.1) · Capitolo 5",
      // r.120
      intro_h_ckd: "Cap. 1 · 1.1 La malattia renale cronica",
      // r.123
      intro_p_ckd1: "Secondo KDIGO (Stevens et al., 2024), la CKD è un'alterazione renale persistente ≥ 3 mesi identificata da <code>eGFR &lt; 60</code> mL/min/{{1.73}} m² o <code>ACR ≥ 30</code> mg/g, con rischio diviso in quattro livelli (basso, moderato, alto, molto alto). La tesi misura che cosa riconosce un modello dai soli dati di una visita di routine, senza esami renali.",
      // r.161
      intro_h_obj: "Cap. 1 · 1.4 Obiettivi della tesi",
      // r.164
      intro_obj1: "<strong>Predizione senza <em>leakage</em>:</strong> stimare i marcatori KDIGO (e i due criteri separatamente) dai soli dati di routine.",
      // r.165-166
      intro_obj2: "<strong>Stratificazione KDIGO:</strong> verificare se il punteggio rispetta i livelli di gravità.",
      // r.167
      intro_obj3: "<strong>Non supervisionati:</strong> confrontare metodi senza etichette con i modelli supervisionati e KDIGO.",
      // r.168
      intro_obj4: "<strong>Confronto con la pratica:</strong> verificare se, a parità di esami, il modello trova più casi della regola su diabete e ipertensione.",
      // r.169
      intro_obj5: "<strong>Trasporto esterno:</strong> applicare i modelli senza riaddestramento a una coorte esterna.",
      // r.188-197 (Figura 1.1)
      intro_flow1: "Dataset pubblico (coorte ospedaliera)",
      intro_flow2: "Etichetta: marcatori KDIGO",
      intro_flow3: "Separazione dell'insieme di test",
      intro_flow4: "Esclusione degli esami renali",
      intro_flow5: "Modelli di complessità crescente",
      intro_flow6: "Bilanciamento delle classi e sottogruppo diabetico",
      intro_flow7: "Confronto con i livelli KDIGO",
      intro_flow8: "Apprendimento non supervisionato",
      intro_flow9: "Conferma sull'insieme di test",
      intro_flow10: "Validazione su coorte esterna",
      // r.210
      intro_flow_cap: "Schema della procedura (Capitolo 1, Figura 1.1; dettagli e parametri nel Capitolo 3).",
      // r.351
      intro_h_rules: "Cap. 3 · 3.1 Quadro d'insieme della procedura",
      // r.353
      intro_p_rules1: "Da {{5922}} soggetti e 190 colonne: i modelli a 74 variabili sono valutati in cross-validation e confermati una sola volta sul test interno; quelli sulle 14 variabili comuni a NHANES (definiti post-test) passano direttamente alla coorte esterna. Valgono tre regole:",
      // r.355
      intro_rule1: "<strong>Input:</strong> nelle analisi <em>predittive</em> gli esami renali definiscono solo l'etichetta; sono ammessi soltanto nelle analisi <em>esplicative</em>.",
      // r.355
      intro_rule2: "<strong><em>Leakage</em>:</strong> ogni stima dai dati (scaling, imputazione, bilanciamento, tuning) avviene dentro il fold di training (Kapoor &amp; Narayanan, 2023). La soglia fa eccezione: scelta out-of-fold nei modelli principali e congelata prima del test.",
      // r.355
      intro_rule3: "<strong>Protocollo:</strong> le analisi decise dopo i risultati iniziali sono dichiarate esplorative.",
      // r.1067
      intro_h_proto: "3.9 Prototipo interattivo",
      // r.1069, r.1071
      intro_p_proto: "Per consultare i risultati senza aprire il codice è stato realizzato un prototipo interattivo. Si tratta di un'applicazione web statica in cui è possibile visualizzare un tour interattivo del progetto. È disponibile in italiano e in inglese all'indirizzo <a href=\"https://kekkocoppola.github.io/K-Risk/\" target=\"_blank\" rel=\"noopener noreferrer\">https://kekkocoppola.github.io/K-Risk/</a>. Le schede seguono l'ordine della procedura. Una galleria raccoglie i grafici con una ricerca per titolo, e una scheda permette di variare la soglia di probabilità per leggerne l'effetto sull'utilità clinica (Van Calster et al., 2025).",
      // r.1084
      intro_p_code: "Il codice è disponibile all'indirizzo <a href=\"https://github.com/KekkoCoppola/K-Risk\" target=\"_blank\" rel=\"noopener noreferrer\">https://github.com/KekkoCoppola/K-Risk</a>.",
      c5_sum: "In breve: conclusioni (Capitolo 5)",
      c5_p: "Il presente lavoro misura che cosa un modello riconosce della malattia renale cronica a partire dai soli dati di routine, senza alcun esame renale, e confronta il risultato con la pratica clinica e con una seconda popolazione.",
      c5_h_contr: "Contributi",
      c5_h_lim: "Limiti",
      c5_h_svi: "Sviluppi futuri",
      c5_c1: "La filtrazione ridotta si riconosce con un'AUROC fino a {{0.837}}, mentre l'albuminuria non va oltre {{0.685}}, e il bersaglio composito segue la seconda perché ne è dominato.",
      c5_c2: "Pur addestrato su un'etichetta binaria, il modello rispetta la gravità clinica: mette in ordine i livelli, ma non li ricostruisce.",
      c5_c3: "Il modello non supervisionato non ritrova KDIGO, ma fra i sani secondo KDIGO il suo punteggio cresce con l'albuminuria già sotto la soglia.",
      c5_c4: "A parità di esami il modello trova più malati della regola in uso: {{22}} positivi in più (IC 95% da {{6}} a {{38}}).",
      c5_c5: "Applicata senza riaddestramento a {{34494}} adulti statunitensi, la Random Forest trova {{410}} positivi in più della regola (da {{351}} a {{469}}).",
      c5_c6: "Il vantaggio del bilanciamento delle classi è apparente: a sensibilità complessiva fissata nessuna tecnica trova più casi gravi.",
      c5_l1: "L'etichetta deriva da una sola rilevazione per soggetto, e le unità dell'albumina e della creatinina urinarie non sono documentate.",
      c5_l2: "I dati provengono da un solo reparto e da una sola minoranza etnica.",
      c5_l3: "Il guadagno di {{22}} casi sulla regola delle linee guida non è una stima cieca.",
      c5_l4: "Sulla popolazione esterna il modello usa le sole {{14}} variabili comuni, e le probabilità trasportate sottostimano il rischio.",
      c5_l5: "L'analisi della mortalità è stata decisa dopo i risultati principali e resta un'associazione osservazionale, non un effetto causale.",
      c5_l6: "Il modello non sostituisce l'esame delle urine.",
      c5_s1: "Una coorte con due misure dell'ACR a distanza di almeno tre mesi, e con unità documentate, darebbe un'etichetta conforme alla definizione KDIGO.",
      c5_s2: "Il confronto a parità di esami va confermato su una coorte che non abbia partecipato alla scelta del modello.",
      c5_s3: "Il posto del modello è il primo passo di uno screening in due tempi, in cui il modello sceglie chi inviare all'esame delle urine.",
      c5_s4: "Il prototipo interattivo, che oggi mostra solo risultati aggregati, potrebbe diventare lo strumento con cui calcolare il rischio individuale.",

      // ===== Scheda: Dataset =====
      // r.415
      ds_h2: "Dataset e vincoli strutturali",
      // ui
      ds_ref: "Capitolo 3 (Sez. 3.2.1–3.2.3)",
      // r.419
      ds_h_orig: "Cap. 3 · 3.2.1 Origine e formato",
      // r.422
      ds_p_orig1: "Dataset pubblico su Zenodo (<code>10.5281/zenodo.18270337</code> v10, CC BY 4.0; Li et al., 2026): {{5922}} righe, 190 colonne, indagine trasversale su adulti di etnia Jinuo (Jiang et al., 2016) raccolta in 39 giornate (feb–apr 2012), senza follow-up e con dizionario privo di unità di misura.",
      // r.426
      ds_h_pop: "Cap. 3 · 3.2.2 Popolazione analizzabile e sbilanciamento",
      // r.428-430
      ds_p_pop1: "Esclusi 121 soggetti senza i dati per l'etichetta; restano {{5801}} eleggibili (18–91 anni, mediana 39; {{53.1}}% donne; 351 diabetici) con 567 positivi ({{9.77}}%): 509 con ACR ≥ 30 mg/g (33 anche eGFR &lt; 60) e 58 con solo eGFR &lt; 60 (Tabella 3.1, Figura 3.2).",
      // r.435
      t31_cap: "Soggetti eleggibili per livello di rischio KDIGO, nell'intera coorte e fra i diabetici. Il livello basso coincide con y = 0, gli altri tre con y = 1.",
      // r.439
      t31_h1: "Livello KDIGO",
      t31_h2: "Coorte",
      t31_h3: "Diabetici",
      // r.454
      fig32_title: "Soggetti eleggibili nelle celle della classificazione KDIGO",
      // r.454
      fig32_cap: "Soggetti eleggibili nelle celle della classificazione KDIGO (categorie di filtrazione G1–G5 per categorie di albuminuria A1–A3), colorate per livello di rischio. La massa dei positivi sta nelle celle G1–G2 con A2: il bersaglio è dominato dall'albuminuria con filtrazione conservata, mentre i livelli alto e molto alto contano insieme 94 soggetti.",
      // r.458
      ds_h_crit: "Cap. 3 · 3.2.3 Criticità dei dati di partenza",
      // r.460
      ds_p_crit: "Prima di descrivere la procedura conviene dichiarare i limiti dei dati, perché motivano molte delle scelte.",
      // r.464
      ds_crit1: "<strong>Unità non documentate.</strong> Sulle {{4350}} righe del training vale, a meno dell'arrotondamento, <code>UMAUCR</code> = {{176.8}} · <code>UmALB</code>/<code>UCRE</code>, ma le unità di <code>UmALB</code> e <code>UCRE</code> non sono documentate. Se la creatinina urinaria fosse in mg/dL il fattore corretto sarebbe 100, e la soglia di 30 mg/g corrisponderebbe a <code>UMAUCR</code> ≥ {{53.04}}. L'effetto è misurato con un'analisi di sensibilità.",
      // r.466
      ds_crit2: "<strong>Colonna <code>GFR</code> non standard.</strong> I valori presenti nella colonna <code>GFR</code> non sono riconducibili ad alcuna equazione nota (CKD-EPI 2009 e 2021, MDRD, MDRD cinese, Cockcroft-Gault). L'eGFR è quindi ricalcolato mediante CKD-EPI 2021 basata sulla sola creatinina, senza coefficiente etnico (Inker et al., 2021).",
      // r.468
      ds_crit3: "<strong>Codice 9 per “sconosciuto”.</strong> In 26 colonne il dizionario usa 9 come valore mancante.",
      // r.470
      ds_crit4: "<strong>Valori mancanti.</strong> Il 38% dei soggetti del training ha almeno un valore mancante fra le variabili in ingresso.",
      // r.472
      ds_crit5: "<strong>Struttura per giornata di raccolta.</strong> La prevalenza dei positivi varia fra il {{4.5}}% e il {{24.5}}% nelle 39 giornate. Nelle giornate con creatinina urinaria mediana più bassa la quota di ACR ≥ 30 cresce, mentre l'albumina urinaria non segue lo stesso andamento (Figura 3.3). La giornata non entra fra i predittori.",
      // r.474
      ds_crit6: "<strong>Sbilanciamento e livelli gravi rari.</strong> I positivi sono il {{9.77}}% e il livello molto alto conta 27 soggetti. Il problema guida la separazione del test e le tecniche di bilanciamento.",
      // r.480
      fig33_title: "Giornate di raccolta del training",
      // r.480
      fig33_cap: "Giornate di raccolta del training (area del punto proporzionale ai soggetti). A sinistra, la quota di soggetti con ACR ≥ 30 diminuisce al crescere della creatinina urinaria mediana della giornata (rho di Spearman {{-0.70}}); a destra, l'albumina urinaria mediana non mostra la stessa relazione (+{{0.16}}). Parte della variazione dell'ACR fra giornate dipende quindi dal denominatore del rapporto e non dall'albuminuria.",

      // ===== Scheda: Pre-elaborazione =====
      // r.543
      pre_h2: "Pre-elaborazione e preparazione del dato",
      // ui
      pre_ref: "Capitolo 3 (Sez. 3.3)",
      // r.547
      pre_h_lab: "Cap. 3 · 3.3.1 Costruzione dell'etichetta",
      // r.549, r.556, r.560
      pre_p_lab1: "Etichetta KDIGO (Stevens et al., 2024) con eGFR CKD-EPI 2021 senza coefficiente etnico (Inker et al., 2021): <code>y = 1[ACR ≥ 30 ∨ eGFR &lt; 60]</code>. I 4 livelli di rischio (basso, moderato, alto, molto alto) servono solo per stratificazione, valutazione e due tecniche di bilanciamento.",
      // r.562-566
      pre_p_lab3: "Scartate la colonna nefropatia diabetica (coincide con sola albumina urinaria ≥ 30, 455/456 casi) e il bersaglio a 4 classi (solo 27 casi molto alti).",
      // r.569
      pre_h_split: "Cap. 3 · 3.3.2 Separazione dell'insieme di test",
      // r.573
      pre_p_split2: "Holdout 75/25 stratificato su 8 strati (4 livelli KDIGO × 2 stati di diabete, seme 42): {{4350}} in training (425 positivi: 354 moderati, 50 alti, 21 molto alti) e {{1451}} in test (142 positivi: 119, 17, 6) (Tabella 3.4).",
      // r.578
      t34_cap: "Numerosità del test per tre proporzioni di split, a parità di seme e stratificazione.",
      // r.582
      t34_h1: "Split",
      t34_h2: "Test",
      t34_h3: "Positivi test",
      t34_h4: "Positivi training",
      t34_h5: "Molto alto test",
      t34_h6: "Diabetici positivi test",
      // r.591
      pre_p_split3: "La stratificazione sui livelli KDIGO garantisce 6 casi molto alti nel test, contro 1–14 stratificando solo su y e 0–15 senza stratificazione su {{1000}} split (Figura 3.4).",
      // r.596
      fig34_title: "Simulazione di {{1000}} split 75/25",
      // r.596
      fig34_cap: "Simulazione di {{1000}} split 75/25: non stratificati (sinistra) vs stratificati sul solo bersaglio (destra). Lo split adottato (linea blu) garantisce sempre 6 casi molto alti nel test.",
      // r.600, r.605, r.607
      pre_p_split4: "Equilibrio training/test verificato via SMD (&lt; {{0.1}}, max {{0.059}} sulla pressione sistolica). Scartati lo split temporale (copre solo ~2 mesi) e l'uso della sola CV.",
      // r.609
      pre_h_cod: "Cap. 3 · 3.3.3 Codifica",
      // r.611
      pre_p_cod: "Sesso 0/1; ipertensione 1/0 (campi vuoti = non nota); fumo, alcol e tè 0/1/2. Niente one-hot per evitare combinazioni sintetiche impossibili.",
      // r.613
      pre_h_imp: "Cap. 3 · 3.3.4 Standardizzazione e imputazione",
      // r.615
      pre_p_imp1: "Escluse le colonne con oltre il 15% di mancanti (max ammesso {{13.1}}%, tè); il 38% del training ha almeno un mancante.",
      // r.617
      pre_p_imp2: "Due stadi per fold: (1) z-score sulle 60 continue (solo osservati) e moda sulle categoriche; (2) MissForest iterativo sulle 74 variabili, senza indicatori di mancante per non catturare la giornata di raccolta.",
      // r.627
      pre_p_imp4: "Confronto su 5 fold (mediana, k-NN k = 5, MICE, MissForest): prestazioni a valle equivalenti; scelto MissForest per minor errore di ricostruzione in 5 fold su 5 (RMSE {{0.734}} ± {{0.066}} vs {{0.793}} k-NN; Hastie et al., 2009).",

      // ===== Scheda: Caratteristiche in ingresso =====
      // r.629
      feat_h2: "Caratteristiche in ingresso",
      // ui
      feat_ref: "Capitolo 3 (Sez. 3.4)",
      // r.633
      feat_h_amm: "Cap. 3 · 3.4.1 Variabili ammesse",
      // r.635
      feat_p_amm: "74 variabili ammesse (60 numeriche, 14 categoriche; Tabella 3.5); unità verificate ricalcolando 12 formule note (BMI, HOMA-IR, FIB-4, indici eritrocitari), rapporto mediano osservato/atteso = 1.",
      // r.640
      t35_cap: "Le 74 variabili in ingresso, raggruppate per famiglia (N = numerica, C = categorica o ordinale).",
      // r.644
      t35_h1: "Famiglia",
      t35_h2: "Variabili",
      t35_h3: "Tipo",
      t35_h4: "n",
      // r.646-657
      t35_f1: "Anagrafica",
      t35_f2: "Antropometria e composizione corporea",
      t35_f3: "Parametri emodinamici",
      t35_f4: "Metabolismo glucidico e insulinico",
      t35_f5: "Lipidi",
      t35_f6: "Funzione epatica e proteine",
      t35_f7: "Acido urico",
      t35_f8: "Emocromo",
      t35_f9: "Anamnesi",
      t35_f10: "Complicanze microvascolari non renali",
      t35_f11: "Stili di vita",
      t35_f12: "Sierologia",
      // r.664
      feat_h_esc: "Cap. 3 · 3.4.2 Variabili escluse",
      // r.666
      feat_p_esc: "Le 116 colonne escluse sono riportate per motivo nella Tabella 3.6 e nella Figura 3.5.",
      // r.671
      t36_cap: "Colonne escluse dall'ingresso, per motivo.",
      // r.675
      t36_h1: "Motivo",
      t36_h2: "n",
      t36_h3: "Esempi e ragione",
      // r.677-688
      t36_m1: "Leakage del bersaglio",
      t36_e1: "<code>SCRE</code>, <code>UMAUCR</code>, <code>UmALB</code>, <code>UCRE</code>, <code>GFR</code>, <code>DN</code> e i flag derivati: definiscono il bersaglio o ne sono una copia",
      t36_m2: "Esami e diagnosi renali",
      t36_e2: "<code>BUN</code>, <code>RF</code>: misurano la funzione renale; <code>RF</code> è la diagnosi già nota",
      t36_m3: "Amministrative",
      t36_e3: "<code>NO</code>, <code>Data</code>, <code>filter</code>, <code>GAnum</code>, <code>GAstudy</code>: non descrivono il soggetto",
      t36_m4: "Non documentate",
      t36_e4: "<code>VAR00001</code>, <code>ALT.1</code>, <code>DF</code>: senza etichetta o con codifica incoerente con il dizionario",
      t36_m5: "Vuote o di sottogruppo",
      t36_e5: "oltre il 50% di mancanti, costanti, o compilate solo da fumatori e bevitori",
      t36_m6: "Questionario di conoscenza",
      t36_e6: "misurano la conoscenza del diabete, non lo stato di salute",
      t36_m7: "Derivati a soglia",
      t36_e7: "categorie di variabili continue già presenti (<code>BMI25</code>, <code>Anemia</code>, <code>AgeGroup</code>, …)",
      t36_m8: "Misure duplicate",
      t36_e8: "<code>Waist2</code>, seconda misura della vita (r = {{0.86}} con <code>waist1</code>)",
      t36_m9: "Combinazioni lineari",
      t36_m10: "Comorbidità con codice 9",
      t36_e10: "oltre il 15% di mancanti dopo la ricodifica di 9 come mancante",
      t36_m11: "Indici instabili",
      t36_e11: "<code>Homaβ</code>: diverge per glicemie vicine a {{3.5}}",
      t36_m12: "Mancanti oltre il 15%",
      // r.698
      fig35_title: "Destinazione delle 190 colonne del dataset",
      // r.698
      fig35_cap: "Destinazione delle 190 colonne del dataset. Le esclusioni più numerose riguardano i derivati a soglia e le colonne vuote, che non portano informazione nuova; quelle per leakage sono 16 e comprendono tutte le grandezze da cui è calcolato il bersaglio.",
      // r.702
      feat_p_kept: "Escluse 116 colonne (Tabella 3.6, Figura 3.5); mantenuti gli indici clinici continui non lineari (BMI, rapporto vita-fianchi, HOMA-IR, Gutt, FIB-4, AST/ALT).",
      // r.704
      feat_h_leak: "Cap. 3 · 3.4.3 Controllo del leakage residuo",
      // r.706
      feat_p_leak: "Asserzione in codice contro colonne renali/leakage/codice 9 e controllo dell'AUROC univariata sul training (&lt; soglia {{0.75}}): max {{0.653}} (<code>Age</code>), <code>ALP</code> ({{0.631}}), <code>FIB4</code> ({{0.623}}), <code>Bpsys</code> ({{0.610}}) (Figura 3.6).",
      // r.711
      fig36_title: "AUROC univariata sul training delle prime 12 variabili in ingresso e delle colonne renali escluse",
      // r.711
      fig36_cap: "AUROC univariata sul training: prime 12 variabili in ingresso (blu) vs colonne renali escluse (arancione). Nessun ingresso supera la soglia di allarme {{0.75}}.",
      // r.715
      feat_h_cons: "Cap. 3 · 3.4.4 Variabili conseguenza",
      // r.717
      feat_p_cons: "7 variabili alterabili dalla CKD stessa (emoglobina, globuli rossi, ematocrito, acido urico, albumina, proteine totali, albumina glicata) restano nell'insieme principale e sono escluse in una verifica di sensibilità a 67 variabili.",

      // ===== Scheda: Riconoscimento dei marcatori =====
      // r.1090
      rec_h2: "Riconoscimento dei marcatori",
      // ui
      rec_ref: "Capitolo 3 (Sez. 3.5.1–3.5.3, 3.6.1–3.6.3) · Capitolo 4 (Sez. 4.1)",
      // r.723
      rec_h_mod: "Cap. 3 · 3.5.1 Modelli",
      // r.725
      rec_p_mod: "I modelli sono stati scelti per famiglia e per ruolo, in ordine di complessità crescente (Tabella 3.7).",
      // r.730
      t37_cap: "Modelli delle analisi registrate.",
      // r.734
      t37_h1: "Modello",
      t37_h2: "Ruolo",
      t37_h3: "Implementazione",
      // r.736-738
      m_maggioranza: "Classificatore di maggioranza",
      m_scored: "Logistica SCORED",
      m_penalizzata: "Logistica penalizzata",
      // r.736
      t37_r1: "soglia minima e controllo di coerenza: AUC {{0.5}} e PR-AUC pari alla prevalenza",
      t37_i1: "<code>DummyClassifier</code>, strategia <code>prior</code>",
      // r.737
      t37_r2: "punteggio clinico con i predittori di SCORED (Bang, 2007) disponibili: <code>Age</code>, <code>Gender</code>, <code>HGB</code>, <code>Bpsys</code>, <code>DM</code>; coefficienti ristimati",
      t37_i2: "<code>LogisticRegression</code>, nessuna penalizzazione",
      // r.738
      t37_r3: "modello lineare di riferimento sulle 74 variabili",
      // r.739
      t37_r4: "insieme di alberi per bagging (Breiman, 2001)",
      // r.740
      t37_r5: "insieme di alberi per gradient boosting (Chen &amp; Guestrin, 2016)",
      // r.745-754
      rec_p_roles: "SCORED (Echouffo-Tcheugui &amp; Kengne, 2012) funge da riferimento clinico a 5 variabili (età continua, emoglobina per anemia, pressione sistolica misurata); la logistica sulle 74 variabili è penalizzata ({{5.7}} eventi/variabile &lt; 10); Random Forest e XGBoost misurano le relazioni non lineari (un solo modello per famiglia nelle analisi registrate).",
      // r.756
      rec_h_opt: "Cap. 3 · 3.5.2 Ottimizzazione degli iperparametri",
      // r.758
      rec_p_opt: "Optuna TPE (seme 42), 100 tentativi per modello e fold esterno, massimizzando la PR-AUC media sui 5 fold interni; confronto fra modelli tramite AUROC (Van Calster et al., 2025).",
      // r.912
      rec_h_cv: "Cap. 3 · 3.6.1 Partizionamento e prevenzione del leakage",
      // r.921
      rec_p_cv: "Cross-validation annidata 5×5 stratificata sui quattro livelli KDIGO: fold interni per il tuning, fold esterni per previsioni out-of-fold prive di leakage.",
      // r.791
      rec_h_soglia: "Cap. 3 · 3.5.3 Soglia e fasce di rischio",
      // r.793, r.797, r.799
      rec_p_soglia1: "Soglia scelta out-of-fold per garantire sensibilità ≥ {{0.90}} (scartato Youden; Van Calster et al., 2025) e 4 fasce dai quantili nelle proporzioni KDIGO ({{90.2}}%, {{8.1}}%, {{1.1}}%, {{0.5}}%), poi congelate prima del test.",
      // r.923, r.950
      rec_h_met: "Cap. 3 · 3.6.2 Metriche e 3.6.3 Test statistici",
      // r.925-933, r.952, r.956
      rec_p_met: "Metriche out-of-fold: AUROC (DeLong), PR-AUC (logit), metriche alla soglia (Wilson); confronti appaiati con test di Nadeau e Bengio (2003) e correzione di Holm.",
      // r.1092
      rec_h_res: "Cap. 4 · 4.1.1 Analisi predittiva",
      // r.1094
      rec_p_res1: "Valutazione sul composito e, senza riaddestramento, sui due criteri separati contro i {{3925}} negativi (425 positivi nel training: 362 sola albuminuria, 38 solo eGFR &lt; 60, 25 entrambi; Figura 4.1).",
      // r.1099
      fig41_title: "Discriminazione per criterio KDIGO, senza riaddestrare i modelli",
      // r.1099
      fig41_cap: "Discriminazione per criterio KDIGO senza riaddestramento: (A) curve ROC della Random Forest; (B) AUROC (IC 95% DeLong) per i quattro modelli.",
      // r.1103
      rec_p_res2: "Composito: Random Forest {{0.703}} ({{0.676}}–{{0.731}}) vs SCORED {{0.675}} ({{0.646}}–{{0.704}}), differenza {{0.029}} (IC {{-0.008}}–{{0.066}}, p = {{0.098}}, Holm {{0.437}}); fra i modelli a 74 variabili scarto ≤ {{0.007}}.",
      // r.1105
      rec_p_res3: "Criteri separati: sulla filtrazione ridotta AUROC da {{0.781}} (SCORED) a {{0.837}} ({{0.785}}–{{0.890}}, logistica penalizzata; RF {{0.807}}); sulla sola albuminuria {{0.657}}–{{0.685}}. Il composito è dominato dall'albuminuria (85% dei positivi), rilevabile dal sangue solo tramite fattori di rischio (Muntner et al., 2011; Bragg-Gresham et al., 2025).",
      // r.1110
      t41_cap: "Prestazioni sul composito oltre l'AUROC (prevalenza {{0.098}}; soglia a sensibilità {{0.901}} [{{0.869}}–{{0.926}}], IC di Wilson).",
      // r.1114
      t41_h1: "Modello",
      t41_h3: "Specificità",
      t41_h4: "Quota da esaminare",
      // r.1124
      rec_p_res5: "PR-AUC {{2.3}}–{{2.6}}× la prevalenza (Tabella 4.1); per ottenere sensibilità 90% va esaminato il {{76.9}}%–{{80.2}}% dei soggetti (~1 positivo ogni 9 esaminati).",
      // r.1129
      fig42_title: "Calibrazione dei quattro modelli",
      // r.1129
      fig42_cap: "Calibrazione dei quattro modelli (spline cubica ristretta con banda al 95% e decili stimati).",
      // r.1133
      rec_p_res6: "Rapporto eventi osservati/attesi {{0.99}}–{{1.01}} e Brier score {{0.082}}–{{0.083}} (&lt; {{0.088}} nullo; Figura 4.2). Pendenze: ~1 per le logistiche, {{0.86}} ({{0.75}}–{{0.98}}) XGBoost, {{1.31}} ({{1.13}}–{{1.49}}) Random Forest (richiede ricalibrazione per uso come rischio assoluto; ininfluente sull'ordinamento).",

      // ===== Scheda: Rischio stimato e livelli KDIGO =====
      // r.1135
      liv_h2: "Rischio stimato e livelli KDIGO",
      // ui
      liv_ref: "Capitolo 3 (Sez. 3.6.2) · Capitolo 4 (Sez. 4.2)",
      // r.923
      liv_h_met: "Cap. 3 · 3.6.2 Metriche",
      // r.936-940
      liv_p_met: "Valutazione su tre assi: probabilità media per livello (test di Jonckheere-Terpstra e concordanza C), sensibilità per livello alla soglia e accordo fra fasce e livelli (kappa pesato lineare; Cohen, 1968).",
      // r.1135
      liv_h_res: "Cap. 4 · 4.2 Rischio stimato e livelli KDIGO",
      // r.1142
      fig43_title: "Rischio stimato per livello KDIGO",
      // r.1142
      fig43_cap: "Rischio stimato per livello KDIGO: (A) probabilità media (bootstrap stratificato 95%); (B) sensibilità per livello alla soglia globale {{0.90}} (IC di Wilson).",
      // r.1146
      liv_p2: "In tutti i modelli la probabilità media cresce a ogni livello (RF da {{0.093}} a {{0.195}}; XGBoost da {{0.086}} a {{0.284}}; Jonckheere-Terpstra p &lt; 10<sup>−32</sup>; Figura 4.3A). Concordanza C: {{0.702}} ({{0.674}}–{{0.728}}) per RF contro {{0.674}} ({{0.646}}–{{0.702}}) di SCORED.",
      // r.1148
      liv_p3: "Sui 71 casi gravi la sensibilità alla soglia va da {{0.901}} ({{0.810}}–{{0.951}}, RF) a {{0.944}} ({{0.864}}–{{0.978}}, logistica penalizzata): 46–47/50 nel livello alto e 18–20/21 nel molto alto (IC ampi fino a {{0.30}}; Figura 4.3B).",
      // r.1150
      liv_p4: "Accordo grezzo &gt; 85% (trainato dal 90% di livelli bassi), ma kappa pesato lineare fra {{0.197}} ({{0.156}}–{{0.236}}, SCORED) e {{0.228}} ({{0.183}}–{{0.266}}, XGBoost): il modello ordina la gravità ma non ricostruisce i livelli.",

      // ===== Scheda: Bilanciamento delle classi =====
      // r.1152
      bil_h2: "Bilanciamento delle classi",
      // ui
      bil_ref: "Capitolo 3 (Sez. 3.5.4) · Capitolo 4 (Sez. 4.3)",
      // r.801
      bil_h_met: "Cap. 3 · 3.5.4 Trattamento dello sbilanciamento",
      // r.803
      bil_p1: "Con il {{9.77}}% di positivi si confrontano 6 tecniche principali e 2 esplorative contro l'assenza di correzione sui 4 modelli (Tabella 3.9), per verificare se aumentano i casi gravi (alto/molto alto) riconosciuti.",
      // r.808
      t39_cap: "Tecniche di bilanciamento. Il rapporto finale fra positivi e negativi delle tecniche di campionamento è 1:1.",
      // r.812
      t39_h1: "Tecnica",
      t39_h2: "Definizione",
      // r.814-821
      t39_t1: "Pesi di classe",
      t39_d1: "w<sub>i</sub> = n / (2 n<sub>y<sub>i</sub></sub>): le due classi pesano uguale, media dei pesi 1",
      t39_t2: "Pesi per livello KDIGO",
      t39_d2: "fra i positivi peso proporzionale al costo del livello (moderato 1, alto 2, molto alto 3), poi riscalato perché positivi e negativi pesino n/2 ciascuno",
      t39_t3: "Sottocampionamento",
      t39_d3: "rimozione casuale di negativi fino a 1:1",
      t39_t4: "Sovracampionamento",
      t39_d4: "duplicazione casuale di positivi fino a 1:1",
      t39_d5: "interpolazione fra vicini con k = 5 (Chawla et al., 2002); le 14 categoriche trattate come nominali",
      t39_t6: "SMOTE-NC per livello",
      t39_d6: "generazione dentro ciascun livello positivo, k = min(5, n<sub>ℓ</sub> − 1), quote proporzionali alle numerosità con il metodo del resto più grande",
      t39_t7: "CTGAN (esplorativa)",
      t39_d7: "rete generativa condizionata sulla classe (Xu et al., 2019), 300 epoche, lotti da 500, addestrata sull'intero training del fold",
      t39_t8: "CTGAN per livello (esplorativa)",
      t39_d8: "come sopra, condizionata sul livello KDIGO",
      // r.826-835
      bil_p2: "Tecniche applicate al solo training di ciascun fold (validazione su soli soggetti reali), con ricalibrazione di Platt annidata (Platt, 2000) per la calibrazione; esito primario sulle probabilità grezze.",
      // r.1152
      bil_h_res: "Cap. 4 · 4.3 Bilanciamento delle classi",
      // r.1159
      fig44_title: "Effetto delle tecniche di bilanciamento sui quattro modelli",
      // r.1159
      fig44_cap: "Effetto del bilanciamento (riga grigia = nessuna correzione): (A) sensibilità a soglia {{0.5}}; (B) casi gravi trovati su 71 a sensibilità globale {{0.90}}; (C) probabilità media pre-ricalibrazione.",
      // r.1163
      bil_p5: "Alla soglia {{0.5}} il bilanciamento appare efficace (RF da {{0.000}} a {{0.626}} [{{57.9}}–{{67.1}}%] col sottocampionamento), ma a sensibilità complessiva {{0.90}} il vantaggio scompare: da 54–67/71 casi gravi senza correzione a 63–68/71 (RF al massimo +3; p di Holm = 1 in tutti i 24 confronti appaiati; Figura 4.4).",
      // r.1165
      bil_p6: "Il guadagno a {{0.5}} nasce dalla sovrastima delle probabilità (media RF {{0.466}} col sottocampionamento; Brier da {{0.083}} a {{0.222}}, riportato a {{0.083}} da Platt; effetto analogo a Van Den Goorbergh et al., 2022). CTGAN riduce anche l'AUROC ({{0.569}}–{{0.669}} vs {{0.675}}–{{0.703}}).",

      // ===== Scheda: Modelli esplorativi =====
      // r.1167
      esp_h2: "Modelli esplorativi",
      // ui
      esp_ref: "Capitolo 3 (Sez. 3.5.5) · Capitolo 4 (Sez. 4.4)",
      // r.837
      esp_h_met: "Cap. 3 · 3.5.5 Modelli esplorativi",
      // r.839-844
      esp_p1: "Confronto di 29 candidati (Tabella 3.10) contro il miglior riferimento secondo regola pre-fissata: ΔAUROC ≥ {{0.01}}, limite inferiore IC 95% &gt; 0 e p di Holm &lt; {{0.05}}.",
      // r.850
      t310_cap: "Modelli esplorativi. Salvo diversa indicazione: stessi fold, Optuna con TPE e <code>MedianPruner</code>, 30 tentativi, PR-AUC sui fold interni.",
      // r.854
      t310_h1: "Candidato",
      t310_h2: "Descrizione",
      // r.856-871
      t310_c1: "Media dei riferimenti",
      t310_d1: "media delle probabilità out-of-fold di logistica penalizzata, Random Forest e XGBoost",
      t310_c2: "XGBoost con mancanti nativi",
      t310_d2: "dati non imputati e non scalati",
      t310_c3: "XGBoost con spazio allargato",
      t310_d3: "in più <code>min_child_weight</code> 1–50 (log) e <code>gamma</code> 0–5; 100 tentativi",
      t310_c4: "XGBoost senza interruzione",
      t310_d4: "spazio della sezione bilanciamento senza <code>MedianPruner</code>",
      t310_c5: "Logistica tutta standardizzata",
      t310_d5: "anche le categoriche standardizzate",
      t310_c6: "Bersaglio scomposto",
      t310_d6: "un XGBoost per l'albuminuria e uno per eGFR &lt; 60; p = 1 − (1 − p<sub>A</sub>)(1 − p<sub>G</sub>)",
      t310_d8: "<code>n_estimators</code> 100–1200, <code>num_leaves</code> 2–64, <code>min_child_samples</code> 5–100, campionamenti e regolarizzazioni come XGBoost",
      t310_d9: "iperparametri predefiniti",
      t310_d10: "nessuna ottimizzazione, esecuzione su CPU",
      t310_c11: "Tri-ensemble su 21 variabili",
      t310_d11: "media dei tre riferimenti addestrati sulle prime 21 variabili, scelte <em>dentro</em> ogni fold per rango medio di coefficienti e SHAP",
      t310_c12: "Bersaglio continuo",
      t310_d12: "<code>XGBRegressor</code> su log(<code>UMAUCR</code>); probabilità per ACR ≥ 30 con logistica sulla stima, stimata sulle previsioni interne",
      t310_c13: "Undici famiglie nuove",
      t310_d13: "Extra Trees, gradient boosting a istogrammi, SVM a kernel RBF, k vicini, Naive Bayes, analisi discriminante lineare e quadratica, MLP, AdaBoost, logistica su spline (GAM), logistica con tutte le interazioni a coppie",
      t310_c14: "ACR e creatinina continui",
      t310_d14: "regressori su log(<code>UMAUCR</code>) e log(<code>SCRE</code>); la soglia entra solo nel calcolo finale della probabilità",
      t310_c15: "Margine KDIGO",
      t310_d15: "un solo bersaglio continuo, la distanza dalla soglia in larghezze di categoria",
      t310_c16: "Stacking e media dei ranghi",
      t310_d16: "meta-modello logistico L2 sulle previsioni out-of-fold di tutti i modelli; media dei ranghi senza parametri",
      // r.876, r.878
      esp_p2: "Nei modelli senza soglia ACR e creatinina sono stimati in continuo e KDIGO interviene solo alla fine; lo stacking può risultare lievemente ottimistico perché i modelli base usano l'intero training (ranghi convertiti in percentili dentro il fold).",
      // r.1167
      esp_h_res: "Cap. 4 · 4.4 Modelli esplorativi",
      // r.1174
      fig45_title: "Differenza di AUROC fra ciascun candidato e la Random Forest",
      // r.1174
      fig45_cap: "ΔAUROC rispetto alla Random Forest sui 5 fold (IC 95% Nadeau e Bengio); soglia di miglioramento {{0.01}}.",
      // r.1178
      esp_p4: "Nessuno dei 29 candidati soddisfa la regola (Figura 4.5): max +{{0.009}} ({{-0.014}}–{{0.032}}) con modello tabellare pre-addestrato e +{{0.008}} ({{-0.006}}–{{0.022}}) con stacking (p corretta min {{0.994}}); modelli continui senza soglia ≤ +{{0.006}}; kernel, k-NN e reti neurali fino a −{{0.079}} (coerente con Christodoulou et al., 2019).",

      // ===== Scheda: Modelli non supervisionati =====
      // r.1180
      ns_h2: "Modelli non supervisionati",
      // ui
      ns_ref: "Capitolo 3 (Sez. 3.5.6) · Capitolo 4 (Sez. 4.5)",
      // r.880
      ns_h_met: "Cap. 3 · 3.5.6 Modelli non supervisionati",
      // r.882-884
      ns_p1: "Metodi senza etichetta né soglie in due impieghi (Tabella 3.11): <em>esplicativo</em> su G e T (con esami renali: k-means con gap statistic 1–6, misture gaussiane, Mahalanobis, autoencoder 32–8–32, k-prototypes su T) e <em>predittivo</em> sulle sole ammesse/comuni (k-means a 4 gruppi, autoencoder). Punteggi: distanza dal centro del gruppo più numeroso (k-means) o errore di ricostruzione (autoencoder).",
      // r.889
      t311_cap: "Insiemi di variabili delle analisi non supervisionate.",
      // r.893
      t311_h1: "Insieme",
      t311_h2: "Colonne",
      t311_h4: "Tipo",
      // r.895-898
      t311_c1: "le 74 ammesse più <code>SCRE</code>, <code>UmALB</code>, <code>UCRE</code>, <code>BUN</code> grezze",
      t311_t1: "esplicativo",
      t311_c2: "tutte le colonne del file, esclusa <code>CDSMS</code> (vuota)",
      t311_t2: "esplicativo; contiene il bersaglio già calcolato",
      t311_n3: "Ammesse",
      t311_c3: "le 74 della Tabella 3.5",
      t311_t3: "predittivo",
      t311_n4: "Comuni",
      t311_c4: "le 14 della Tabella 3.13",
      t311_t4: "predittivo, trasportato su NHANES",
      // r.906
      ns_p3: "<strong>Limiti:</strong> il punteggio misura l'atipicità, non la malattia; nei predittivi k = 4 è fisso e T contiene il bersaglio già calcolato (valore solo esplicativo).",
      // r.1180
      ns_h_res: "Cap. 4 · 4.5 Modelli non supervisionati",
      // r.1184
      ns_h_expl: "Cap. 4 · 4.5.1 Analisi esplicativa (insiemi G e T, con esami renali)",
      // r.1188
      ns_p6: "Accordo con i livelli KDIGO ≤ {{0.03}} in G e ≤ {{0.12}} in T (Figura 4.6A): k-means raggruppa per sesso ({{0.83}} a 2 gruppi) ed età (a 4 gruppi, quello più anziano ha mediana {{57.5}}–61 anni e prevalenza {{16.8}}%–{{26.8}}%, contro {{3.6}}%–{{7.3}}% per i gruppi per sesso).",
      // r.1193
      fig46_title: "Gruppi non supervisionati e livelli KDIGO negli insiemi esplicativi G e T",
      // r.1193
      fig46_cap: "Insiemi esplicativi G e T: (A) accordo k-means con livelli KDIGO e classi età/sesso; (B) AUROC contro KDIGO per non supervisionati, modelli supervisionati su G e k-means su T con/senza le 18 colonne renali.",
      // r.1197
      ns_p7: "In G l'AUROC arriva a {{0.706}} ({{0.680}}–{{0.732}}) con k-means e {{0.713}} ({{0.688}}–{{0.738}}) con l'autoencoder (vs {{0.997}}–{{0.998}} dei modelli supervisionati sugli stessi 78 ingressi; Figura 4.6B): il segnale c'è, ma senza etichetta l'algoritmo non pesa di più le variabili renali.",
      // r.1199
      ns_p8: "In T le AUROC salgono a {{0.838}} (k-means) e {{0.840}} (autoencoder) grazie alle 18 colonne renali/diagnostiche (senza di esse k-means scende a {{0.649}}, con le sole 18 arriva a {{0.993}}).",
      // r.1201
      ns_p9: "Su G il punteggio standardizzato cresce con l'ACR oltre la soglia KDIGO: da {{-0.17}}–{{0.05}} sotto 13 mg/g fino a {{1.24}} ({{0.82}}–{{1.67}}) oltre 300 mg/g con k-means e {{1.06}} ({{0.59}}–{{1.52}}) con l'autoencoder (Figura 4.7).",
      // r.1206
      fig47_title: "Punteggio non supervisionato per fascia di ACR nell'insieme esplicativo G",
      // r.1206
      fig47_cap: "Punteggio non supervisionato su G per fascia di ACR (IC 95% della media; linea tratteggiata = soglia 30 mg/g).",
      // r.1210
      ns_h_pred: "Cap. 4 · 4.5.2 Analisi predittiva (74 variabili ammesse)",
      // r.1212-1214
      ns_p10: "Sulle sole 74 variabili ammesse l'AUROC è {{0.648}} ({{0.619}}–{{0.677}}) per k-means e {{0.657}} ({{0.629}}–{{0.685}}) per l'autoencoder. A parità di esami con la regola R-a, k-means trova gli stessi positivi (Δ = 0, IC −18/+16; autoencoder −2, IC −19/+14) e con R-b entrambi +13 (−8/+35; −8/+33), senza aver mai visto un caso.",

      // ===== Scheda: Utilità clinica e confronto con la pratica =====
      // r.1216
      ut_h2: "Utilità clinica e confronto con la pratica",
      // ui
      ut_ref: "Capitolo 3 (Sez. 3.6.2, 3.6.4) · Capitolo 4 (Sez. 4.6)",
      // r.958
      ut_h_met: "Cap. 3 · 3.6.4 Net benefit e soglie decisionali",
      // r.944-948
      ut_p_nb1: "NB(t) = VP/n − FP/n · t/(1 − t), confrontato con “esaminare tutti” (NB<sub>tutti</sub>); esami inutili evitati ogni 100 = 100 (NB − NB<sub>tutti</sub>) / [t/(1 − t)].",
      // r.960
      ut_p_nb2: "Curva su 37 soglie da {{0.02}} (49 falsi positivi tollerati per caso) a {{0.20}} (4), passo {{0.005}}; confronto a {{0.05}} e {{0.07}} con Bragg-Gresham et al. (2025) e analisi per sottogruppo diabetico.",
      // r.1071
      ut_sim_h: "Soglia di probabilità e utilità clinica",
      // r.960, r.1220
      ut_sim_p: "Il cursore percorre le 37 soglie della curva di decisione, da {{0.02}} a {{0.20}} con passo {{0.005}}. Per ogni soglia compaiono solo i risultati che la tesi riporta per quella soglia. Il net benefit è riportato in forma descrittiva, senza intervalli.",
      // ui
      ut_sim_label: "Soglia di probabilità",
      // r.1220
      ut_sim_all_title: "Random Forest, tutti i soggetti",
      // r.1220
      ut_sim_all_yes: "Supera entrambe le strategie, esaminare tutti e nessuno.",
      // r.1220
      ut_sim_all_nw: "Solo a questa soglia esaminare tutti non è peggio.",
      // r.1250
      ut_sim_dia_title: "Diabetici (prevalenza {{25.9}}%)",
      // r.1250
      ut_sim_dia_yes: "La Random Forest supera entrambe le strategie (tratti fra {{0.050}} e {{0.075}} e fra {{0.085}} e {{0.200}}).",
      // r.1250
      ut_sim_dia_no: "Soglia fuori dai tratti in cui la Random Forest supera entrambe le strategie (fra {{0.050}} e {{0.075}} e fra {{0.085}} e {{0.200}}).",
      // r.1250
      ut_sim_nodia_title: "Non diabetici (prevalenza {{8.7}}%)",
      // r.1250
      ut_sim_nodia_yes: "Il modello prevale, come sugli stessi tratti della popolazione intera.",
      // r.1250
      ut_sim_nodia_no: "Soglia fuori dai tratti in cui il modello prevale, gli stessi della popolazione intera.",
      // r.1220
      ut_sim_legend_yes: "La Random Forest supera entrambe le strategie",
      // r.1220
      ut_sim_legend_nw: "Esaminare tutti non è peggio",
      // ui
      ut_sim_values: "Valori riportati per questa soglia",
      // r.960
      ut_sim_pt_002: "A {{0.02}} si accettano 49 esami inutili per ogni caso trovato.",
      // r.1248
      ut_sim_pt_005: "A {{0.05}} la riduzione netta è piccola, perché il modello manda all'esame quasi nove persone su dieci.",
      // r.1248
      ut_sim_pt_007: "A {{0.07}} il modello lascia fuori dall'esame più di un terzo dei soggetti e trova ancora più di quattro malati su cinque.",
      // r.960, r.1220
      ut_sim_pt_020: "A {{0.20}} si accettano quattro esami inutili per ogni caso trovato, e il vantaggio della Random Forest equivale a una riduzione netta di {{55.5}} esami inutili ogni 100 persone rispetto a esaminare tutti.",
      // r.1225
      ut_sim_tab_src: "Random Forest in validazione incrociata (Tabella 4.2)",
      // r.1294
      ut_sim_test_title: "Insieme di test, quattro modelli principali",
      // r.1294
      ut_sim_test_007: "Tutti e quattro i modelli superano sia l'esame di tutti sia quello di nessuno; la riduzione è fra {{12.8}} e {{19.2}} esami inutili ogni 100 persone.",
      // r.1294
      ut_sim_test_010: "Tutti e quattro i modelli superano sia l'esame di tutti sia quello di nessuno, ed evitano fra {{29.5}} e {{33.1}} esami inutili ogni 100 persone.",
      // ui
      ut_sim_none: "Per questa soglia la tesi non riporta altri valori.",
      // r.1216
      ut_h_res: "Cap. 4 · 4.6 Utilità clinica (net benefit)",
      // r.1220
      ut_p_r1: "La Random Forest batte “tutti” e “nessuno” su 36 soglie su 37 (tranne {{0.045}}), fino a {{55.5}} esami inutili evitati/100 a soglia {{0.20}}; gli altri modelli prevalgono su 31–34 soglie (Tabella 4.2, forma descrittiva senza intervalli).",
      // r.1225
      t42_cap: "Random Forest alle soglie {{0.05}} e {{0.07}}, con intervalli al 95%. Gli esami evitati sono la riduzione netta di esami inutili ogni 100 persone rispetto a esaminare tutti. Le ultime due righe riportano i valori pubblicati da Bragg-Gresham e colleghi, senza intervalli (Bragg-Gresham et al., 2025).",
      // r.1229
      t42_h2: "Soglia {{0.05}}",
      t42_h3: "Soglia {{0.07}}",
      // r.1231-1243
      t42_g1: "Tutti, bersaglio composito",
      t42_r_evitati: "Esami evitati ogni 100",
      t42_r_quota: "Quota esaminata",
      t42_r_sens: "Sensibilità",
      t42_g2: "Esami evitati ogni 100, per sottogruppo",
      t42_r_dia: "Diabetici",
      t42_r_nodia: "Non diabetici",
      t42_g3: "Non diabetici, sola albuminuria",
      t42_g4: "Bragg-Gresham e colleghi, non diabetici, albuminuria",
      t42_bg_quota: "poco meno di {{0.5}}",
      // r.1250
      ut_p_r3: "Diabetici (prevalenza {{25.9}}%): guadagno max {{16.0}} esami evitati/100 (quasi equivalente a esaminarli tutti). Non diabetici ({{8.7}}%): fino a {{58.1}} esami evitati/100.",
      // r.1252
      ut_p_r4: "Confronto con Bragg-Gresham et al. (2025) su non diabetici (sola albuminuria): a parità di casi trovati la RF esamina di più ({{72.0}}% [{{70.6}}–{{73.3}}%] per eguagliare la soglia {{0.05}}), ma il loro modello includeva l'eGFR ridotto.",
      // r.962, r.168
      ut_h_par: "Cap. 3 (Sez. 3.6.4) e Cap. 4 (Sez. 4.6) · Confronto a parità di esami",
      // r.962-964
      ut_p_par1: "A parità di soggetti inviati all'esame con la regola delle linee guida R-a (diabete/ipertensione noti, 378 soggetti; Yoo et al., 2026) o varianti (+età ≥ 60, 723; +pressione ≥ 140/90, R-b, 929), si confrontano i positivi trovati out-of-fold (ΔN con IC bootstrap {{1000}} campioni e test di McNemar).",
      // r.962
      ut_p_par2: "La RF è stata scelta dopo confronto esplorativo di 71 modelli sulla stessa regola: stima non cieca nella coorte di sviluppo, validata indipendentemente su NHANES.",
      // r.1254
      ut_p_par4: "Contro R-a: Random Forest trova 120 positivi vs 98 della regola (+22, IC 95% 6–38; +22%; McNemar p = {{0.008}}; 32 vs 26 positivi su 100 esaminati; con 10 semi ΔN = 18–25; Figura 4.8).",
      // r.1256
      ut_p_par5: "I 43 positivi trovati solo dalla RF (vs 21 solo regola) sono più anziani (mediana 64 vs 47 anni), con più filtrazione ridotta (37% vs 19%) e più stadi KDIGO alti/molto alti (28% vs 14%).",
      // r.1261
      fig48_title: "Positivi KDIGO trovati in più rispetto a ciascuna regola, agli stessi esami",
      // r.1261
      fig48_cap: "ΔN positivi rispetto a ciascuna regola a parità di esami (IC 95% bootstrap {{1000}} campioni).",
      // r.1265
      ut_p_par6: "Sola età: −16 positivi (−40/+5); regola + età/sesso recupera metà del guadagno; contro regola + ≥ 60 anni (164 positivi) ΔN scende a +10 (−6/+27); contro R-b (162 positivi) RF trova +41 positivi (21–62, +25%).",
      // r.1267
      ut_p_par7: "Su 71 modelli esplorati, 63 superano R-a (mediana 114 positivi, 32 con IC &gt; 0); la conferma indipendente resta affidata a NHANES (Ramspek et al., 2021).",

      // ===== Scheda: Conferma sull'insieme di test =====
      // r.1271
      test_h2: "Conferma sull'insieme di test",
      // ui
      test_ref: "Capitolo 3 (Sez. 3.6.5) · Capitolo 4 (Sez. 4.7)",
      // r.966
      test_h_met: "Cap. 3 · 3.6.5 Criteri pre-fissati per il test",
      // r.968
      test_p1: "L'insieme di test permette di verificare se i modelli e le validazioni fatte in precedenza reggono anche su soggetti mai visti (Tabella 3.12).",
      // r.973
      t312_cap: "Affermazioni verificate sull'insieme di test e criteri fissati prima dell'apertura. “Modelli reali”: logistica SCORED, logistica penalizzata, Random Forest, XGBoost.",
      // r.977
      t312_h2: "Affermazione",
      t312_h3: "Criterio",
      // r.979
      t312_a: "la discriminazione stimata in validazione incrociata si conferma",
      t312_ca: "AUROC out-of-fold dentro l'IC 95% del test per almeno 3 modelli reali su 4",
      // r.980
      t312_b: "nessuna tecnica di bilanciamento riconosce più casi gravi",
      t312_cb: "nessuna tecnica con p di Holm &lt; {{0.05}} a favore",
      // r.981
      t312_c: "alla soglia globale il modello segnala quasi tutti i diabetici",
      t312_cc: "quota di allerta fra i diabetici ≥ {{0.90}} per almeno 3 modelli su 4",
      // r.982
      t312_d: "il modello ha utilità clinica",
      t312_cd: "net benefit sopra “testare tutti” e “nessuno” alle soglie {{0.07}} e {{0.10}} per almeno 3 modelli su 4",
      // r.983
      t312_e: "alla soglia {{0.5}} il bilanciamento migliora solo in apparenza",
      t312_ce: "recall medio più alto di “nessuna correzione” per tutte le 6 tecniche principali",
      // r.1271
      test_h_res: "Cap. 4 · 4.7 Conferma sull'insieme di test",
      // r.1273
      test_p2: "Insieme di test ({{1451}} soggetti: 142 positivi, 23 gravi, 88 diabetici) aperto una sola volta dopo aver fissato modelli, soglie e criteri (Tabella 3.12, Tabella 4.3).",
      // r.1278
      t43_cap: "Prestazioni sul test dei quattro modelli principali (AUROC IC 95% DeLong; sensibilità e quota alla soglia fissata in CV per sensibilità {{0.90}}).",
      // r.1282
      t43_h3: "Sensibilità",
      // r.1292
      test_p3: "Discriminazione confermata: l'AUROC di CV cade dentro l'IC del test in 3 modelli su 4 (SCORED va meglio sul test). La soglia congelata mantiene ~90% di sensibilità, con Random Forest al primo posto.",
      // r.1294
      test_p4: "Confermati anche gli altri 4 criteri: nessun guadagno dal bilanciamento sui 23 casi gravi (−2/+2 casi, p di Holm = 1); allerta diabetici {{97.7}}%–100%; net benefit positivo a {{0.07}} ({{12.8}}–{{19.2}} esami evitati/100) e {{0.10}} ({{29.5}}–{{33.1}}/100); a soglia {{0.5}} effetto solo apparente (sensibilità media da {{0.044}} a {{0.403}}–{{0.646}}).",
      // r.1296
      test_note1: "Il confronto a parità di esami è stato definito dopo l'apertura del test e viene quindi validato in modo indipendente su NHANES.",
      // r.353
      test_note2: "I modelli sulle 14 variabili comuni a NHANES (post-test) passano dalla CV direttamente alla coorte esterna, senza toccare il test.",

      // ===== Scheda: Validazione esterna =====
      // r.1298
      ext_h2: "Validazione esterna",
      // ui
      ext_ref: "Capitolo 3 (Sez. 3.2.4, 3.6.6) · Capitolo 4 (Sez. 4.8)",
      // r.484
      ext_h_pop: "Cap. 3 · 3.2.4 Popolazione esterna (NHANES)",
      // r.486-513
      ext_p1: "Sette cicli NHANES (2005–2018) con registro mortalità al 2019 (Ramspek et al., 2021): {{51.6}}% mancanti su glicemia a digiuno e {{52.1}}% su trigliceridi (gestiti nativamente dalla RF, mediana di sviluppo per k-means); selezione in Tabella 3.3.",
      // r.518
      t33_cap: "Selezione del campione NHANES.",
      // r.522
      t33_h1: "Passo",
      t33_h2: "Criterio",
      t33_h3: "Soggetti",
      // r.524-530
      t33_r0: "partecipanti dei sette cicli",
      t33_r1: "età ≥ 20 anni",
      t33_r2: "esclusione della gravidanza",
      t33_r3: "eleggibili al collegamento con la mortalità",
      t33_r4: "albumina, creatinina urinaria e ACR &gt; 0",
      t33_r5: "eGFR calcolabile",
      t33_r6: "tempo di follow-up e stato in vita presenti",
      // r.535, r.537, r.539
      ext_p4: "Prevalenza {{17.6}}% (analisi non pesate); follow-up mediano 87 mesi fino al 31/12/2019 ({{3590}} decessi, {{1102}} cardiovascolari).",
      // r.541
      ext_p5: "<strong>Limiti:</strong> diabete e ipertensione autoriferiti; la regola R-a esamina il {{40.0}}% di NHANES (vs {{8.7}}% nello sviluppo, dove l'ipertensione nota è compilata al {{3.4}}%). ACR da singola misura.",
      // r.988
      ext_h_val: "Cap. 3 · 3.6.6 Trasporto del modello",
      // r.990
      ext_p6: "Random Forest fissa (500 alberi, min 20 soggetti per foglia) stimata sui {{4350}} soggetti del training sulle sole 14 variabili comuni (Tabella 3.13) e applicata a NHANES senza ristimare alcun parametro.",
      // r.995
      t313_cap: "Le 14 variabili comuni e la conversione delle unità NHANES verso quelle della coorte di sviluppo.",
      // r.999
      t313_h1: "Variabile",
      t313_h2: "Coorte di sviluppo",
      t313_h3: "NHANES (conversione)",
      // r.1001-1014
      t313_v1: "età",
      t313_v2: "sesso femminile",
      t313_v4: "circonferenza vita",
      t313_v5: "pressione sistolica",
      t313_v6: "pressione diastolica",
      t313_v8: "glicemia a digiuno",
      t313_v9: "trigliceridi",
      t313_v10: "colesterolo HDL",
      t313_v11: "acido urico",
      t313_v12: "emoglobina",
      t313_v13: "diabete",
      t313_v14: "ipertensione",
      // r.1019
      ext_p7: "Confronto a parità di esami con R-a ({{13788}} selezionati; criterio: ΔN &gt; 0 con IC &gt; 0) e modello di Cox (Cox, 1972) aggiustato per età e sesso sulla mortalità dei casi discordanti (post-hoc, regola fissata prima del calcolo).",
      // r.353
      ext_note: "Modelli a 14 variabili sviluppati dopo l'apertura del test e trasportati dalla CV direttamente a NHANES.",
      // r.1298
      ext_h_res: "Cap. 4 · 4.8 Validazione esterna",
      // r.1305
      fig49_title: "Confronto a parità di esami in NHANES con la regola R-a",
      // r.1305
      fig49_cap: "Confronto a parità di esami in NHANES vs R-a (RF a 14 variabili senza riaddestramento): (A) positivi trovati (IC 95% bootstrap {{1000}} campioni); (B) discordanti per criterio.",
      // r.1309
      ext_p9: "RF trova {{4710}} positivi vs {{4300}} della regola: +410 (IC 95% 351–469; +{{9.5}}%; 34 vs 31 per 100 esaminati; discordanti 697 RF vs 287 regola, p &lt; 10<sup>−39</sup>; Figura 4.9A).",
      // r.1311
      ext_p10: "AUROC sulle 14 variabili: da {{0.690}} ({{0.662}}–{{0.719}}) nello sviluppo a {{0.790}} ({{0.783}}–{{0.796}}) in NHANES (dove il {{45.1}}% dei positivi ha eGFR ridotto vs {{14.8}}%). Media probabilità {{14.6}}% (&lt; {{17.6}}%: per uso assoluto serve ricalibrazione, ordinamento invariato).",
      // r.1313
      ext_p11: "I casi aggiunti dalla RF hanno più spesso filtrazione ridotta ({{43.6}}% vs {{33.8}}%; Figura 4.9B) e sono più anziani (mediana 73 vs 52 anni).",
      // r.1315
      ext_p12: "Mortalità grezza {{34.9}}% (solo modello) vs {{15.0}}% (solo regola), spiegata dall'età: a parità di età e sesso, HR Cox = {{0.92}} ({{0.65}}–{{1.30}}), cuore {{0.81}} ({{0.41}}–{{1.60}}), tumori {{1.21}} ({{0.57}}–{{2.59}}). I casi aggiunti hanno peso clinico compatibile con quelli della regola.",
      // r.1317
      ext_h_fil: "Cap. 4 · 4.8.1 Modello per la filtrazione ridotta",
      // r.1023-1025
      ext_p13: "Analisi post-hoc su eGFR &lt; 60 (63 positivi in training, {{2733}} in NHANES): confronto senza riaddestramento fra SCORED (Bang, 2007), SCORED + acido urico, RF, logistica 14 variabili e XGBoost (primaria: ΔAUROC XGBoost vs SCORED).",
      // r.1319
      ext_p15: "Esito negativo sull'analisi primaria: XGBoost perde {{0.053}} di AUROC vs SCORED ({{-0.059}} / {{-0.047}}, p &lt; {{0.001}}), mentre RF e logistica restano entro {{0.005}} (con pochi positivi in training il modello flessibile sovra-adatta).",
      // r.1324
      fig410_title: "Filtrazione ridotta (eGFR &lt; 60) in NHANES",
      // r.1324
      fig410_cap: "eGFR &lt; 60 in NHANES senza riaddestramento: (A) AUROC complessiva e per età; (B) casi trovati al top 5%, 10% e 20%.",
      // r.1328
      ext_p16: "L'aggiunta dell'acido urico a SCORED porta l'AUROC a {{0.914}} ({{0.909}}–{{0.919}}; +{{0.028}} su SCORED, p &lt; {{0.001}}; +{{0.032}} su età+sesso), confermata in entrambe le fasce d'età (Figura 4.10A).",
      // r.1330
      ext_p17: "Al top 5% di NHANES, SCORED + acido urico trova {{1076}} casi vs 841 (+235, IC 180–294; 62 vs 49 su 100 esaminati); +236 al 10%, +175 al 20% (XGBoost sotto SCORED ovunque; sull'albuminuria +{{0.005}} AUROC).",

      // ===== Scheda: Spiegabilità e verifiche =====
      // r.1332
      ver_h2: "Spiegabilità e verifiche",
      // ui
      ver_ref: "Capitolo 3 (Sez. 3.7, 3.8) · Capitolo 4 (Sez. 4.9)",
      // r.1031, r.1334
      ver_h_int: "Cap. 3 (Sez. 3.7.1) e Cap. 4 (Sez. 4.9.1) · Interpretazione",
      // r.1033
      ver_p1: "Odds ratio per le logistiche e valori SHAP (Lundberg &amp; Lee, 2017) per RF e XGBoost (analisi esplicativa, non causale).",
      // r.1336
      ver_p2: "SHAP (RF/XGBoost): età, fosfatasi alcalina, FIB-4 e peptide C; nella logistica penalizzata pesano retinopatia, ipertensione nota ed emoglobina bassa. Nessun sostituto degli esami renali.",
      // r.1035, r.1338
      ver_h_pip: "Cap. 3 (Sez. 3.7.2) e Cap. 4 (Sez. 4.9.2) · Verifiche su pipeline ed etichetta",
      // r.1037
      ver_p3: "Prima di interpretare i risultati bisogna escludere che dipendano da un difetto della pipeline o dell'etichetta. Le verifiche sono quattro.",
      // r.1039
      ver_chk1: "<strong>Controllo positivo.</strong> Si aggiunge ai predittori l'albumina urinaria, numeratore dell'ACR. Se la pipeline funziona, l'AUROC deve salire; il risultato è esplicativo e non predittivo.",
      // r.1040
      ver_chk2: "<strong>Variabili conseguenza.</strong> Le valutazioni sono ripetute senza le sette variabili alterate dalla malattia renale.",
      // r.1041
      ver_chk3: "<strong>Unità dell'ACR.</strong> Le previsioni sono rivalutate con soglie alternative dell'ACR, senza riaddestrare.",
      // r.1042
      ver_chk4: "<strong>Curva di apprendimento.</strong> La logistica penalizzata e XGBoost sono riaddestrati su quote crescenti del training, dal 20 al 100%, per stimare quanto conterebbero più dati.",
      // r.1340
      ver_p4: "Controllo positivo (albumina urinaria): XGBoost sale da {{0.696}} ({{0.668}}–{{0.724}}) a {{0.933}} ({{0.917}}–{{0.949}}). Senza le 7 variabili conseguenza nessuna variazione significativa; unità alternativa ACR (soglia 53) RF {{0.706}} ({{0.673}}–{{0.738}}); curva 60–100% training {{0.694}}→{{0.700}} (logistica) e {{0.690}}→{{0.698}} (XGBoost).",
      // r.1045, r.1342
      ver_h_seg: "Cap. 3 (Sez. 3.7.3) e Cap. 4 (Sez. 4.9.3) · Verifiche sul segnale appreso",
      // r.1049
      ver_seg1: "<strong>Reni o muscoli:</strong> scomposizione di log(ACR) (soglia criterio: IC creatinina urinaria tutto &gt; {{0.10}}) e riconteggio a creatinina urinaria mediana.",
      // r.1051
      ver_seg2: "<strong>Rischio sotto soglia:</strong> sui {{28433}} sani KDIGO in NHANES, associazione del punteggio (14 variabili) con l'ACR a parità di età e sesso.",
      // r.1053-1055
      ver_seg3: "<strong>Mortalità (Cox, 1972):</strong> HR per DS (età/sesso e +ACR; morti accidentali come controllo negativo) e verifica di eventuale gradino a ACR = 30 (ΔAIC ≥ 2).",
      // r.1344
      ver_p7: "Solo il 16% (IC 8–23%) dell'associazione passa dalla creatinina urinaria (sotto la soglia dell'intervallo tutto &gt; 10%); con ACR corretto restano 21/22 casi nello sviluppo (IC 6–35) e 377/410 in NHANES (IC 317–440).",
      // r.1346
      ver_p8: "In NHANES la mortalità cresce in modo continuo con l'ACR senza gradini a 30 mg/g (ΔAIC &lt; 2; Matsushita et al., 2010): a 10 mg/g il rischio è già {{1.38}}× ({{1.31}}–{{1.45}}) rispetto a 5 mg/g (Figura 4.11A).",
      // r.1351
      fig411_title: "Mortalità e ACR in NHANES",
      // r.1351
      fig411_cap: "Mortalità e ACR in NHANES (IC 95%): (A) spline rispetto a ACR 5 mg/g; (B) nei {{28433}} sani KDIGO, HR per DS dei punteggi (controllo negativo: morti accidentali).",
      // r.1355
      ver_p9: "Nei {{28433}} sani KDIGO il punteggio non supervisionato cresce di {{0.092}} DS ({{0.080}}–{{0.104}}) per raddoppio di ACR e associa ogni DS a +38% di morte cardiovascolare (HR {{1.38}} [{{1.20}}–{{1.58}}]; +28% a parità di ACR, HR {{1.28}} [{{1.12}}–{{1.47}}]), nullo per incidenti (Figura 4.11B).",
      // r.1057
      ver_h_lim: "Cap. 3 · 3.8 Limiti del protocollo",
      // r.1061
      ver_lim1: "<strong>Singola partizione 5-fold:</strong> nessuna ripetizione su altri semi.",
      // r.1062
      ver_lim2: "<strong>Casi gravi rari:</strong> 71 in training, 23 in test (emergono solo differenze ampie).",
      // r.1063
      ver_lim3: "<strong>Nessuna separazione per giornata:</strong> test interno dalla stessa coorte e periodo.",
      // r.1064
      ver_lim4: "<strong>Fattori noti:</strong> l'associazione con la mortalità combina fattori cardiovascolari già noti e non prova un rischio indipendente.",

      // ===== Scheda: Galleria =====
      // r.1071
      gal_h2: "Galleria dei grafici",
      // ui
      gal_ref: "Capitolo 3 (Sez. 3.9) · Figure Capitoli 3 e 4",
      // r.1071
      gal_p: "Tutte le figure dei Capitoli 3 e 4 con ricerca per titolo e numerazione della tesi.",

      // ===== Footer =====
      // ui
      foot_left: "<strong>K-Risk</strong> · Prototipo interattivo della tesi",
      // r.65, r.70, r.97, r.103
      foot_center: "Francesco Coppola · Università degli Studi di Salerno · Corso di Laurea Triennale in Informatica · Anno Accademico 2025/2026",
      // r.91
      foot_supervisors: "Relatori: Dott.ssa Fabiola De Marco, Dott. Domenico Rossi",
      // r.1084
      foot_code: "Codice: github.com/KekkoCoppola/K-Risk"
    },

    en: {
      // ui
      ui_page_title: "K-Risk · Interactive prototype",
      // r.1069
      ui_page_description: "An interactive prototype was built to consult the results without opening the code.",
      // ui
      ui_nav_scroll_prev: "Scroll tabs left",
      // ui
      ui_nav_scroll_next: "Scroll tabs right",
      // ui
      ui_tour_label: "Project tour",
      // ui
      ui_prev: "← Previous tab",
      // ui
      ui_next: "Next tab →",
      // ui
      ui_counter: "Tab {n} of {tot}",
      // r.1069
      ui_lang_btn: "Switch to the Italian version",
      // ui
      ui_lang_label: "IT",
      // ui
      ui_theme_btn: "Toggle theme (light / dark)",
      // ui
      ui_zoom: "Click to enlarge",
      // ui
      ui_close: "Close",
      // ui
      ui_figure: "Figure",
      // ui
      ui_table: "Table",
      // ui
      ui_in_thesis: "In the thesis:",
      // r.1071
      ui_gallery_search: "Search a figure by title…",
      // ui
      ui_gallery_empty: "No figure has a title containing the searched text.",
      // r.1071
      ui_disclaimer: "The prototype does not estimate the risk of an individual person and is not a clinical tool.",
      // ui
      ui_nav_label: "Prototype tabs",

      // r.80, r.83
      hero_kicker: "Degree thesis · Bachelor's Degree in Computer Science",
      // r.83
      hero_title: "Clinical and Metabolic Profiles for the Detection of Occult Kidney Damage: Machine Learning Models and KDIGO Stratification",
      // r.1069
      hero_subtitle: "An interactive prototype was built to consult the results without opening the code.",
      // r.435
      hero_levels_label: "Eligible subjects by KDIGO risk level (Table 3.1)",
      // r.428
      hero_stat_eligible: "eligible subjects",
      // r.430
      hero_stat_positives: "positives ({{9.77}}%)",
      // r.635
      hero_stat_vars: "admitted variables",
      // r.529
      hero_stat_nhanes: "NHANES subjects (external population)",
      // r.428, r.430, r.635, r.529
      hero_n_eligible: "{{5801}}",
      hero_n_positives: "567",
      hero_n_vars: "74",
      hero_n_nhanes: "{{34494}}",

      // r.441-444
      lvl_basso: "Low",
      lvl_moderato: "Moderate",
      lvl_alto: "High",
      lvl_molto_alto: "Very high",
      // r.446
      t_totale: "Total",

      // ui
      nav_intro: "Introduction",
      nav_dataset: "Dataset",
      nav_pre: "Pre-processing",
      nav_feat: "Input features",
      nav_rec: "Recognition of the markers",
      nav_liv: "KDIGO levels",
      nav_bil: "Class balancing",
      nav_esp: "Exploratory models",
      nav_ns: "Unsupervised",
      nav_ut: "Clinical utility",
      nav_test: "Test set",
      nav_ext: "External validation",
      nav_ver: "Explainability and checks",
      nav_gal: "Gallery",

      // ===== Tab: Introduction =====
      // r.115
      intro_h2: "Introduction",
      // ui
      intro_ref: "Chapter 1 (Sec. 1.1, 1.4) · Chapter 3 (Sec. 3.1) · Chapter 5",
      // r.120
      intro_h_ckd: "Ch. 1 · 1.1 Chronic kidney disease",
      // r.123
      intro_p_ckd1: "According to KDIGO (Stevens et al., 2024), CKD is a kidney abnormality persisting ≥ 3 months, defined by <code>eGFR &lt; 60</code> mL/min/{{1.73}} m² or <code>ACR ≥ 30</code> mg/g, across four risk levels (low, moderate, high, very high). This thesis evaluates what a model recognises from routine visit data alone, without kidney tests.",
      // r.161
      intro_h_obj: "Ch. 1 · 1.4 Objectives of the thesis",
      // r.164
      intro_obj1: "<strong>Prediction without <em>leakage</em>:</strong> estimate KDIGO markers (and both criteria separately) from routine data only.",
      // r.165-166
      intro_obj2: "<strong>KDIGO stratification:</strong> test whether the score respects clinical severity levels.",
      // r.167
      intro_obj3: "<strong>Unsupervised learning:</strong> compare label-free methods against supervised models and KDIGO.",
      // r.168
      intro_obj4: "<strong>Comparison with practice:</strong> test whether, at equal exam volume, the model finds more cases than the diabetes/hypertension rule.",
      // r.169
      intro_obj5: "<strong>External transport:</strong> apply models without retraining to an external population.",
      // r.188-197
      intro_flow1: "Public dataset (hospital cohort)",
      intro_flow2: "Label: KDIGO markers",
      intro_flow3: "Separation of the test set",
      intro_flow4: "Exclusion of kidney tests",
      intro_flow5: "Models of increasing complexity",
      intro_flow6: "Class balancing and diabetic subgroup",
      intro_flow7: "Comparison with the KDIGO levels",
      intro_flow8: "Unsupervised learning",
      intro_flow9: "Confirmation on the test set",
      intro_flow10: "Validation on an external cohort",
      // r.210
      intro_flow_cap: "Procedure overview (Chapter 1, Figure 1.1; details and parameters in Chapter 3).",
      // r.351
      intro_h_rules: "Ch. 3 · 3.1 Overview of the procedure",
      // r.353
      intro_p_rules1: "From {{5922}} subjects and 190 columns: 74-variable models are evaluated in cross-validation and confirmed once on an internal test set; 14-variable models common to NHANES (post-test) go directly to the external cohort. Three rules apply:",
      // r.355
      intro_rule1: "<strong>Input:</strong> in <em>predictive</em> analyses kidney tests only build the label; they are allowed only in <em>explanatory</em> analyses.",
      // r.355
      intro_rule2: "<strong><em>Leakage</em>:</strong> all parameter estimation (scaling, imputation, balancing, tuning) occurs inside the training fold (Kapoor &amp; Narayanan, 2023). The threshold is a declared exception: chosen out-of-fold in main models and frozen before test.",
      // r.355
      intro_rule3: "<strong>Protocol:</strong> analyses decided after seeing initial results are declared exploratory.",
      // r.1067
      intro_h_proto: "3.9 Interactive prototype",
      // r.1069, r.1071
      intro_p_proto: "An interactive prototype was built to consult the results without opening the code. It is a static web application in which an interactive tour of the project can be viewed. It is available in Italian and in English at <a href=\"https://kekkocoppola.github.io/K-Risk/\" target=\"_blank\" rel=\"noopener noreferrer\">https://kekkocoppola.github.io/K-Risk/</a>. The tabs follow the order of the procedure. A gallery collects the figures with a search by title, and a tab lets you vary the probability threshold to read its effect on clinical utility (Van Calster et al., 2025).",
      // r.1084
      intro_p_code: "The code is available at <a href=\"https://github.com/KekkoCoppola/K-Risk\" target=\"_blank\" rel=\"noopener noreferrer\">https://github.com/KekkoCoppola/K-Risk</a>.",
      c5_sum: "In brief: conclusions (Chapter 5)",
      c5_p: "This work measures what a model recognises of chronic kidney disease from routine data alone, without any kidney test, and compares the result with clinical practice and with a second population.",
      c5_h_contr: "Contributions",
      c5_h_lim: "Limitations",
      c5_h_svi: "Future work",
      c5_c1: "Reduced filtration is recognised with an AUROC of up to {{0.837}}, while albuminuria does not go beyond {{0.685}}, and the composite target follows the latter because it is dominated by it.",
      c5_c2: "Although trained on a binary label, the model respects clinical severity: it puts the levels in order, but does not reconstruct them.",
      c5_c3: "The unsupervised model does not recover KDIGO, but among those healthy according to KDIGO its score grows with albuminuria already below the threshold.",
      c5_c4: "With the same tests, the model finds more patients than the rule in use: {{22}} more positives (95% CI from {{6}} to {{38}}).",
      c5_c5: "Applied without retraining to {{34494}} US adults, the Random Forest finds {{410}} more positives than the rule (from {{351}} to {{469}}).",
      c5_c6: "The advantage of class balancing is only apparent: at a fixed overall sensitivity no technique finds more severe cases.",
      c5_l1: "The label comes from a single measurement per subject, and the units of urinary albumin and creatinine are not documented.",
      c5_l2: "The data come from a single ward and a single ethnic minority.",
      c5_l3: "The gain of {{22}} cases over the guideline rule is not a blind estimate.",
      c5_l4: "In the external population the model uses only the {{14}} common variables, and the transported probabilities underestimate the risk.",
      c5_l5: "The mortality analysis was decided after the main results and remains an observational association, not a causal effect.",
      c5_l6: "The model does not replace the urine test.",
      c5_s1: "A cohort with two ACR measurements at least three months apart, and with documented units, would give a label that complies with the KDIGO definition.",
      c5_s2: "The equal-tests comparison must be confirmed on a cohort that did not take part in choosing the model.",
      c5_s3: "The model's place is the first step of a two-stage screening, in which the model chooses whom to send to the urine test.",
      c5_s4: "The interactive prototype, which today shows only aggregate results, could become the tool for calculating individual risk.",

      // ===== Tab: Dataset =====
      // r.415
      ds_h2: "Dataset and structural constraints",
      // ui
      ds_ref: "Chapter 3 (Sec. 3.2.1–3.2.3)",
      // r.419
      ds_h_orig: "Ch. 3 · 3.2.1 Origin and format",
      // r.422
      ds_p_orig1: "Public Zenodo dataset (<code>10.5281/zenodo.18270337</code> v10, CC BY 4.0; Li et al., 2026): {{5922}} rows, 190 columns, cross-sectional survey of Jinuo adults (Jiang et al., 2016) over 39 days (Feb–Apr 2012), no follow-up and no documented units.",
      // r.426
      ds_h_pop: "Ch. 3 · 3.2.2 Analysable population and imbalance",
      // r.428-430
      ds_p_pop1: "121 subjects lacking label inputs excluded; {{5801}} eligible remain (aged 18–91, median 39; {{53.1}}% women; 351 diabetics) with 567 positives ({{9.77}}%): 509 with ACR ≥ 30 mg/g (33 also eGFR &lt; 60) and 58 with eGFR &lt; 60 alone (Table 3.1, Figure 3.2).",
      // r.435
      t31_cap: "Eligible subjects by KDIGO risk level, in the whole cohort and among diabetics. The low level coincides with y = 0, the other three with y = 1.",
      // r.439
      t31_h1: "KDIGO level",
      t31_h2: "Cohort",
      t31_h3: "Diabetics",
      // r.454
      fig32_title: "Eligible subjects in the cells of the KDIGO classification",
      // r.454
      fig32_cap: "Eligible subjects in the cells of the KDIGO classification (filtration categories G1–G5 by albuminuria categories A1–A3), coloured by risk level. The bulk of the positives lies in cells G1–G2 with A2: the target is dominated by albuminuria with preserved filtration, while the high and very high levels together count 94 subjects.",
      // r.458
      ds_h_crit: "Ch. 3 · 3.2.3 Critical issues in the starting data",
      // r.460
      ds_p_crit: "Before describing the procedure it is worth declaring the limits of the data, because they motivate many of the choices.",
      // r.464
      ds_crit1: "<strong>Undocumented units.</strong> On the {{4350}} training rows it holds, up to rounding, that <code>UMAUCR</code> = {{176.8}} · <code>UmALB</code>/<code>UCRE</code>, but the units of <code>UmALB</code> and <code>UCRE</code> are not documented. If urinary creatinine were in mg/dL the correct factor would be 100, and the threshold of 30 mg/g would correspond to <code>UMAUCR</code> ≥ {{53.04}}. The effect is measured with a sensitivity analysis.",
      // r.466
      ds_crit2: "<strong>Non-standard <code>GFR</code> column.</strong> The values in the <code>GFR</code> column cannot be traced to any known equation (CKD-EPI 2009 and 2021, MDRD, Chinese MDRD, Cockcroft-Gault). The eGFR is therefore recomputed with the creatinine-only CKD-EPI 2021 equation, without the ethnic coefficient (Inker et al., 2021).",
      // r.468
      ds_crit3: "<strong>Code 9 for “unknown”.</strong> In 26 columns the dictionary uses 9 as a missing value.",
      // r.470
      ds_crit4: "<strong>Missing values.</strong> 38% of training subjects have at least one missing value among the input variables.",
      // r.472
      ds_crit5: "<strong>Structure by collection day.</strong> The prevalence of positives varies between {{4.5}}% and {{24.5}}% across the 39 days. On days with lower median urinary creatinine the share of ACR ≥ 30 increases, while urinary albumin does not follow the same pattern (Figure 3.3). The day does not enter the predictors.",
      // r.474
      ds_crit6: "<strong>Imbalance and rare severe levels.</strong> Positives are {{9.77}}% and the very high level counts 27 subjects. The problem guides the separation of the test set and the balancing techniques.",
      // r.480
      fig33_title: "Collection days of the training set",
      // r.480
      fig33_cap: "Collection days of the training set (point area proportional to the subjects). On the left, the share of subjects with ACR ≥ 30 decreases as the median urinary creatinine of the day increases (Spearman's rho {{-0.70}}); on the right, the median urinary albumin does not show the same relationship (+{{0.16}}). Part of the variation of ACR across days therefore depends on the denominator of the ratio and not on albuminuria.",

      // ===== Tab: Pre-processing =====
      // r.543
      pre_h2: "Pre-processing and data preparation",
      // ui
      pre_ref: "Chapter 3 (Sec. 3.3)",
      // r.547
      pre_h_lab: "Ch. 3 · 3.3.1 Construction of the label",
      // r.549, r.556, r.560
      pre_p_lab1: "KDIGO label (Stevens et al., 2024) with race-free CKD-EPI 2021 eGFR (Inker et al., 2021): <code>y = 1[ACR ≥ 30 ∨ eGFR &lt; 60]</code>. The 4 risk levels (low, moderate, high, very high) are used only for stratification, evaluation and two balancing methods.",
      // r.562-566
      pre_p_lab3: "Discarded: the diabetic nephropathy column (matches urinary albumin ≥ 30 alone, 455/456 cases) and a 4-class target (only 27 very high cases).",
      // r.569
      pre_h_split: "Ch. 3 · 3.3.2 Separation of the test set",
      // r.573
      pre_p_split2: "Stratified 75/25 holdout across 8 strata (4 KDIGO levels × 2 diabetes states, seed 42): {{4350}} training (425 positives: 354 moderate, 50 high, 21 very high) and {{1451}} test (142 positives: 119, 17, 6) (Table 3.4).",
      // r.578
      t34_cap: "Test size for three split proportions, with the same seed and stratification.",
      // r.582
      t34_h1: "Split",
      t34_h2: "Test",
      t34_h3: "Test positives",
      t34_h4: "Training positives",
      t34_h5: "Very high in test",
      t34_h6: "Diabetic positives in test",
      // r.591
      pre_p_split3: "Stratifying by KDIGO level guarantees 6 very high cases in test, versus 1–14 when stratifying on y alone and 0–15 without stratification across {{1000}} splits (Figure 3.4).",
      // r.596
      fig34_title: "Simulation of {{1000}} 75/25 splits",
      // r.596
      fig34_cap: "Simulation of {{1000}} 75/25 splits: non-stratified (left) vs target-stratified (right). The adopted split (blue line) always keeps 6 very high cases in test.",
      // r.600, r.605, r.607
      pre_p_split4: "Training/test balance checked via SMD (&lt; {{0.1}}, max {{0.059}} for systolic BP). Temporal split (only ~2 months) and CV-only were ruled out.",
      // r.609
      pre_h_cod: "Ch. 3 · 3.3.3 Encoding",
      // r.611
      pre_p_cod: "Sex 0/1; hypertension 1/0 (empty = unknown); smoking, alcohol, tea 0/1/2. No one-hot encoding to avoid impossible synthetic combinations.",
      // r.613
      pre_h_imp: "Ch. 3 · 3.3.4 Standardisation and imputation",
      // r.615
      pre_p_imp1: "Columns with &gt; 15% missingness excluded (max admitted {{13.1}}%, tea); 38% of training rows have at least one missing value.",
      // r.617
      pre_p_imp2: "Two stages per fold: (1) z-score on the 60 continuous variables (observed only) and mode on categoricals; (2) iterative MissForest on the 74 variables, with no missingness indicators to prevent learning collection day.",
      // r.627
      pre_p_imp4: "5-fold comparison (median, k-NN k = 5, MICE, MissForest): downstream AUROC/PR-AUC equivalent; MissForest chosen for lower reconstruction error in 5/5 folds (RMSE {{0.734}} ± {{0.066}} vs {{0.793}} k-NN; Hastie et al., 2009).",

      // ===== Tab: Input features =====
      // r.629
      feat_h2: "Input features",
      // ui
      feat_ref: "Chapter 3 (Sec. 3.4)",
      // r.633
      feat_h_amm: "Ch. 3 · 3.4.1 Admitted variables",
      // r.635
      feat_p_amm: "74 admitted variables (60 numerical, 14 categorical; Table 3.5); units verified by recomputing 12 known formulas (BMI, HOMA-IR, FIB-4, red-cell indices), median observed/expected ratio = 1.",
      // r.640
      t35_cap: "The 74 input variables, grouped by family (N = numerical, C = categorical or ordinal).",
      // r.644
      t35_h1: "Family",
      t35_h2: "Variables",
      t35_h3: "Type",
      t35_h4: "n",
      // r.646-657
      t35_f1: "Demographics",
      t35_f2: "Anthropometry and body composition",
      t35_f3: "Haemodynamic parameters",
      t35_f4: "Glucose and insulin metabolism",
      t35_f5: "Lipids",
      t35_f6: "Liver function and proteins",
      t35_f7: "Uric acid",
      t35_f8: "Blood count",
      t35_f9: "Medical history",
      t35_f10: "Non-renal microvascular complications",
      t35_f11: "Lifestyle",
      t35_f12: "Serology",
      // r.664
      feat_h_esc: "Ch. 3 · 3.4.2 Excluded variables",
      // r.666
      feat_p_esc: "The 116 excluded columns are reported by reason in Table 3.6 and in Figure 3.5.",
      // r.671
      t36_cap: "Columns excluded from the input, by reason.",
      // r.675
      t36_h1: "Reason",
      t36_h2: "n",
      t36_h3: "Examples and rationale",
      // r.677-688
      t36_m1: "Target leakage",
      t36_e1: "<code>SCRE</code>, <code>UMAUCR</code>, <code>UmALB</code>, <code>UCRE</code>, <code>GFR</code>, <code>DN</code> and the derived flags: they define the target or are a copy of it",
      t36_m2: "Kidney tests and diagnoses",
      t36_e2: "<code>BUN</code>, <code>RF</code>: they measure kidney function; <code>RF</code> is the already known diagnosis",
      t36_m3: "Administrative",
      t36_e3: "<code>NO</code>, <code>Data</code>, <code>filter</code>, <code>GAnum</code>, <code>GAstudy</code>: they do not describe the subject",
      t36_m4: "Undocumented",
      t36_e4: "<code>VAR00001</code>, <code>ALT.1</code>, <code>DF</code>: without a label or with an encoding inconsistent with the dictionary",
      t36_m5: "Empty or subgroup-only",
      t36_e5: "more than 50% missing, constant, or filled in only by smokers and drinkers",
      t36_m6: "Knowledge questionnaire",
      t36_e6: "they measure knowledge of diabetes, not health status",
      t36_m7: "Threshold derivatives",
      t36_e7: "categories of continuous variables already present (<code>BMI25</code>, <code>Anemia</code>, <code>AgeGroup</code>, …)",
      t36_m8: "Duplicate measurements",
      t36_e8: "<code>Waist2</code>, second waist measurement (r = {{0.86}} with <code>waist1</code>)",
      t36_m9: "Linear combinations",
      t36_m10: "Comorbidities with code 9",
      t36_e10: "more than 15% missing after recoding 9 as missing",
      t36_m11: "Unstable indices",
      t36_e11: "<code>Homaβ</code>: diverges for blood glucose values close to {{3.5}}",
      t36_m12: "Missing above 15%",
      // r.698
      fig35_title: "Destination of the 190 columns of the dataset",
      // r.698
      fig35_cap: "Destination of the 190 columns of the dataset. The most numerous exclusions concern threshold derivatives and empty columns, which bring no new information; those for leakage are 16 and include all the quantities from which the target is computed.",
      // r.702
      feat_p_kept: "116 columns excluded (Table 3.6, Figure 3.5); non-linear continuous clinical indices kept (BMI, waist-to-hip ratio, HOMA-IR, Gutt index, FIB-4, AST/ALT).",
      // r.704
      feat_h_leak: "Ch. 3 · 3.4.3 Check for residual leakage",
      // r.706
      feat_p_leak: "Code assertion against renal/leakage/code-9 columns and training univariate AUROC check (&lt; {{0.75}} alarm): max {{0.653}} (<code>Age</code>), <code>ALP</code> ({{0.631}}), <code>FIB4</code> ({{0.623}}), <code>Bpsys</code> ({{0.610}}) (Figure 3.6).",
      // r.711
      fig36_title: "Univariate AUROC on the training set of the first 12 input variables and of the excluded kidney columns",
      // r.711
      fig36_cap: "Training univariate AUROC: top 12 input variables (blue) vs excluded kidney columns (orange). No input exceeds the {{0.75}} alarm threshold.",
      // r.715
      feat_h_cons: "Ch. 3 · 3.4.4 Consequence variables",
      // r.717
      feat_p_cons: "7 variables alterable by CKD itself (haemoglobin, RBC, haematocrit, uric acid, albumin, total proteins, glycated albumin) stay in the main set and are excluded in a 67-variable sensitivity check.",

      // ===== Tab: Recognition of the markers =====
      // r.1090
      rec_h2: "Recognition of the markers",
      // ui
      rec_ref: "Chapter 3 (Sec. 3.5.1–3.5.3, 3.6.1–3.6.3) · Chapter 4 (Sec. 4.1)",
      // r.723
      rec_h_mod: "Ch. 3 · 3.5.1 Models",
      // r.725
      rec_p_mod: "The models were chosen by family and by role, in order of increasing complexity (Table 3.7).",
      // r.730
      t37_cap: "Models of the registered analyses.",
      // r.734
      t37_h1: "Model",
      t37_h2: "Role",
      t37_h3: "Implementation",
      // r.736-738
      m_maggioranza: "Majority classifier",
      m_scored: "SCORED logistic regression",
      m_penalizzata: "Penalised logistic regression",
      // r.736
      t37_r1: "minimum threshold and consistency check: AUC {{0.5}} and PR-AUC equal to the prevalence",
      t37_i1: "<code>DummyClassifier</code>, strategy <code>prior</code>",
      // r.737
      t37_r2: "clinical score with the available SCORED predictors (Bang, 2007): <code>Age</code>, <code>Gender</code>, <code>HGB</code>, <code>Bpsys</code>, <code>DM</code>; coefficients re-estimated",
      t37_i2: "<code>LogisticRegression</code>, no penalisation",
      // r.738
      t37_r3: "reference linear model on the 74 variables",
      // r.739
      t37_r4: "ensemble of trees by bagging (Breiman, 2001)",
      // r.740
      t37_r5: "ensemble of trees by gradient boosting (Chen &amp; Guestrin, 2016)",
      // r.745-754
      rec_p_roles: "SCORED (Echouffo-Tcheugui &amp; Kengne, 2012) serves as 5-variable clinical benchmark (continuous age, haemoglobin for anaemia, measured systolic BP); 74-variable logistic regression is penalised ({{5.7}} events/variable &lt; 10); Random Forest and XGBoost capture non-linear interactions (one model per family in registered analyses).",
      // r.756
      rec_h_opt: "Ch. 3 · 3.5.2 Hyperparameter optimisation",
      // r.758
      rec_p_opt: "Optuna TPE (seed 42), 100 trials per model and outer fold, maximising mean inner-fold PR-AUC; models compared via AUROC (Van Calster et al., 2025).",
      // r.912
      rec_h_cv: "Ch. 3 · 3.6.1 Partitioning and leakage prevention",
      // r.921
      rec_p_cv: "Nested 5×5 cross-validation stratified on the four KDIGO levels: inner folds for tuning, outer folds for leakage-free out-of-fold predictions.",
      // r.791
      rec_h_soglia: "Ch. 3 · 3.5.3 Threshold and risk bands",
      // r.793, r.797, r.799
      rec_p_soglia1: "Threshold chosen out-of-fold for sensitivity ≥ {{0.90}} (Youden discarded; Van Calster et al., 2025) plus 4 quantile bands matching training KDIGO shares ({{90.2}}%, {{8.1}}%, {{1.1}}%, {{0.5}}%), then frozen before test.",
      // r.923, r.950
      rec_h_met: "Ch. 3 · 3.6.2 Metrics and 3.6.3 Statistical tests",
      // r.925-933, r.952, r.956
      rec_p_met: "Out-of-fold metrics: AUROC (DeLong), PR-AUC (logit), threshold metrics (Wilson); paired comparisons via Nadeau &amp; Bengio (2003) with Holm correction.",
      // r.1092
      rec_h_res: "Ch. 4 · 4.1.1 Predictive analysis",
      // r.1094
      rec_p_res1: "Evaluation on the composite target and, without retraining, on each KDIGO criterion against {{3925}} negatives (425 training positives: 362 albuminuria alone, 38 eGFR &lt; 60 alone, 25 both; Figure 4.1).",
      // r.1099
      fig41_title: "Discrimination by KDIGO criterion, without retraining the models",
      // r.1099
      fig41_cap: "Discrimination by KDIGO criterion without retraining: (A) Random Forest ROC curves; (B) AUROC (95% DeLong CI) across models and targets.",
      // r.1103
      rec_p_res2: "Composite: Random Forest {{0.703}} ({{0.676}}–{{0.731}}) vs SCORED {{0.675}} ({{0.646}}–{{0.704}}), difference {{0.029}} (CI {{-0.008}}–{{0.066}}, p = {{0.098}}, Holm {{0.437}}); spread among 74-variable models ≤ {{0.007}}.",
      // r.1105
      rec_p_res3: "Separate criteria: on reduced filtration AUROC ranges from {{0.781}} (SCORED) to {{0.837}} ({{0.785}}–{{0.890}}, penalised logistic; RF {{0.807}}); on albuminuria alone {{0.657}}–{{0.685}}. The composite is dominated by albuminuria (85% of positives), whose blood signal reflects risk factors only (Muntner et al., 2011; Bragg-Gresham et al., 2025).",
      // r.1110
      t41_cap: "Performance beyond AUROC (prevalence {{0.098}}; threshold at sensitivity {{0.901}} [{{0.869}}–{{0.926}}], Wilson CIs).",
      // r.1114
      t41_h1: "Model",
      t41_h3: "Specificity",
      t41_h4: "Share to examine",
      // r.1124
      rec_p_res5: "PR-AUC is {{2.3}}–{{2.6}}× prevalence (Table 4.1); achieving 90% sensitivity refers {{76.9}}%–{{80.2}}% of subjects (~1 positive per 9 examined).",
      // r.1129
      fig42_title: "Calibration of the four models",
      // r.1129
      fig42_cap: "Calibration of the four models (restricted cubic spline with 95% band and estimated deciles).",
      // r.1133
      rec_p_res6: "Observed/expected ratio {{0.99}}–{{1.01}} and Brier score {{0.082}}–{{0.083}} (&lt; {{0.088}} null; Figure 4.2). Slopes: ~1 for logistic models, {{0.86}} ({{0.75}}–{{0.98}}) XGBoost, {{1.31}} ({{1.13}}–{{1.49}}) Random Forest (needs recalibration for absolute risk; ranking unaffected).",

      // ===== Tab: Estimated risk and KDIGO levels =====
      // r.1135
      liv_h2: "Estimated risk and KDIGO levels",
      // ui
      liv_ref: "Chapter 3 (Sec. 3.6.2) · Chapter 4 (Sec. 4.2)",
      // r.923
      liv_h_met: "Ch. 3 · 3.6.2 Metrics",
      // r.936-940
      liv_p_met: "Three checks: mean probability per level (Jonckheere-Terpstra test and concordance C), per-level sensitivity at threshold, and band–level agreement (linearly weighted kappa; Cohen, 1968).",
      // r.1135
      liv_h_res: "Ch. 4 · 4.2 Estimated risk and KDIGO levels",
      // r.1142
      fig43_title: "Estimated risk by KDIGO level",
      // r.1142
      fig43_cap: "Estimated risk by KDIGO level: (A) mean probability (stratified 95% bootstrap); (B) sensitivity by level at the {{0.90}} global threshold (Wilson CIs).",
      // r.1146
      liv_p2: "Mean probability rises at every level across all models (RF {{0.093}} to {{0.195}}; XGBoost {{0.086}} to {{0.284}}; Jonckheere-Terpstra p &lt; 10<sup>−32</sup>; Figure 4.3A). Concordance C: {{0.702}} ({{0.674}}–{{0.728}}) for RF vs {{0.674}} ({{0.646}}–{{0.702}}) for SCORED.",
      // r.1148
      liv_p3: "On the 71 severe cases sensitivity ranges from {{0.901}} ({{0.810}}–{{0.951}}, RF) to {{0.944}} ({{0.864}}–{{0.978}}, penalised logistic): 46–47/50 in high and 18–20/21 in very high (CIs up to {{0.30}} wide; Figure 4.3B).",
      // r.1150
      liv_p4: "Raw agreement &gt; 85% (driven by 90% low-risk subjects), but linearly weighted kappa is {{0.197}} ({{0.156}}–{{0.236}}, SCORED) to {{0.228}} ({{0.183}}–{{0.266}}, XGBoost): models order severity without reconstructing levels.",

      // ===== Tab: Class balancing =====
      // r.1152
      bil_h2: "Class balancing",
      // ui
      bil_ref: "Chapter 3 (Sec. 3.5.4) · Chapter 4 (Sec. 4.3)",
      // r.801
      bil_h_met: "Ch. 3 · 3.5.4 Treatment of imbalance",
      // r.803
      bil_p1: "With {{9.77}}% positives, 6 main and 2 exploratory balancing techniques are compared against no correction across all 4 models (Table 3.9) to test whether more severe cases (high/very high) are detected.",
      // r.808
      t39_cap: "Balancing techniques. The final ratio between positives and negatives of the sampling techniques is 1:1.",
      // r.812
      t39_h1: "Technique",
      t39_h2: "Definition",
      // r.814-821
      t39_t1: "Class weights",
      t39_d1: "w<sub>i</sub> = n / (2 n<sub>y<sub>i</sub></sub>): the two classes weigh the same, mean weight 1",
      t39_t2: "Weights by KDIGO level",
      t39_d2: "among positives, weight proportional to the cost of the level (moderate 1, high 2, very high 3), then rescaled so that positives and negatives weigh n/2 each",
      t39_t3: "Undersampling",
      t39_d3: "random removal of negatives up to 1:1",
      t39_t4: "Oversampling",
      t39_d4: "random duplication of positives up to 1:1",
      t39_d5: "interpolation between neighbours with k = 5 (Chawla et al., 2002); the 14 categorical variables treated as nominal",
      t39_t6: "SMOTE-NC by level",
      t39_d6: "generation within each positive level, k = min(5, n<sub>ℓ</sub> − 1), quotas proportional to the sizes with the largest remainder method",
      t39_t7: "CTGAN (exploratory)",
      t39_d7: "generative network conditioned on the class (Xu et al., 2019), 300 epochs, batches of 500, trained on the whole training set of the fold",
      t39_t8: "CTGAN by level (exploratory)",
      t39_d8: "as above, conditioned on the KDIGO level",
      // r.826-835
      bil_p2: "Techniques applied only inside the training folds (validation stays on real subjects), with nested Platt recalibration (Platt, 2000) for calibration; primary outcome uses raw probabilities.",
      // r.1152
      bil_h_res: "Ch. 4 · 4.3 Class balancing",
      // r.1159
      fig44_title: "Effect of the balancing techniques on the four models",
      // r.1159
      fig44_cap: "Effect of balancing (grey row = no correction): (A) sensitivity at threshold {{0.5}}; (B) severe cases found out of 71 at {{0.90}} global sensitivity; (C) mean pre-recalibration probability.",
      // r.1163
      bil_p5: "At threshold {{0.5}} balancing appears effective (RF from {{0.000}} to {{0.626}} [{{57.9}}–{{67.1}}%] with undersampling), but at fixed {{0.90}} overall sensitivity the gain vanishes: 54–67/71 severe cases without correction vs 63–68/71 (RF at most +3; Holm p = 1 in all 24 paired comparisons; Figure 4.4).",
      // r.1165
      bil_p6: "The {{0.5}} effect comes from probability inflation (mean RF {{0.466}} under undersampling; Brier rises from {{0.083}} to {{0.222}}, restored to {{0.083}} by Platt; consistent with Van Den Goorbergh et al., 2022). CTGAN also lowers AUROC ({{0.569}}–{{0.669}} vs {{0.675}}–{{0.703}}).",

      // ===== Tab: Exploratory models =====
      // r.1167
      esp_h2: "Exploratory models",
      // ui
      esp_ref: "Chapter 3 (Sec. 3.5.5) · Chapter 4 (Sec. 4.4)",
      // r.837
      esp_h_met: "Ch. 3 · 3.5.5 Exploratory models",
      // r.839-844
      esp_p1: "29 candidate models (Table 3.10) evaluated against the best reference under a pre-specified rule: ΔAUROC ≥ {{0.01}}, 95% CI lower bound &gt; 0 and Holm p &lt; {{0.05}}.",
      // r.850
      t310_cap: "Exploratory models. Unless otherwise stated: same folds, Optuna with TPE and <code>MedianPruner</code>, 30 trials, PR-AUC on the inner folds.",
      // r.854
      t310_h1: "Candidate",
      t310_h2: "Description",
      // r.856-871
      t310_c1: "Mean of the references",
      t310_d1: "mean of the out-of-fold probabilities of penalised logistic regression, Random Forest and XGBoost",
      t310_c2: "XGBoost with native missing values",
      t310_d2: "data not imputed and not scaled",
      t310_c3: "XGBoost with enlarged space",
      t310_d3: "in addition <code>min_child_weight</code> 1–50 (log) and <code>gamma</code> 0–5; 100 trials",
      t310_c4: "XGBoost without pruning",
      t310_d4: "space of the balancing section without <code>MedianPruner</code>",
      t310_c5: "Fully standardised logistic regression",
      t310_d5: "categorical variables standardised as well",
      t310_c6: "Decomposed target",
      t310_d6: "one XGBoost for albuminuria and one for eGFR &lt; 60; p = 1 − (1 − p<sub>A</sub>)(1 − p<sub>G</sub>)",
      t310_d8: "<code>n_estimators</code> 100–1200, <code>num_leaves</code> 2–64, <code>min_child_samples</code> 5–100, sampling and regularisation as in XGBoost",
      t310_d9: "default hyperparameters",
      t310_d10: "no optimisation, run on CPU",
      t310_c11: "Tri-ensemble on 21 variables",
      t310_d11: "mean of the three references trained on the first 21 variables, chosen <em>within</em> each fold by mean rank of coefficients and SHAP",
      t310_c12: "Continuous target",
      t310_d12: "<code>XGBRegressor</code> on log(<code>UMAUCR</code>); probability for ACR ≥ 30 with a logistic regression on the estimate, fitted on the inner predictions",
      t310_c13: "Eleven new families",
      t310_d13: "Extra Trees, histogram gradient boosting, RBF-kernel SVM, k nearest neighbours, Naive Bayes, linear and quadratic discriminant analysis, MLP, AdaBoost, spline logistic regression (GAM), logistic regression with all pairwise interactions",
      t310_c14: "Continuous ACR and creatinine",
      t310_d14: "regressors on log(<code>UMAUCR</code>) and log(<code>SCRE</code>); the threshold enters only in the final computation of the probability",
      t310_c15: "KDIGO margin",
      t310_d15: "a single continuous target, the distance from the threshold in category widths",
      t310_c16: "Stacking and rank averaging",
      t310_d16: "L2 logistic meta-model on the out-of-fold predictions of all models; parameter-free rank averaging",
      // r.876, r.878
      esp_p2: "Threshold-free models estimate ACR and creatinine continuously and apply KDIGO only at the end; stacking may be slightly optimistic because base models use the whole training set (ranks converted to in-fold percentiles).",
      // r.1167
      esp_h_res: "Ch. 4 · 4.4 Exploratory models",
      // r.1174
      fig45_title: "AUROC difference between each candidate and the Random Forest",
      // r.1174
      fig45_cap: "ΔAUROC vs Random Forest over 5 folds (95% Nadeau &amp; Bengio CI); improvement threshold {{0.01}}.",
      // r.1178
      esp_p4: "None of the 29 candidates meets the rule (Figure 4.5): max +{{0.009}} ({{-0.014}}–{{0.032}}) for the pre-trained tabular model and +{{0.008}} ({{-0.006}}–{{0.022}}) for stacking (lowest corrected p = {{0.994}}); continuous threshold-free models ≤ +{{0.006}}; kernels, k-NN and neural nets down to −{{0.079}} (consistent with Christodoulou et al., 2019).",

      // ===== Tab: Unsupervised models =====
      // r.1180
      ns_h2: "Unsupervised models",
      // ui
      ns_ref: "Chapter 3 (Sec. 3.5.6) · Chapter 4 (Sec. 4.5)",
      // r.880
      ns_h_met: "Ch. 3 · 3.5.6 Unsupervised models",
      // r.882-884
      ns_p1: "Label-free, threshold-free methods in two modes (Table 3.11): <em>explanatory</em> on G and T (with kidney tests: k-means via gap statistic 1–6, Gaussian mixtures, Mahalanobis, 32–8–32 autoencoder, k-prototypes on T) and <em>predictive</em> on admitted/common variables only (4-group k-means, autoencoder). Scores: distance to largest cluster centre (k-means) or reconstruction error (autoencoder).",
      // r.889
      t311_cap: "Variable sets of the unsupervised analyses.",
      // r.893
      t311_h1: "Set",
      t311_h2: "Columns",
      t311_h4: "Type",
      // r.895-898
      t311_c1: "the 74 admitted ones plus raw <code>SCRE</code>, <code>UmALB</code>, <code>UCRE</code>, <code>BUN</code>",
      t311_t1: "explanatory",
      t311_c2: "all the columns of the file, except <code>CDSMS</code> (empty)",
      t311_t2: "explanatory; contains the already computed target",
      t311_n3: "Admitted",
      t311_c3: "the 74 of Table 3.5",
      t311_t3: "predictive",
      t311_n4: "Common",
      t311_c4: "the 14 of Table 3.13",
      t311_t4: "predictive, transported to NHANES",
      // r.906
      ns_p3: "<strong>Limits:</strong> the score measures atypicality, not disease; in predictive uses k = 4 is fixed, and T contains the pre-computed target (explanatory only).",
      // r.1180
      ns_h_res: "Ch. 4 · 4.5 Unsupervised models",
      // r.1184
      ns_h_expl: "Ch. 4 · 4.5.1 Explanatory analysis (sets G and T, with kidney tests)",
      // r.1188
      ns_p6: "Agreement with KDIGO levels ≤ {{0.03}} in G and ≤ {{0.12}} in T (Figure 4.6A): k-means clusters by sex ({{0.83}} at 2 groups) and age (at 4 groups, the oldest cluster has median age {{57.5}}–61 years and prevalence {{16.8}}%–{{26.8}}% vs {{3.6}}%–{{7.3}}% for the sex clusters).",
      // r.1193
      fig46_title: "Unsupervised groups and KDIGO levels in the explanatory sets G and T",
      // r.1193
      fig46_cap: "Explanatory sets G and T: (A) k-means agreement with KDIGO levels and age/sex classes; (B) AUROC against KDIGO for unsupervised scores, supervised models on G, and k-means on T with/without the 18 kidney columns.",
      // r.1197
      ns_p7: "In G, AUROC reaches {{0.706}} ({{0.680}}–{{0.732}}) for k-means and {{0.713}} ({{0.688}}–{{0.738}}) for the autoencoder (vs {{0.997}}–{{0.998}} supervised on the same 78 inputs; Figure 4.6B): the signal is present, but without a label kidney variables carry no extra weight.",
      // r.1199
      ns_p8: "In T, AUROCs rise to {{0.838}} (k-means) and {{0.840}} (autoencoder) thanks to the 18 kidney/diagnostic columns (without them k-means drops to {{0.649}}; with those 18 alone it reaches {{0.993}}).",
      // r.1201
      ns_p9: "On G the standardised score rises with ACR past the KDIGO threshold: from {{-0.17}}–{{0.05}} below 13 mg/g up to {{1.24}} ({{0.82}}–{{1.67}}) above 300 mg/g for k-means and {{1.06}} ({{0.59}}–{{1.52}}) for the autoencoder (Figure 4.7).",
      // r.1206
      fig47_title: "Unsupervised score by ACR band in the explanatory set G",
      // r.1206
      fig47_cap: "Unsupervised score on G by ACR band (95% CI of mean; dashed line = 30 mg/g threshold).",
      // r.1210
      ns_h_pred: "Ch. 4 · 4.5.2 Predictive analysis (74 admitted variables)",
      // r.1212-1214
      ns_p10: "On the 74 admitted variables alone, AUROC is {{0.648}} ({{0.619}}–{{0.677}}) for k-means and {{0.657}} ({{0.629}}–{{0.685}}) for the autoencoder. At equal exams with rule R-a, k-means matches the guideline yield (Δ = 0, CI −18/+16; autoencoder −2, CI −19/+14) and with R-b both find +13 (−8/+35; −8/+33), without ever seeing a case.",

      // ===== Tab: Clinical utility =====
      // r.1216
      ut_h2: "Clinical utility and comparison with practice",
      // ui
      ut_ref: "Chapter 3 (Sec. 3.6.2, 3.6.4) · Chapter 4 (Sec. 4.6)",
      // r.958
      ut_h_met: "Ch. 3 · 3.6.4 Net benefit and decision thresholds",
      // r.944-948
      ut_p_nb1: "NB(t) = TP/n − FP/n · t/(1 − t), compared against “examine all” (NB<sub>all</sub>); unnecessary exams avoided per 100 = 100 (NB − NB<sub>all</sub>) / [t/(1 − t)].",
      // r.960
      ut_p_nb2: "37 thresholds from {{0.02}} (49 false positives tolerated per case) to {{0.20}} (4), step {{0.005}}; comparison at {{0.05}} and {{0.07}} with Bragg-Gresham et al. (2025) and diabetic subgroup analysis.",
      // r.1071
      ut_sim_h: "Probability threshold and clinical utility",
      // r.960, r.1220
      ut_sim_p: "The slider runs through the 37 thresholds of the decision curve, from {{0.02}} to {{0.20}} with step {{0.005}}. For each threshold only the results that the thesis reports for that threshold appear. The net benefit is reported in descriptive form, without intervals.",
      // ui
      ut_sim_label: "Probability threshold",
      // r.1220
      ut_sim_all_title: "Random Forest, all subjects",
      // r.1220
      ut_sim_all_yes: "It beats both strategies, examining everyone and no one.",
      // r.1220
      ut_sim_all_nw: "Only at this threshold is examining everyone not worse.",
      // r.1250
      ut_sim_dia_title: "Diabetics (prevalence {{25.9}}%)",
      // r.1250
      ut_sim_dia_yes: "The Random Forest beats both strategies (ranges between {{0.050}} and {{0.075}} and between {{0.085}} and {{0.200}}).",
      // r.1250
      ut_sim_dia_no: "Threshold outside the ranges in which the Random Forest beats both strategies (between {{0.050}} and {{0.075}} and between {{0.085}} and {{0.200}}).",
      // r.1250
      ut_sim_nodia_title: "Non-diabetics (prevalence {{8.7}}%)",
      // r.1250
      ut_sim_nodia_yes: "The model prevails, as on the same ranges as the whole population.",
      // r.1250
      ut_sim_nodia_no: "Threshold outside the ranges in which the model prevails, the same as for the whole population.",
      // r.1220
      ut_sim_legend_yes: "The Random Forest beats both strategies",
      // r.1220
      ut_sim_legend_nw: "Examining everyone is not worse",
      // ui
      ut_sim_values: "Values reported for this threshold",
      // r.960
      ut_sim_pt_002: "At {{0.02}} 49 unnecessary exams are accepted for each case found.",
      // r.1248
      ut_sim_pt_005: "At {{0.05}} the net reduction is small, because the model sends almost nine people out of ten for the exam.",
      // r.1248
      ut_sim_pt_007: "At {{0.07}} the model leaves more than a third of the subjects out of the exam and still finds more than four patients out of five.",
      // r.960, r.1220
      ut_sim_pt_020: "At {{0.20}} four unnecessary exams are accepted for each case found, and the advantage of the Random Forest equals a net reduction of {{55.5}} unnecessary exams per 100 people compared with examining everyone.",
      // r.1225
      ut_sim_tab_src: "Random Forest in cross-validation (Table 4.2)",
      // r.1294
      ut_sim_test_title: "Test set, four main models",
      // r.1294
      ut_sim_test_007: "All four models beat both examining everyone and examining no one; the reduction is between {{12.8}} and {{19.2}} unnecessary exams per 100 people.",
      // r.1294
      ut_sim_test_010: "All four models beat both examining everyone and examining no one, and avoid between {{29.5}} and {{33.1}} unnecessary exams per 100 people.",
      // ui
      ut_sim_none: "For this threshold the thesis reports no other values.",
      // r.1216
      ut_h_res: "Ch. 4 · 4.6 Clinical utility (net benefit)",
      // r.1220
      ut_p_r1: "Random Forest beats both “all” and “none” on 36 of 37 thresholds (all except {{0.045}}), reaching {{55.5}} unnecessary exams avoided/100 at {{0.20}}; the other models prevail on 31–34 thresholds (Table 4.2, descriptive without CIs).",
      // r.1225
      t42_cap: "Random Forest at the thresholds {{0.05}} and {{0.07}}, with 95% intervals. Exams avoided are the net reduction of unnecessary exams per 100 people compared with examining everyone. The last two rows report the values published by Bragg-Gresham and colleagues, without intervals (Bragg-Gresham et al., 2025).",
      // r.1229
      t42_h2: "Threshold {{0.05}}",
      t42_h3: "Threshold {{0.07}}",
      // r.1231-1243
      t42_g1: "All, composite target",
      t42_r_evitati: "Exams avoided per 100",
      t42_r_quota: "Share examined",
      t42_r_sens: "Sensitivity",
      t42_g2: "Exams avoided per 100, by subgroup",
      t42_r_dia: "Diabetics",
      t42_r_nodia: "Non-diabetics",
      t42_g3: "Non-diabetics, albuminuria alone",
      t42_g4: "Bragg-Gresham and colleagues, non-diabetics, albuminuria",
      t42_bg_quota: "just under {{0.5}}",
      // r.1250
      ut_p_r3: "Diabetics (prevalence {{25.9}}%): max gain {{16.0}} exams avoided/100 (almost equivalent to testing all). Non-diabetics ({{8.7}}%): up to {{58.1}} exams avoided/100.",
      // r.1252
      ut_p_r4: "Comparison with Bragg-Gresham et al. (2025) on non-diabetics (albuminuria alone): at equal sensitivity RF examines more ({{72.0}}% [{{70.6}}–{{73.3}}%] to match their {{0.05}} yield), though their model included reduced eGFR.",
      // r.962, r.168
      ut_h_par: "Ch. 3 (Sec. 3.6.4) &amp; Ch. 4 (Sec. 4.6) · Equal-exams comparison",
      // r.962-964
      ut_p_par1: "At equal referrals to guideline rule R-a (known diabetes/hypertension, 378 subjects; Yoo et al., 2026) or broader variants (+age ≥ 60, 723; +BP ≥ 140/90, R-b, 929), out-of-fold positives are compared (ΔN with {{1000}}-resample bootstrap CI and McNemar test).",
      // r.962
      ut_p_par2: "RF was selected after exploratory comparison of 71 models against the same rule: non-blind in development, independently validated on NHANES.",
      // r.1254
      ut_p_par4: "Vs R-a: Random Forest finds 120 positives vs 98 (+22, 95% CI 6–38; +22%; McNemar p = {{0.008}}; 32 vs 26 positives per 100 examined; ΔN = 18–25 across 10 seeds; Figure 4.8).",
      // r.1256
      ut_p_par5: "The 43 RF-only positives (vs 21 rule-only) are older (median 64 vs 47 years), more often have reduced filtration (37% vs 19%) and high/very high KDIGO stages (28% vs 14%).",
      // r.1261
      fig48_title: "KDIGO positives found in addition to each rule, at the same exams",
      // r.1261
      fig48_cap: "ΔN positives vs each rule at equal exams (95% CI from {{1000}} bootstrap resamples).",
      // r.1265
      ut_p_par6: "Age alone: −16 positives (−40/+5); rule + age/sex recovers half the gain; vs rule + ≥ 60 years (164 positives) ΔN drops to +10 (−6/+27); vs R-b (162 positives) RF adds +41 positives (21–62, +25%).",
      // r.1267
      ut_p_par7: "Of 71 explored models, 63 beat R-a (median 114 positives, 32 with CI &gt; 0); independent confirmation rests on NHANES (Ramspek et al., 2021).",

      // ===== Tab: Confirmation on the test set =====
      // r.1271
      test_h2: "Confirmation on the test set",
      // ui
      test_ref: "Chapter 3 (Sec. 3.6.5) · Chapter 4 (Sec. 4.7)",
      // r.966
      test_h_met: "Ch. 3 · 3.6.5 Pre-specified test criteria",
      // r.968
      test_p1: "The test set makes it possible to verify whether the models and the validations carried out earlier also hold on never-seen subjects (Table 3.12).",
      // r.973
      t312_cap: "Statements verified on the test set and criteria fixed before opening. “Real models”: SCORED logistic regression, penalised logistic regression, Random Forest, XGBoost.",
      // r.977
      t312_h2: "Statement",
      t312_h3: "Criterion",
      // r.979
      t312_a: "the discrimination estimated in cross-validation is confirmed",
      t312_ca: "out-of-fold AUROC within the 95% CI of the test for at least 3 real models out of 4",
      // r.980
      t312_b: "no balancing technique recognises more severe cases",
      t312_cb: "no technique with Holm p &lt; {{0.05}} in its favour",
      // r.981
      t312_c: "at the global threshold the model flags almost all diabetics",
      t312_cc: "alert share among diabetics ≥ {{0.90}} for at least 3 models out of 4",
      // r.982
      t312_d: "the model has clinical utility",
      t312_cd: "net benefit above “test all” and “none” at the thresholds {{0.07}} and {{0.10}} for at least 3 models out of 4",
      // r.983
      t312_e: "at the threshold {{0.5}} balancing improves only in appearance",
      t312_ce: "mean recall higher than “no correction” for all 6 main techniques",
      // r.1271
      test_h_res: "Ch. 4 · 4.7 Confirmation on the test set",
      // r.1273
      test_p2: "Test set ({{1451}} subjects: 142 positives, 23 severe, 88 diabetics) opened once after locking models, thresholds and criteria (Table 3.12, Table 4.3).",
      // r.1278
      t43_cap: "Test performance of the four main models (95% DeLong AUROC; sensitivity and referral share at CV-locked {{0.90}} threshold).",
      // r.1282
      t43_h3: "Sensitivity",
      // r.1292
      test_p3: "Discrimination confirmed: CV AUROC falls inside test 95% CI for 3 of 4 models (SCORED performs better on test). Frozen threshold preserves ~90% sensitivity, with Random Forest highest.",
      // r.1294
      test_p4: "All 4 remaining criteria confirmed: no balancing gain on the 23 severe cases (−2/+2, Holm p = 1); diabetic alert {{97.7}}%–100%; positive net benefit at {{0.07}} ({{12.8}}–{{19.2}} exams avoided/100) and {{0.10}} ({{29.5}}–{{33.1}}/100); at {{0.5}} effect is apparent only (mean recall {{0.044}} to {{0.403}}–{{0.646}}).",
      // r.1296
      test_note1: "The equal-exams comparison was defined after test opening and is therefore independently validated on NHANES.",
      // r.353
      test_note2: "Post-test 14-variable models common to NHANES go from CV directly to the external cohort without using the test set.",

      // ===== Tab: External validation =====
      // r.1298
      ext_h2: "External validation",
      // ui
      ext_ref: "Chapter 3 (Sec. 3.2.4, 3.6.6) · Chapter 4 (Sec. 4.8)",
      // r.484
      ext_h_pop: "Ch. 3 · 3.2.4 External population (NHANES)",
      // r.486-513
      ext_p1: "Seven NHANES cycles (2005–2018) linked to 2019 mortality (Ramspek et al., 2021): {{51.6}}% missing fasting glucose and {{52.1}}% triglycerides (native in RF, development median for k-means); selection in Table 3.3.",
      // r.518
      t33_cap: "Selection of the NHANES sample.",
      // r.522
      t33_h1: "Step",
      t33_h2: "Criterion",
      t33_h3: "Subjects",
      // r.524-530
      t33_r0: "participants of the seven cycles",
      t33_r1: "age ≥ 20 years",
      t33_r2: "exclusion of pregnancy",
      t33_r3: "eligible for mortality linkage",
      t33_r4: "albumin, urinary creatinine and ACR &gt; 0",
      t33_r5: "eGFR computable",
      t33_r6: "follow-up time and vital status present",
      // r.535, r.537, r.539
      ext_p4: "Prevalence {{17.6}}% (unweighted analyses); median follow-up 87 months through 31/12/2019 ({{3590}} deaths, {{1102}} cardiovascular).",
      // r.541
      ext_p5: "<strong>Limits:</strong> self-reported diabetes and hypertension; rule R-a refers {{40.0}}% in NHANES (vs {{8.7}}% in development, where hypertension history is filled in {{3.4}}%). Single-measure ACR.",
      // r.988
      ext_h_val: "Ch. 3 · 3.6.6 Model transport",
      // r.990
      ext_p6: "Fixed Random Forest (500 trees, min 20 subjects/leaf) fitted on the {{4350}} training subjects using only the 14 common variables (Table 3.13) and applied to NHANES without re-estimating any parameter.",
      // r.995
      t313_cap: "The 14 common variables and the conversion of NHANES units to those of the development cohort.",
      // r.999
      t313_h1: "Variable",
      t313_h2: "Development cohort",
      t313_h3: "NHANES (conversion)",
      // r.1001-1014
      t313_v1: "age",
      t313_v2: "female sex",
      t313_v4: "waist circumference",
      t313_v5: "systolic pressure",
      t313_v6: "diastolic pressure",
      t313_v8: "fasting glucose",
      t313_v9: "triglycerides",
      t313_v10: "HDL cholesterol",
      t313_v11: "uric acid",
      t313_v12: "haemoglobin",
      t313_v13: "diabetes",
      t313_v14: "hypertension",
      // r.1019
      ext_p7: "Equal-exams comparison vs R-a ({{13788}} selected; criterion: ΔN &gt; 0 with CI &gt; 0) and age/sex-adjusted Cox model (Cox, 1972) on mortality among discordant cases (post-hoc, pre-specified reading rule).",
      // r.353
      ext_note: "14-variable models developed after test opening and transported from CV directly to NHANES.",
      // r.1298
      ext_h_res: "Ch. 4 · 4.8 External validation",
      // r.1305
      fig49_title: "Comparison at an equal number of exams in NHANES with rule R-a",
      // r.1305
      fig49_cap: "Equal-exams comparison in NHANES vs R-a (unretuned 14-variable RF): (A) positives found (95% CI from {{1000}} bootstrap resamples); (B) discordant cases by criterion.",
      // r.1309
      ext_p9: "RF finds {{4710}} positives vs {{4300}} for the rule: +410 (95% CI 351–469; +{{9.5}}%; 34 vs 31 per 100 examined; discordant 697 RF vs 287 rule, p &lt; 10<sup>−39</sup>; Figure 4.9A).",
      // r.1311
      ext_p10: "14-variable AUROC rises from {{0.690}} ({{0.662}}–{{0.719}}) in development to {{0.790}} ({{0.783}}–{{0.796}}) in NHANES (where {{45.1}}% of positives have reduced eGFR vs {{14.8}}%). Mean probability {{14.6}}% (&lt; {{17.6}}%: needs recalibration for absolute risk; ranking unaffected).",
      // r.1313
      ext_p11: "RF-added cases more often have reduced filtration ({{43.6}}% vs {{33.8}}%; Figure 4.9B) and are older (median 73 vs 52 years).",
      // r.1315
      ext_p12: "Crude mortality {{34.9}}% (model-only) vs {{15.0}}% (rule-only), driven by age: at equal age and sex, Cox HR = {{0.92}} ({{0.65}}–{{1.30}}), heart {{0.81}} ({{0.41}}–{{1.60}}), cancer {{1.21}} ({{0.57}}–{{2.59}}). Added cases carry clinical weight compatible with rule-selected ones.",
      // r.1317
      ext_h_fil: "Ch. 4 · 4.8.1 Model for reduced filtration",
      // r.1023-1025
      ext_p13: "Post-hoc analysis on eGFR &lt; 60 (63 training positives, {{2733}} in NHANES): unretuned comparison of SCORED (Bang, 2007), SCORED + uric acid, RF, 14-var logistic and XGBoost (primary: ΔAUROC XGBoost vs SCORED).",
      // r.1319
      ext_p15: "Primary analysis negative: XGBoost loses {{0.053}} AUROC vs SCORED ({{-0.059}} / {{-0.047}}, p &lt; {{0.001}}), while RF and logistic stay within {{0.005}} (few training positives make flexible models overfit).",
      // r.1324
      fig410_title: "Reduced filtration (eGFR &lt; 60) in NHANES",
      // r.1324
      fig410_cap: "eGFR &lt; 60 in NHANES without retraining: (A) overall and age-stratified AUROC; (B) cases found in top 5%, 10% and 20%.",
      // r.1328
      ext_p16: "Adding uric acid to SCORED lifts AUROC to {{0.914}} ({{0.909}}–{{0.919}}; +{{0.028}} over SCORED, p &lt; {{0.001}}; +{{0.032}} over age+sex), holding across both age bands (Figure 4.10A).",
      // r.1330
      ext_p17: "In the top 5% of NHANES, SCORED + uric acid finds {{1076}} cases vs 841 (+235, CI 180–294; 62 vs 49 per 100 examined); +236 at 10%, +175 at 20% (XGBoost below SCORED everywhere; on albuminuria +{{0.005}} AUROC).",

      // ===== Tab: Explainability and checks =====
      // r.1332
      ver_h2: "Explainability and checks",
      // ui
      ver_ref: "Chapter 3 (Sec. 3.7, 3.8) · Chapter 4 (Sec. 4.9)",
      // r.1031, r.1334
      ver_h_int: "Ch. 3 (Sec. 3.7.1) &amp; Ch. 4 (Sec. 4.9.1) · Model interpretation",
      // r.1033
      ver_p1: "Odds ratios for logistic models and SHAP values (Lundberg &amp; Lee, 2017) for RF and XGBoost (explanatory, non-causal).",
      // r.1336
      ver_p2: "SHAP (RF/XGBoost): age, alkaline phosphatase, FIB-4 and C-peptide; penalised logistic relies on retinopathy, known hypertension and low haemoglobin. No substitute for kidney tests.",
      // r.1035, r.1338
      ver_h_pip: "Ch. 3 (Sec. 3.7.2) &amp; Ch. 4 (Sec. 4.9.2) · Pipeline and label checks",
      // r.1037
      ver_p3: "Before interpreting the results it is necessary to rule out that they depend on a defect of the pipeline or of the label. There are four checks.",
      // r.1039
      ver_chk1: "<strong>Positive control.</strong> Urinary albumin, the numerator of ACR, is added to the predictors. If the pipeline works, the AUROC must rise; the result is explanatory and not predictive.",
      // r.1040
      ver_chk2: "<strong>Consequence variables.</strong> The evaluations are repeated without the seven variables altered by kidney disease.",
      // r.1041
      ver_chk3: "<strong>ACR units.</strong> The predictions are re-evaluated with alternative ACR thresholds, without retraining.",
      // r.1042
      ver_chk4: "<strong>Learning curve.</strong> The penalised logistic regression and XGBoost are retrained on increasing shares of the training set, from 20 to 100%, to estimate how much more data would matter.",
      // r.1340
      ver_p4: "Positive control (urinary albumin): XGBoost rises from {{0.696}} ({{0.668}}–{{0.724}}) to {{0.933}} ({{0.917}}–{{0.949}}). Removing the 7 consequence variables causes no significant change; alternative ACR unit (threshold 53) RF {{0.706}} ({{0.673}}–{{0.738}}); 60–100% learning curve {{0.694}}→{{0.700}} (logistic) and {{0.690}}→{{0.698}} (XGBoost).",
      // r.1045, r.1342
      ver_h_seg: "Ch. 3 (Sec. 3.7.3) &amp; Ch. 4 (Sec. 4.9.3) · Checks on the learned signal",
      // r.1049
      ver_seg1: "<strong>Kidneys or muscles:</strong> log(ACR) decomposition (criterion: urinary creatinine CI entirely &gt; {{0.10}}) and recount at median urinary creatinine.",
      // r.1051
      ver_seg2: "<strong>Sub-threshold risk:</strong> among {{28433}} KDIGO-healthy NHANES subjects, score (14 variables) vs ACR adjusted for age and sex.",
      // r.1053-1055
      ver_seg3: "<strong>Mortality (Cox, 1972):</strong> HR per SD (age/sex and +ACR; accidental deaths as negative control) and step test at ACR = 30 (ΔAIC ≥ 2).",
      // r.1344
      ver_p7: "Only 16% (CI 8–23%) of the association passes through urinary creatinine (below the &gt; 10% CI criterion); at median urinary creatinine RF keeps 21/22 added cases in development (CI 6–35) and 377/410 in NHANES (CI 317–440).",
      // r.1346
      ver_p8: "In NHANES mortality rises continuously with ACR without a step at 30 mg/g (ΔAIC &lt; 2; Matsushita et al., 2010): at 10 mg/g risk is already {{1.38}}× ({{1.31}}–{{1.45}}) that at 5 mg/g (Figure 4.11A).",
      // r.1351
      fig411_title: "Mortality and ACR in NHANES",
      // r.1351
      fig411_cap: "Mortality and ACR in NHANES (95% CI): (A) spline vs ACR 5 mg/g; (B) in {{28433}} KDIGO-healthy subjects, HR per SD (negative control: accidental deaths).",
      // r.1355
      ver_p9: "In {{28433}} KDIGO-healthy subjects the unsupervised score rises by {{0.092}} SD ({{0.080}}–{{0.104}}) per ACR doubling and links each SD to +38% cardiovascular mortality (HR {{1.38}} [{{1.20}}–{{1.58}}]; +28% at equal ACR, HR {{1.28}} [{{1.12}}–{{1.47}}]), null for accidents (Figure 4.11B).",
      // r.1057
      ver_h_lim: "Ch. 3 · 3.8 Limits of the protocol",
      // r.1061
      ver_lim1: "<strong>Single 5-fold partition:</strong> no multi-seed repetition.",
      // r.1062
      ver_lim2: "<strong>Rare severe cases:</strong> 71 in training, 23 in test (only large differences emerge).",
      // r.1063
      ver_lim3: "<strong>No day separation:</strong> internal test from the same cohort and period.",
      // r.1064
      ver_lim4: "<strong>Known risk factors:</strong> mortality association reflects known cardiovascular factors and does not prove independent risk.",

      // ===== Tab: Gallery =====
      // r.1071
      gal_h2: "Gallery of figures",
      // ui
      gal_ref: "Chapter 3 (Sec. 3.9) · Figures from Chapters 3 &amp; 4",
      // r.1071
      gal_p: "All figures from Chapters 3 and 4, searchable by thesis title and numbering.",

      // ===== Footer =====
      // ui
      foot_left: "<strong>K-Risk</strong> · Interactive prototype of the thesis",
      // r.65, r.70, r.97, r.103
      foot_center: "Francesco Coppola · University of Salerno · Bachelor's Degree in Computer Science · Academic Year 2025/2026",
      // r.91
      foot_supervisors: "Supervisors: Dr Fabiola De Marco, Dr Domenico Rossi",
      // r.1084
      foot_code: "Code: github.com/KekkoCoppola/K-Risk"
    }
  }
};
