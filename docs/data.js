// K-Risk · Prototipo interattivo della tesi
// Struttura delle schede, tabelle e figure. Tutti i testi stanno in i18n.js.
// Convenzioni delle celle: "i:chiave" = testo tradotto da i18n.js;
// altrimenti testo neutro: {{0.703}} = numero formattato per lingua
// (virgola in IT, punto in EN), `Age` = nome di variabile.
// I riferimenti "r.N" sono righe di docs/thesis/main.tex
// (snapshot SHA-256 a65b486d…40bc8ab).

window.KRISK_DATA = {
  // Barra dei livelli nella testata: Tabella 3.1 (r.441-444)
  levels: [
    { label: "i:lvl_basso", n: "{{5234}}", w: 5234, cls: "seg-dark" },
    { label: "i:lvl_moderato", n: "473", w: 473, cls: "seg-yellow" },
    { label: "i:lvl_alto", n: "67", w: 67, cls: "seg-hatched" },
    { label: "i:lvl_molto_alto", n: "27", w: 27, cls: "seg-outline" }
  ],

  // Schede nell'ordine della procedura (r.1071): Capitolo 1, Capitolo 3 e Capitolo 4
  tabs: [
    {
      id: "tab-intro", nav: "nav_intro", h2: "intro_h2", ref: "intro_ref",
      blocks: [
        { h: "intro_h_ckd" },
        { p: "intro_p_ckd1" },
        { h: "intro_h_obj" },
        { list: ["intro_obj1", "intro_obj2", "intro_obj3", "intro_obj4", "intro_obj5"], ordered: true },
        { flow: ["intro_flow1", "intro_flow2", "intro_flow3", "intro_flow4", "intro_flow5", "intro_flow6", "intro_flow7", "intro_flow8", "intro_flow9", "intro_flow10"], num: "1.1", cap: "intro_flow_cap" },
        // Capitolo 5 in breve
        { details: "c5_sum", body: [ { p: "c5_p" }, { h: "c5_h_contr" }, { list: ["c5_c1", "c5_c2", "c5_c3", "c5_c4", "c5_c5", "c5_c6"] }, { h: "c5_h_lim" }, { list: ["c5_l1", "c5_l2", "c5_l3", "c5_l4", "c5_l5", "c5_l6"] }, { h: "c5_h_svi" }, { list: ["c5_s1", "c5_s2", "c5_s3", "c5_s4"] } ] },
        { h: "intro_h_rules" },
        { p: "intro_p_rules1" },
        { list: ["intro_rule1", "intro_rule2", "intro_rule3"] }
      ]
    },
    {
      id: "tab-dataset", nav: "nav_dataset", h2: "ds_h2", ref: "ds_ref",
      blocks: [
        { h: "ds_h_orig" },
        { p: "ds_p_orig1" },
        { h: "ds_h_pop" },
        { p: "ds_p_pop1" },
        { table: "t3_1" },
        { fig: "f3_2" },
        { h: "ds_h_crit" },
        { list: ["ds_crit1", "ds_crit2", "ds_crit3", "ds_crit4", "ds_crit5", "ds_crit6"], ordered: true },
        { fig: "f3_3" }
      ]
    },
    {
      id: "tab-pre", nav: "nav_pre", h2: "pre_h2", ref: "pre_ref",
      blocks: [
        { h: "pre_h_lab" },
        { p: "pre_p_lab1" },
        { p: "pre_p_lab3" },
        { h: "pre_h_split" },
        { p: "pre_p_split2" },
        { table: "t3_4" },
        { p: "pre_p_split3" },
        { fig: "f3_4" },
        { p: "pre_p_split4" },
        { h: "pre_h_cod" },
        { p: "pre_p_cod" },
        { h: "pre_h_imp" },
        { p: "pre_p_imp1" },
        { p: "pre_p_imp2" },
        { p: "pre_p_imp4" }
      ]
    },
    {
      id: "tab-feat", nav: "nav_feat", h2: "feat_h2", ref: "feat_ref",
      blocks: [
        { h: "feat_h_amm" },
        { p: "feat_p_amm" },
        { table: "t3_5" },
        { h: "feat_h_esc" },
        { table: "t3_6" },
        { fig: "f3_5" },
        { p: "feat_p_kept" },
        { h: "feat_h_leak" },
        { p: "feat_p_leak" },
        { fig: "f3_6" },
        { h: "feat_h_cons" },
        { p: "feat_p_cons" }
      ]
    },
    {
      id: "tab-rec", nav: "nav_rec", h2: "rec_h2", ref: "rec_ref",
      blocks: [
        { h: "rec_h_mod" },
        { table: "t3_7" },
        { p: "rec_p_roles" },
        { h: "rec_h_opt" },
        { p: "rec_p_opt" },
        { h: "rec_h_cv" },
        { p: "rec_p_cv" },
        { h: "rec_h_soglia" },
        { p: "rec_p_soglia1" },
        { h: "rec_h_met" },
        { p: "rec_p_met" },
        { h: "rec_h_res" },
        { p: "rec_p_res1" },
        { fig: "f4_1" },
        { p: "rec_p_res2" },
        { p: "rec_p_res3" },
        { table: "t4_1" },
        { p: "rec_p_res5" },
        { fig: "f4_2" },
        { p: "rec_p_res6" }
      ]
    },
    {
      id: "tab-liv", nav: "nav_liv", h2: "liv_h2", ref: "liv_ref",
      blocks: [
        { h: "liv_h_met" },
        { p: "liv_p_met" },
        { h: "liv_h_res" },
        { fig: "f4_3" },
        { p: "liv_p2" },
        { p: "liv_p3" },
        { p: "liv_p4" }
      ]
    },
    {
      id: "tab-bil", nav: "nav_bil", h2: "bil_h2", ref: "bil_ref",
      blocks: [
        { h: "bil_h_met" },
        { p: "bil_p1" },
        { table: "t3_9" },
        { p: "bil_p2" },
        { h: "bil_h_res" },
        { fig: "f4_4" },
        { p: "bil_p5" },
        { p: "bil_p6" }
      ]
    },
    {
      id: "tab-esp", nav: "nav_esp", h2: "esp_h2", ref: "esp_ref",
      blocks: [
        { h: "esp_h_met" },
        { p: "esp_p1" },
        { table: "t3_10" },
        { p: "esp_p2" },
        { h: "esp_h_res" },
        { fig: "f4_5" },
        { p: "esp_p4" }
      ]
    },
    {
      id: "tab-ns", nav: "nav_ns", h2: "ns_h2", ref: "ns_ref",
      blocks: [
        { h: "ns_h_met" },
        { p: "ns_p1" },
        { table: "t3_11" },
        { p: "ns_p3" },
        { h: "ns_h_res" },
        { h: "ns_h_expl" },
        { fig: "f4_6" },
        { p: "ns_p6" },
        { p: "ns_p7" },
        { p: "ns_p8" },
        { fig: "f4_7" },
        { p: "ns_p9" },
        { h: "ns_h_pred" },
        { p: "ns_p10" }
      ]
    },
    {
      id: "tab-ut", nav: "nav_ut", h2: "ut_h2", ref: "ut_ref",
      blocks: [
        { h: "ut_h_met" },
        { p: "ut_p_nb1" },
        { p: "ut_p_nb2" },
        { sim: true },
        { h: "ut_h_res" },
        { p: "ut_p_r1" },
        { table: "t4_2" },
        { p: "ut_p_r3" },
        { p: "ut_p_r4" },
        { h: "ut_h_par" },
        { p: "ut_p_par1" },
        { note: "ut_p_par2" },
        { fig: "f4_8" },
        { p: "ut_p_par4" },
        { p: "ut_p_par5" },
        { p: "ut_p_par6" },
        { note: "ut_p_par7" }
      ]
    },
    {
      id: "tab-test", nav: "nav_test", h2: "test_h2", ref: "test_ref",
      blocks: [
        { h: "test_h_met" },
        { table: "t3_12" },
        { h: "test_h_res" },
        { p: "test_p2" },
        { table: "t4_3" },
        { p: "test_p3" },
        { p: "test_p4" },
        { note: "test_note1" },
        { note: "test_note2" }
      ]
    },
    {
      id: "tab-ext", nav: "nav_ext", h2: "ext_h2", ref: "ext_ref",
      blocks: [
        { h: "ext_h_pop" },
        { p: "ext_p1" },
        { table: "t3_3" },
        { p: "ext_p4" },
        { p: "ext_p5" },
        { h: "ext_h_val" },
        { p: "ext_p6" },
        { table: "t3_13" },
        { p: "ext_p7" },
        { note: "ext_note" },
        { h: "ext_h_res" },
        { fig: "f4_9" },
        { p: "ext_p9" },
        { p: "ext_p10" },
        { p: "ext_p11" },
        { p: "ext_p12" },
        { h: "ext_h_fil" },
        { p: "ext_p13" },
        { fig: "f4_10" },
        { p: "ext_p15" },
        { p: "ext_p16" },
        { p: "ext_p17" }
      ]
    },
    {
      id: "tab-ver", nav: "nav_ver", h2: "ver_h2", ref: "ver_ref",
      blocks: [
        { h: "ver_h_int" },
        { p: "ver_p1" },
        { p: "ver_p2" },
        { h: "ver_h_pip" },
        { list: ["ver_chk1", "ver_chk2", "ver_chk3", "ver_chk4"] },
        { p: "ver_p4" },
        { h: "ver_h_seg" },
        { list: ["ver_seg1", "ver_seg2", "ver_seg3"] },
        { p: "ver_p7" },
        { fig: "f4_11" },
        { p: "ver_p8" },
        { p: "ver_p9" },
        { h: "ver_h_lim" },
        { list: ["ver_lim1", "ver_lim2", "ver_lim3", "ver_lim4"] }
      ]
    },
    {
      id: "tab-gal", nav: "nav_gal", h2: "gal_h2", ref: "gal_ref",
      blocks: [
        { p: "gal_p" },
        { gallery: true }
      ]
    }
  ],

  // Figure della tesi (mappa file -> numero stampato: estrazione del Lettore, par. 5.7)
  figures: {
    f3_2: { num: "3.2", src: "analytics/dataset/01_kdigo_heatmap.png", title: "fig32_title", cap: "fig32_cap" },
    f3_3: { num: "3.3", src: "analytics/phase_d/03_urine_creatinine_by_day.png", title: "fig33_title", cap: "fig33_cap" },
    f3_4: { num: "3.4", src: "analytics/split/04_stratification_simulation.png", title: "fig34_title", cap: "fig34_cap" },
    f3_5: { num: "3.5", src: "analytics/preprocessing/01_column_map.png", title: "fig35_title", cap: "fig35_cap" },
    f3_6: { num: "3.6", src: "analytics/preprocessing/02_univariate_auc.png", title: "fig36_title", cap: "fig36_cap" },
    f4_1: { num: "4.1", src: "analytics/capitolo4/fig4_2_criteri.png", title: "fig41_title", cap: "fig41_cap" },
    f4_2: { num: "4.2", src: "analytics/capitolo4/fig4_3_calibrazione.png", title: "fig42_title", cap: "fig42_cap" },
    f4_3: { num: "4.3", src: "analytics/capitolo4/fig4_4_livelli.png", title: "fig43_title", cap: "fig43_cap" },
    f4_4: { num: "4.4", src: "analytics/capitolo4/fig4_5_bilanciamento.png", title: "fig44_title", cap: "fig44_cap" },
    f4_5: { num: "4.5", src: "analytics/capitolo4/fig4_6_esplorativi.png", title: "fig45_title", cap: "fig45_cap" },
    f4_6: { num: "4.6", src: "analytics/capitolo4/fig4_7_gruppi_kdigo.png", title: "fig46_title", cap: "fig46_cap" },
    f4_7: { num: "4.7", src: "analytics/capitolo4/fig4_8_fasce_acr.png", title: "fig47_title", cap: "fig47_cap" },
    f4_8: { num: "4.8", src: "analytics/capitolo4/fig4_9_parita.png", title: "fig48_title", cap: "fig48_cap" },
    f4_9: { num: "4.9", src: "analytics/capitolo4/fig4_10_nhanes_parita.png", title: "fig49_title", cap: "fig49_cap" },
    f4_10: { num: "4.10", src: "analytics/capitolo4/fig4_11_filtrazione.png", title: "fig410_title", cap: "fig410_cap" },
    f4_11: { num: "4.11", src: "analytics/capitolo4/fig4_12_sotto_soglia.png", title: "fig411_title", cap: "fig411_cap" }
  },

  // Galleria: tutte le figure della tesi che hanno un file (la Figura 3.7 non ha file)
  gallery: ["f3_2", "f3_3", "f3_4", "f3_5", "f3_6", "f4_1", "f4_2", "f4_3", "f4_4", "f4_5", "f4_6", "f4_7", "f4_8", "f4_9", "f4_10", "f4_11"],

  // Tabelle della tesi (numeri come stampati)
  tables: {
    // Tabella 3.1, r.432-449
    t3_1: {
      num: "3.1", cap: "t31_cap", numCols: [1, 2], totalLast: true,
      head: ["i:t31_h1", "i:t31_h2", "i:t31_h3"],
      rows: [
        ["i:lvl_basso", "{{5234}}", "260"],
        ["i:lvl_moderato", "473", "70"],
        ["i:lvl_alto", "67", "15"],
        ["i:lvl_molto_alto", "27", "6"],
        ["i:t_totale", "{{5801}}", "351"]
      ]
    },
    // Tabella 3.3, r.515-533
    t3_3: {
      num: "3.3", cap: "t33_cap", numCols: [2],
      head: ["i:t33_h1", "i:t33_h2", "i:t33_h3"],
      rows: [
        ["–", "i:t33_r0", "{{70190}}"],
        ["1", "i:t33_r1", "{{39749}}"],
        ["2", "i:t33_r2", "{{39041}}"],
        ["3", "i:t33_r3", "{{38924}}"],
        ["4", "i:t33_r4", "{{36450}}"],
        ["5", "i:t33_r5", "{{34494}}"],
        ["6", "i:t33_r6", "{{34494}}"]
      ]
    },
    // Tabella 3.4, r.575-589
    t3_4: {
      num: "3.4", cap: "t34_cap", numCols: [1, 2, 3, 4, 5],
      head: ["i:t34_h1", "i:t34_h2", "i:t34_h3", "i:t34_h4", "i:t34_h5", "i:t34_h6"],
      rows: [
        ["80/20", "{{1161}}", "113", "454", "5", "18"],
        ["75/25", "{{1451}}", "142", "425", "6", "23"],
        ["70/30", "{{1741}}", "170", "397", "8", "27"]
      ]
    },
    // Tabella 3.5, r.637-662
    t3_5: {
      num: "3.5", cap: "t35_cap", numCols: [3], totalLast: true,
      head: ["i:t35_h1", "i:t35_h2", "i:t35_h3", "i:t35_h4"],
      rows: [
        ["i:t35_f1", "`Age`, `Gender`", "N, C", "2"],
        ["i:t35_f2", "`Height`, `Weight`, `BMI`, `waist1`, `hip`, `WHR`, `Fat`", "N", "7"],
        ["i:t35_f3", "`HR`, `Bpsys`, `Bpdia`", "N", "3"],
        ["i:t35_f4", "`FPG`, `PG2h`, `HbA1c`, `GA`, `FINS`, `INS2h`, `FCP`, `CP2h`, `HomaIR`, `ISIGutt`", "N", "10"],
        ["i:t35_f5", "`CHOL`, `TG`, `HDL`, `LDL`", "N", "4"],
        ["i:t35_f6", "`ALT`, `AST`, `ASTALT`, `GGT`, `ALP`, `TBIL`, `DBIL`, `TP`, `ALB`, `AG`, `FIB4`", "N", "11"],
        ["i:t35_f7", "`SUA`", "N", "1"],
        ["i:t35_f8", "`WBC`, `RBC`, `HGB`, `HCT`, `MCV`, `MCH`, `MCHC`, `RDWCV`, `RDWSD`, `PLT`, `MPV`, `PDW`, `PCT`, `NEUT`, `NEUTcount`, `LYMPH`, `LYMPHcount`, `MONO`, `MONOcount`, `EO`, `EOcount`, `BASO`, `BASOcount`", "N", "23"],
        ["i:t35_f9", "`DM`, `DMhis`, `DMfamilyHistory`, `HypertenHis`", "C", "4"],
        ["i:t35_f10", "`DRyd`, `cataract`, `MADPN`, `TFDPN`", "C", "4"],
        ["i:t35_f11", "`Smoking`, `Drinking`, `Tea`", "C", "3"],
        ["i:t35_f12", "`HbsAg`, `HCVAb`", "C", "2"],
        ["i:t_totale", "", "", "74"]
      ]
    },
    // Tabella 3.6, r.668-693
    t3_6: {
      num: "3.6", cap: "t36_cap", numCols: [1], totalLast: true,
      head: ["i:t36_h1", "i:t36_h2", "i:t36_h3"],
      rows: [
        ["i:t36_m1", "16", "i:t36_e1"],
        ["i:t36_m2", "2", "i:t36_e2"],
        ["i:t36_m3", "5", "i:t36_e3"],
        ["i:t36_m4", "3", "i:t36_e4"],
        ["i:t36_m5", "22", "i:t36_e5"],
        ["i:t36_m6", "7", "i:t36_e6"],
        ["i:t36_m7", "37", "i:t36_e7"],
        ["i:t36_m8", "1", "i:t36_e8"],
        ["i:t36_m9", "2", "`IDBIL` = `TBIL` − `DBIL`; `GLO` = `TP` − `ALB`"],
        ["i:t36_m10", "15", "i:t36_e10"],
        ["i:t36_m11", "1", "i:t36_e11"],
        ["i:t36_m12", "5", "`leg`, `LC`, `LCcount`, `ALY`, `ALYcount`"],
        ["i:t_totale", "116", ""]
      ]
    },
    // Tabella 3.7, r.727-743
    t3_7: {
      num: "3.7", cap: "t37_cap",
      head: ["i:t37_h1", "i:t37_h2", "i:t37_h3"],
      rows: [
        ["i:m_maggioranza", "i:t37_r1", "i:t37_i1"],
        ["i:m_scored", "i:t37_r2", "i:t37_i2"],
        ["i:m_penalizzata", "i:t37_r3", "`LogisticRegression`, solver `saga`, elastic net"],
        ["Random Forest", "i:t37_r4", "`RandomForestClassifier`"],
        ["XGBoost", "i:t37_r5", "`XGBClassifier`, `tree_method=hist`"]
      ]
    },
    // Tabella 3.9, r.805-824
    t3_9: {
      num: "3.9", cap: "t39_cap",
      head: ["i:t39_h1", "i:t39_h2"],
      rows: [
        ["i:t39_t1", "i:t39_d1"],
        ["i:t39_t2", "i:t39_d2"],
        ["i:t39_t3", "i:t39_d3"],
        ["i:t39_t4", "i:t39_d4"],
        ["SMOTE-NC", "i:t39_d5"],
        ["i:t39_t6", "i:t39_d6"],
        ["i:t39_t7", "i:t39_d7"],
        ["i:t39_t8", "i:t39_d8"]
      ]
    },
    // Tabella 3.10, r.847-874
    t3_10: {
      num: "3.10", cap: "t310_cap",
      head: ["i:t310_h1", "i:t310_h2"],
      rows: [
        ["i:t310_c1", "i:t310_d1"],
        ["i:t310_c2", "i:t310_d2"],
        ["i:t310_c3", "i:t310_d3"],
        ["i:t310_c4", "i:t310_d4"],
        ["i:t310_c5", "i:t310_d5"],
        ["i:t310_c6", "i:t310_d6"],
        ["CatBoost", "`iterations` 200–1200, `learning_rate` {{0.01}}–{{0.3}}, `depth` 1–8, `l2_leaf_reg` 1–10"],
        ["LightGBM", "i:t310_d8"],
        ["EBM", "i:t310_d9"],
        ["TabPFN v2", "i:t310_d10"],
        ["i:t310_c11", "i:t310_d11"],
        ["i:t310_c12", "i:t310_d12"],
        ["i:t310_c13", "i:t310_d13"],
        ["i:t310_c14", "i:t310_d14"],
        ["i:t310_c15", "i:t310_d15"],
        ["i:t310_c16", "i:t310_d16"]
      ]
    },
    // Tabella 3.11, r.886-901
    t3_11: {
      num: "3.11", cap: "t311_cap", numCols: [2],
      head: ["i:t311_h1", "i:t311_h2", "p", "i:t311_h4"],
      rows: [
        ["Split G", "i:t311_c1", "78", "i:t311_t1"],
        ["Split T", "i:t311_c2", "189", "i:t311_t2"],
        ["i:t311_n3", "i:t311_c3", "74", "i:t311_t3"],
        ["i:t311_n4", "i:t311_c4", "14", "i:t311_t4"]
      ]
    },
    // Tabella 3.12, r.970-986
    t3_12: {
      num: "3.12", cap: "t312_cap",
      head: ["", "i:t312_h2", "i:t312_h3"],
      rows: [
        ["A", "i:t312_a", "i:t312_ca"],
        ["B", "i:t312_b", "i:t312_cb"],
        ["C", "i:t312_c", "i:t312_cc"],
        ["D", "i:t312_d", "i:t312_cd"],
        ["E", "i:t312_e", "i:t312_ce"]
      ]
    },
    // Tabella 3.13, r.992-1017
    t3_13: {
      num: "3.13", cap: "t313_cap",
      head: ["i:t313_h1", "i:t313_h2", "i:t313_h3"],
      rows: [
        ["i:t313_v1", "`Age`", "`RIDAGEYR`"],
        ["i:t313_v2", "`Gender`", "`RIAGENDR` = 2"],
        ["BMI", "`BMI`", "`BMXBMI`"],
        ["i:t313_v4", "`waist1`", "`BMXWAIST`"],
        ["i:t313_v5", "`Bpsys`", "`BPXSY1`–`4`"],
        ["i:t313_v6", "`Bpdia`", "`BPXDI1`–`4`"],
        ["HbA1c", "`HbA1c`", "`LBXGH`"],
        ["i:t313_v8", "`FPG`", "`LBXGLU` / {{18.016}}"],
        ["i:t313_v9", "`TG`", "`LBXTR` / {{88.57}}"],
        ["i:t313_v10", "`HDL`", "`LBDHDD` / {{38.67}}"],
        ["i:t313_v11", "`SUA`", "`LBXSUA` × {{59.48}}"],
        ["i:t313_v12", "`HGB`", "`LBXHGB` × 10"],
        ["i:t313_v13", "`DM` = 1", "`DIQ010` = 1"],
        ["i:t313_v14", "`HypertenHis` = 1", "`BPQ020` = 1"]
      ]
    },
    // Tabella 4.1, r.1107-1122
    t4_1: {
      num: "4.1", cap: "t41_cap", numCols: [1, 2, 3],
      head: ["i:t41_h1", "PR-AUC", "i:t41_h3", "i:t41_h4"],
      rows: [
        ["i:m_scored", "{{0.224}} ({{0.187}}–{{0.266}})", "{{0.209}} ({{0.197}}–{{0.222}})", "{{0.802}} ({{0.789}}–{{0.813}})"],
        ["i:m_penalizzata", "{{0.242}} ({{0.204}}–{{0.285}})", "{{0.223}} ({{0.211}}–{{0.237}})", "{{0.789}} ({{0.776}}–{{0.801}})"],
        ["Random Forest", "{{0.246}} ({{0.207}}–{{0.289}})", "{{0.232}} ({{0.219}}–{{0.246}})", "{{0.781}} ({{0.768}}–{{0.793}})"],
        ["XGBoost", "{{0.251}} ({{0.212}}–{{0.295}})", "{{0.245}} ({{0.232}}–{{0.259}})", "{{0.769}} ({{0.756}}–{{0.781}})"]
      ]
    },
    // Tabella 4.2, r.1222-1246
    t4_2: {
      num: "4.2", cap: "t42_cap", numCols: [1, 2],
      head: ["", "i:t42_h2", "i:t42_h3"],
      rows: [
        { group: "i:t42_g1" },
        ["i:t42_r_evitati", "{{2.3}}", "{{13.1}}"],
        ["i:t42_r_quota", "{{0.867}} ({{0.856}}–{{0.876}})", "{{0.635}} ({{0.621}}–{{0.650}})"],
        ["i:t42_r_sens", "{{0.944}} ({{0.917}}–{{0.962}})", "{{0.833}} ({{0.795}}–{{0.865}})"],
        { group: "i:t42_g2" },
        ["i:t42_r_dia", "{{0.4}}", "{{1.1}}"],
        ["i:t42_r_nodia", "{{2.4}}", "{{13.9}}"],
        { group: "i:t42_g3" },
        ["i:t42_r_quota", "{{0.858}} ({{0.847}}–{{0.869}})", "{{0.613}} ({{0.598}}–{{0.627}})"],
        ["i:t42_r_sens", "{{0.935}} ({{0.902}}–{{0.957}})", "{{0.792}} ({{0.744}}–{{0.833}})"],
        { group: "i:t42_g4" },
        ["i:t42_r_quota", "i:t42_bg_quota", "{{0.377}}"],
        ["i:t42_r_sens", "{{0.85}}", "{{0.732}}"]
      ]
    },
    // Tabella 4.3, r.1275-1290
    t4_3: {
      num: "4.3", cap: "t43_cap", numCols: [1, 2, 3],
      head: ["i:t41_h1", "AUROC", "i:t43_h3", "i:t41_h4"],
      rows: [
        ["i:m_scored", "{{0.723}} ({{0.677}}–{{0.769}})", "{{0.937}} ({{0.884}}–{{0.966}})", "{{0.813}} ({{0.792}}–{{0.832}})"],
        ["i:m_penalizzata", "{{0.714}} ({{0.668}}–{{0.760}})", "{{0.894}} ({{0.833}}–{{0.935}})", "{{0.713}} ({{0.689}}–{{0.735}})"],
        ["Random Forest", "{{0.743}} ({{0.699}}–{{0.786}})", "{{0.894}} ({{0.833}}–{{0.935}})", "{{0.700}} ({{0.675}}–{{0.723}})"],
        ["XGBoost", "{{0.725}} ({{0.680}}–{{0.771}})", "{{0.887}} ({{0.825}}–{{0.929}})", "{{0.734}} ({{0.711}}–{{0.756}})"]
      ]
    }
  },

  // Scheda della soglia (r.1071). Solo fatti scritti nella tesi:
  // soglie da 0,02 a 0,20 con passo 0,005 (r.960; 37 soglie, r.1220);
  // Random Forest sopra entrambe le strategie fra 0,020 e 0,040 e fra 0,050 e 0,200,
  // a 0,045 esaminare tutti non è peggio (r.1220); diabetici fra 0,050-0,075
  // e 0,085-0,200 (r.1250); non diabetici sugli stessi tratti dell'intera popolazione (r.1250).
  threshold: {
    start: 0.02,
    step: 0.005,
    count: 37,
    initial: 10,                      // indice della soglia 0,070
    rfNotWorse: ["0.045"],
    diabetesRanges: [["0.050", "0.075"], ["0.085", "0.200"]],
    // Valori riportati dalla tesi per soglie specifiche
    points: {
      "0.020": { notes: ["ut_sim_pt_002"] },
      "0.050": { notes: ["ut_sim_pt_005"], col: 1 },
      "0.070": { notes: ["ut_sim_pt_007"], col: 2, test: "ut_sim_test_007" },
      "0.100": { test: "ut_sim_test_010" },
      "0.200": { notes: ["ut_sim_pt_020"] }
    }
  }
};
