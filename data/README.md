# Dati

Questa cartella contiene il dataset originale e il suo dizionario delle variabili. I file derivati (split e training bilanciati) sono generati dagli script di `src/data/`.

---

## 1. Provenienza e citazione

I dati provengono da un Data Descriptor ad accesso aperto pubblicato su *Scientific Data* e archiviato su Zenodo. Sono un'indagine di popolazione sugli adulti di etnia Jinuo, condotta dal reparto di Diabetologia ed Endocrinologia di un ospedale di Shanghai dal 10 febbraio al 7 aprile 2012: 5.922 righe e 190 colonne.

* **Articolo:** Li, J., Zheng, H., Zhou, Y. & Jiang, F. *A bimodal dataset for diabetes research.* Scientific Data **13**, 652 (2026)
* **DOI dell'articolo:** [10.1038/s41597-026-06923-y](https://doi.org/10.1038/s41597-026-06923-y)
* **PubMed ID:** [41813689](https://pubmed.ncbi.nlm.nih.gov/41813689/)
* **Archivio Zenodo:** [10.5281/zenodo.18270337](https://doi.org/10.5281/zenodo.18270337)
* **Supplementary Information (DOCX, sul sito dell'editore):** [Media Object MOESM1](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41597-026-06923-y/MediaObjects/41597_2026_6923_MOESM1_ESM.docx)

Se usi o estendi questo repository, cita la fonte primaria:

```bibtex
@article{li2026bimodal,
  author  = {Li, Jiandun and Zheng, Huiyao and Zhou, Yabin and Jiang, Fusong},
  title   = {A bimodal dataset for diabetes research},
  journal = {Scientific Data},
  volume  = {13},
  number  = {1},
  pages   = {652},
  year    = {2026},
  doi     = {10.1038/s41597-026-06923-y},
  url     = {https://doi.org/10.1038/s41597-026-06923-y}
}
```

---

## 2. File inclusi nel repository

Il dataset originale è incluso in `data/raw/` senza modifiche, come consentito dalla licenza **Creative Commons Attribution 4.0 International (CC BY 4.0)**, citando la fonte indicata sopra.

| File | Origine | SHA-256 |
|------|---------|---------|
| `raw/Dataset for diabetes research.xlsx` | Zenodo, record 10.5281/zenodo.18270337 (v10) | `4e0545be6ba61381368100556f7f18980b19a5d4d444ee6fb75263e207bd5380` |
| `raw/Supplementary Information.pdf` | Supplementary Information dell'articolo | `7d89ffb7c83ac74c70b9410eb3800ad674614c9dd8d6741e278c46a17a8589ea` |

L'impronta SHA-256 permette di verificare che il file sia identico a quello usato nel progetto:

```bash
sha256sum "data/raw/Dataset for diabetes research.xlsx"
```

Le cartelle `processed/` (split train/test) e `augmented/` (training bilanciati per ciascun fold) contengono solo dati generati dagli script in `src/` e non sono versionate. I dati NHANES usati per la validazione esterna vanno scaricati a parte in `external/nhanes/` (elenco dei file in [`analisi_impatto/README.md`](../analisi_impatto/README.md)).