# Veterinary AI, Biosecurity & Clinical Analytics Portfolio

**Guse Mantong Gopep, DVM, MSc**  
Chief Superintendent of Quarantine — Nigeria Agricultural Quarantine Service (NAQS), Jos, Plateau State  
Jos South, Plateau State, Nigeria • [drmantonggopep@gmail.com](mailto:drmantonggopep@gmail.com) • [mantonggopep@gmail.com](mailto:mantonggopep@gmail.com)

A compact, reproducible Python portfolio connecting **veterinary medicine, regulatory biosecurity, precision livestock/aquaculture AI, and experimental physiology**. Built to support 2027 Ph.D. applications in veterinary epidemiology, biosecurity, precision livestock farming, and aquatic animal health.

---

## Portfolio Overview & Verified Results

| # | Project | Core Tools | Data Provenance | Key Output / Metric |
| :-: | :--- | :--- | :--- | :--- |
| **01** | [**Transboundary Disease SEIR & Quarantine Risk ML**](01_transboundary_disease_biosecurity_ml/01_transboundary_biosecurity_ml.ipynb) | `scipy`, `scikit-learn`, `pandas` | Illustrative SEIR (`R₀=2.8`) + Synthetic inspection dataset (`n=1,500`, seed `42`) | Combined quarantine + vaccination cuts peak by **99.5%**; 5-fold CV **ROC-AUC = 0.779 ± 0.026** (LogReg) |
| **02** | [**Livestock Bioacoustics & Biological Morphology CV**](02_livestock_bioacoustics_computer_vision/02_bioacoustics_and_cv_pipeline.ipynb) | `librosa`, `opencv-python-headless`, `scikit-learn` | Synthetic benchmarks (`n=180` audio clips, `n=240` `96×96` microscopy images, seed `42`) | Audio **RBF SVM: 100.0% CV acc.**; Morphology **RF: 100.0%**, **MLP: 99.2%** |
| **03** | [**Piglet Isoflurane Anaesthesia Physiology Analysis**](03_piglet_isoflurane_physiology_analysis/03_piglet_isoflurane_analysis.ipynb) | `pandas`, `numpy`, `matplotlib` | **Real** experimental summary data (`n=4`, Tables 1–4, Gopep manuscript) | Erythroid indices stable (**max Δ ≤ 4.8%**); transient **+68.1%** glucose & **−53.1%** resp. rate shift at 20 min |

> *Transparency note:* Projects 01 and 02 use clearly labeled **synthetic benchmarks** (zero confidential agency data). Clean synthetic audio/image benchmarks naturally yield higher accuracy than noisy field recordings or real microscopy imagery; Project 03 uses **real aggregate experimental data** transcribed verbatim from my manuscript without fabricating individual-animal observations or p-values.

---

## 01 — Transboundary Livestock Disease SEIR & Quarantine Inspection ML

Models a 120-day transboundary livestock outbreak (`N = 10,000`, `R₀ = 2.8`) across border quarantine and vaccination interventions, paired with a 5-fold cross-validated risk-scoring pipeline to prioritize high-risk consignments.

![SEIR Quarantine and Vaccination Intervention Simulation](01_transboundary_disease_biosecurity_ml/figures/seir_quarantine_intervention.png)

![Quarantine Consignment Risk Classifier Evaluation](01_transboundary_disease_biosecurity_ml/figures/quarantine_risk_ml_eval.png)

---

## 02 — Precision Livestock Bioacoustics & Biological Morphology Computer Vision

Demonstrates two transferable sensing pipelines directly relevant to smart livestock welfare monitoring and automated aquaculture/cytology imaging (e.g., Imaging FlowCytobot):
- **Bioacoustics (`librosa`):** Extracts 36 MFCC, spectral, zero-crossing, and energy features across 3 vocalization classes (*Calm Baseline*, *Respiratory Cough*, *Distress Call*).
- **Microscopy Computer Vision (`OpenCV`):** Applies Otsu segmentation, contour geometry, rotation-invariant Hu moments, and Sobel edge descriptors across 3 morphological classes (*Spherical*, *Filamentous Chain*, *Colonial Cluster*).

![Livestock Bioacoustics Mel-Spectrograms and Confusion Matrix](02_livestock_bioacoustics_computer_vision/figures/bioacoustics_spectrogram_eval.png)

![Biological Morphology CV Gallery and Confusion Matrix](02_livestock_bioacoustics_computer_vision/figures/cv_morphology_eval.png)

---

## 03 — Isoflurane Anaesthesia in Nigerian Indigenous Piglets (Real Manuscript Data)

Reproducible visualization and percent-change audit of **Tables 1–4** from *Effects of Isoflurane Anaesthesia on Haematological Parameters, Vital Signs, Blood Glucose, and Sleep Patterns in Nigerian Indigenous Piglets* (`1.82%` isoflurane, `1.3× MAC`, `n = 4`, induction `40 ± 10 s`, recovery `720 ± 70 s`).

![Isoflurane Anaesthesia Trajectories in Nigerian Indigenous Piglets](03_piglet_isoflurane_physiology_analysis/figures/piglet_isoflurane_trajectories.png)

---

## How to Reproduce Locally

```bash
pip install -r requirements.txt
python 01_transboundary_disease_biosecurity_ml/seir_and_quarantine_ml.py
python 02_livestock_bioacoustics_computer_vision/bioacoustics_and_cv_pipeline.py
python 03_piglet_isoflurane_physiology_analysis/analyze_isoflurane_piglets.py
```

---

## Selected Credentials
- **MSc in Veterinary Surgery** (Aug 2025) & **DVM** (2017) — Joseph Sarwuan Tarka University, Makurdi, Nigeria
- **Google Data Analytics**, **Advanced Data Analytics**, and **Cloud Machine Learning** Professional Certificates (2023)
- **Infectious Disease Transmission Models** — Johns Hopkins University (2023)
- **Understanding Research Methods** — SOAS University of London (2023)
- **Dairy Production and Management** — Penn State University (In Progress)
