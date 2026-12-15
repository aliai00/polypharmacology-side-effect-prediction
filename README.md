# Multi-Task Polypharmacological Profiling: Predicting Systemic Side Effects & Clinical Incidence from Molecular Structure

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-green.svg)](https://www.rdkit.org/)

## Overview
Small-molecule drugs rarely act on a single biological target; their off-target interactions drive complex **polypharmacological profiles** and clinical adverse drug reactions (ADRs). 

This repository implements an end-to-end machine learning pipeline that predicts both **systemic organ-level toxicity probabilities** and **continuous clinical incidence percentages (%)** directly from canonical SMILES strings. Built specifically to address the **low-data regime** and **clinical reporting sparsity** inherent in FDA drug labels, the framework combines pre-trained chemical language model embeddings (**ChemBERTa**) with domain-specific physicochemical descriptors and **ECFP4 Morgan fingerprints**.

---

## Key Methodological Highlights
* **Strict Chemical Generalization (`Murcko Scaffold Split`):** All evaluations are conducted under scaffold-based splitting rather than random splitting to prevent structural data leakage and assess generalization to novel chemical series.
* **Hybrid Molecular Representation (`1,799 Features`):**
  * **Semantic Embeddings (768-D):** Mean-pooled representations extracted from `seyonec/ChemBERTa-zinc-base-v1`.
  * **Substructure Fingerprints (1,024-D):** RDKit Morgan circular fingerprints (`radius=2`, ECFP4).
  * **Pharmacokinetic Descriptors (7-D):** Molecular Weight, LogP, TPSA, HBD, HBA, Rotatable Bonds, and Aromatic Rings.
* **Handling Clinical Data Sparsity (`Masked Multi-Task Loss`):** In raw clinical trial frequency datasets (SIDER 4.1 `meddra_freq`), unreported side effects are missing (`NaN`) rather than true zeros. Replacing `NaN` with `0` induces severe downward bias. We formulate a custom **Masked Smooth-L1 / MSE Loss** in PyTorch alongside per-task valid-sample Random Forest regressors to train exclusively on verified clinical trial measurements.

---

## Experimental Results & Iterative Evolution

### Phase 1: Systemic Organ-Class Classification (1,394 FDA Drugs, 19 MedDRA SOCs)
Evaluated on unseen Murcko scaffolds (`n = 140` test molecules):

| Model Architecture | Mean Test ROC-AUC | Top Performing Organ Systems (ROC-AUC) |
| :--- | :---: | :--- |
| Multi-Task Neural Network (ChemBERTa + PhysChem) | 0.5987 | Blood/Lymphatic (`0.682`), Immune (`0.661`) |
| Multi-Output Random Forest (Hybrid Features) | 0.6311 | Reproductive (`0.731`), Infections (`0.717`) |
| **Hybrid Ensemble (Neural Net + Random Forest)** | **0.6211** | **Blood/Lymphatic (`0.694`), Musculoskeletal (`0.679`)** |

### Phase 2: Continuous Clinical Incidence Regression (`meddra_freq`, 894 Drugs)
To move beyond binary classification, we extracted numerical incidence rates from clinical trials and investigated the impact of target sparsity:

1. **Zero-Imputation Baseline (`30 targets`):** Filling missing trial values with `0.0%` yielded a low MAE (`3.64%`) due to severe under-prediction (e.g., predicting `6.53%` vs. `42.50%` actual nausea for *Pentostatin*).
2. **Masked Multi-Task Learning (`30 targets`, 45.3% density):** Training only on non-missing labels eliminated zero-inflation bias (`MAE = 6.36%`).
3. **Dense Target Filtering + Direct Scale MSE (`8 core clinical endpoints`, >55% density):** Filtering high-sparsity endpoints and removing logarithmic compression enabled realistic incidence estimation on unseen test compounds (e.g., *Pentostatin* test case: Diarrhoea predicted `16.75%` vs. `16.00%` actual; Headache `16.30%` vs. `19.67%` actual; Asthenia `22.13%` vs. `26.83%` actual).

---

## Repository Structure
```text
├── notebooks/
│   ├── 01_Data_Prep_and_Feature_Extraction.ipynb
│   ├── 02_Binary_Systemic_Profiling_v1.ipynb
│   └── 03_Clinical_Frequency_Regression_v2.ipynb
├── assets/
│   ├── Diphenhydramine_profile.png
│   └── feature_importance.png
└── README.md
