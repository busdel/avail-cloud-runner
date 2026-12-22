# Datasets and methods (AVAIL)

This document is the data and method supplement. It describes
what each cohort contributes, how the pipeline is fit, and where leakage
controls sit. It is intentionally aggregate-level; no subject-level clinical
data are redistributed.

## 1. Role-separated cohorts

| Cohort | n | Purpose |
|---|---:|---|
| **MetaCardis** | 1087 (complete-case 536) | reproduction and natural informative missingness |
| **HMP2 / IBD** | 131 (complete-block 82) | development/threshold cohort; negative five-seed result |
| **AVAIL cohort** | 150 (147 with base predictions) | end-to-end software use; no new biology |
| **UCLA CNP (OpenNeuro ds000030)** | 272 (complete-case 258) | boundary test; natural but modest missingness |
| **ADNI** | 2419 (complete-case 798) | external structural validation; clinical, MRI, PET and CSF |

### MetaCardis
- Role: anchor cohort; seven modalities.
- `n=1087`, complete-case `n=536`.
- Missingness is natural and informative and is retained as availability flags.
- The complete-case arm is a separately trained model on the complete subjects.
- Source/access: MetaCardis consortium data; access conditions apply. The
  repository does not redistribute raw subject data.

### HMP2 / IBD
- Role: development/threshold cohort with a negative five-seed result; 3-class CD/UC/non-IBD. It is not an independent external replication.
- `n=131`; complete-block `n=82`; three modality blocks.
- The all-available and separately trained complete-block arms are kept
  distinct. This is not a new biological claim.
- Source/access: HMP2/IBD Multi'omics Database; derived aggregate tables only.

### UCLA CNP (OpenNeuro ds000030)
- Role: boundary test with natural but modest missingness; not independent
  validation.
- Source: OpenNeuro ds000030 / UCLA Consortium for Neuropsychiatric Phenomics;
  citation Poldrack et al., Sci Data 2016;3:160110.
- 272 participants: 130 controls, 50 schizophrenia, 49 bipolar disorder and
  43 ADHD.
- Modalities: T1w (265), DWI (262) and resting-state fMRI (268); 258 complete
  cases. The resting-state block did not separate the four classes.
- The four-class fixed-posterior RWAF versus SimpleMean difference is positive but exploratory;
  its paired bootstrap interval crosses zero. A true nested refit sensitivity favored
  SimpleMean by 0.0022 (0.6141 versus 0.6119).

### ADNI (external structural validation)
- Role: external structural validation, not a biological replication of the
  AVAIL gut-brain axis.
- Baseline ADNIMERGE rows: `n=2419`; 542 controls, 1466 MCI and 411 AD.
- Five blocks: clinical (age, sex, education, APOE4), MRI volumetrics,
  FDG-PET, amyloid PET (AV45) and CSF (A-beta, tau, p-tau).
- Block availability: clinical 100%, MRI 96.4%, FDG 62.5%, amyloid 46.8%,
  CSF 50.2%; complete-case 798.
- The advisor selected SimpleMean because D=0.049. SimpleMean 0.7106 versus
  RWAF 0.7110 (tie). This validates the low-dispersion branch only.
- Access: ADNI data-use agreement; no participant-level data are redistributed.

### AVAIL cohort
- Role: companion application/regression check; biological interpretation
  is outside this software documentation.
- `n=150`; 147 have base predictions and three coverage rows lack a base
  prediction. Both the 147-row and 150-row summaries are reported separately.
- Five modules: fMRI ROI connectivity, stool 16S, stool shotgun, saliva 16S,
  saliva shotgun. Complete-case `n=50`.
- Source/access: de-identified in-house cohort; raw data are not redistributed.
  Only aggregate results and derived feature tables are included.

## 2. Method summary

### 2.1 Notation and availability
For subject `i` and modality `m`, let `a_im in {0,1}` indicate whether modality
`m` is available. The model never fabricates a missing measurement. A subject
with no modality is excluded from the public pipeline and reported separately;
the five-cohort audit also reports the 147-row base-prediction and 150-row
coverage summaries separately.

### 2.2 Stage 1: per-modality base learners
- The package default is one Random Forest (300 trees) per modality with
  leave-one-out (LOO) predictions, trained only on subjects with that modality.
- The reported five-cohort audit used cohort-specific base learners: LOO
  random forest (300 trees) for AVAIL and HMP2, five-fold random forest (200
  trees) for MetaCardis, five-fold L2 logistic regression for CNP, and
  histogram gradient boosting for ADNI (manuscript Table S27).
- All preprocessing is fitted inside each training fold:
  - microbiome layers: log-center/CLR-style transform, then RF-importance
    top-100 features;
  - imaging/other layers: variance top-50, MinMax scaling, ANOVA F-test with
    Benjamini-Hochberg FDR, then RF-importance top-15;
  - optional confounder residualization for age/sex/education when requested;
  - standardization fitted on the training fold only.
- The held-out subject never contributes to feature selection, scaling,
  residualization, or model fitting.

### 2.3 Stage 2: availability-aware fusion
- For each subject and modality the meta-feature vector stores the `K`
  predicted class probabilities and one availability flag:
  `[p_i1..p_iK, a_i1, ..., p_iM1..p_iMK, a_iM]`.
- The current five-cohort benchmark compares the advisor, SimpleMean, Router, RWAF,
  availability flags with logistic regression, XGBoost, Random Forest, MLP
  and a ModDrop-style XGBoost.
- The package also retains a broader 11-model suite for compatibility; it is
  not the primary comparison in the current audit.
- Meta-level evaluation is LOO; `WSimpleMean` learns modality weights only on
  the training fold.
- GNN is a small graph neural network over modality nodes; it is not a
  pretrained foundation model. TabPFN/TabICL are tabular foundation-style
  learners; Transformer is trained from scratch in this implementation.

### 2.4 Validation and leakage controls
- LOO base predictions and LOO meta predictions.
- Fold-internal feature selection, imputation, scaling and weighting.
- Label-permutation tests on fixed out-of-fold predictions; observed AUC is
  compared with the permutation null. Base learners are not refitted in this check.
- A separate 100-permutation pipeline-level check for AVAIL refitted the full
  nested base-learner and fusion pipeline (seed 42) and gave empirical p = 0.0099
  for both SimpleMean and RWAF.
- A beta-grid sensitivity for AVAIL and CNP extended beta to 50 and 100 and did
  not improve fold-mean AUC; the primary grid was retained.
- Complete-case comparators are separately trained where reported.
- Binary imaging audit: repeated stratified nested CV (5-fold outer, 3-fold
  inner), age/sex residualization inside each outer training fold, and 100
  label permutations.
- No test-subject information is used to choose features, hyperparameters,
  calibration, or thresholds. The repeated five-seed fusion analysis holds base
  predictions fixed, so there is an indirect cross-fold dependency; the CNP
  true nested refit sensitivity is reported in manuscript Table S28.

### 2.5 Biomarker layer
- Fold-internal feature screening supports the specialists (variance,
  ANOVA-FDR, RF importance).
- After out-of-fold predictions are fixed, a biomarker panel reports SHAP top-k
  (or random-forest importance when SHAP is unavailable) and class-pair
  differential abundance with Mann-Whitney tests and BH-FDR.
- Biomarker ranking is reported alongside the decision, not used to tune the
  decision rule or the reported test metrics.

### 2.6 Factorial designs
- 2x2x2: imputation {none, mean} x availability {none, binary} x fusion
  {SimpleMean, ElasticNetLR}; 3 seeds, 5-fold CV.
- 4x4x4: imputation {none, mean, KNN, MICE} x availability {none, binary,
  count, binary_count} x fusion {SimpleMean, ElasticNetLR, XGBoost,
  RandomForest}; 2-3 seeds, 5-fold CV.
- 8x8x8: 4x4x4 plus median/MissForest/SoftImpute/log-mean, pattern/full
  availability, and ExtraTrees/HistGB/MLP/KNN fusion levels; 2 seeds, 5-fold CV.
- Values are descriptive design-level macro-AUCs. A significant factor effect
  means the factor matters in that cohort, not that it generalises.
- Current completion status is tracked in `02_MAKALE2/supplement/TableS24_factorial_grid.md`.

### 2.7 Metrics and uncertainty
- Primary: macro one-vs-rest AUC.
- Secondary in the reported audit: macro Brier score and selected per-class AUC.
  The package toolkit can also produce calibration, conformal coverage and
  decision curves, but calibration curves and decision-curve analysis were not
  performed in the five-cohort audit and are not used for clinical-utility claims.
- Binary application contrasts: HC vs PDD and PDD vs rest.
- Confidence intervals use subject bootstrap resampling; paired comparisons
  resample common subjects. Factorial ANOVAs are descriptive and are not
  population-inference claims.

## 3. Reproducibility
- Package: `avail-omics` (PyPI 1.10.1).
- Commands: `avail-omics run-generic`, `avail-omics figures`,
  `avail-omics compare`, `avail-omics report`, `avail-omics fusion-advise`.
- Source result folders are named in the tables. Random seed defaults are 42;
  RF = 300 trees; LOO and fold counts are reported beside each analysis.
- All figures are generated from checked-in source tables and deterministic
  scripts under `02_MAKALE2/figur_scriptleri/`.

## 4. Limitations
- CNP has only 14 participants with partial coverage; it is a boundary
  test, not a strong missingness cohort. A pattern-only availability baseline
  reached 0.497 in CNP, 0.542 in AVAIL, 0.529 in HMP2 and 0.727 in MetaCardis.
- The CNP fixed-posterior gain is small and its paired bootstrap interval crosses zero. A true nested refit sensitivity favored SimpleMean by 0.0022 (0.6141 versus 0.6119). The AVAIL true nested refit preserved the direction with a smaller gain: SimpleMean 0.6810 versus RWAF 0.6887 (+0.0077, 95% fold interval -0.0017 to +0.0170).
- AVAIL cohort results are an application/regression check, not external
  validation.
- HMP2/IBD is a method-validation cohort, not a new biological claim.
- Factor effects are cohort-specific and should not be read as universal
  architecture recommendations.
