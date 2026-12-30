<p align="center">
  <img src="logo.png" width="140" alt="AVAIL-AI logo">
</p>

<h1 align="center">AVAIL-AI</h1>
<p align="center"><b>Availability-aware fusion with a reliability-dispersion advisor</b><br>
Every subject with at least one modality contributes to the model &mdash; no complete-case discard; all-missing subjects are explicitly reported.</p>

<p align="center"><b>Authors:</b> Busranur Delice &middot; Ahmet Kaplan <i>(corresponding)</i> &middot; Suleyman Yildirim <i>(corresponding)</i></p>
<p align="center"><a href="https://busdel.github.io/avail-cloud-runner/"><b>Research platform</b></a> &middot; <a href="https://busdel.github.io/avail-cloud-runner/demo/"><b>Public demo</b></a> &middot; <a href="https://pypi.org/project/avail-omics/"><b>PyPI package</b></a></p>

<p align="center">
  <a href="https://pypi.org/project/avail-omics/"><img src="https://img.shields.io/pypi/v/avail-omics?color=0e7490" alt="PyPI"></a>
  <a href="https://pypi.org/project/avail-omics/"><img src="https://img.shields.io/pypi/pyversions/avail-omics" alt="Python"></a>
  <a href="https://github.com/busdel/avail-cloud-runner/blob/main/LICENSE"><img src="https://img.shields.io/github/license/busdel/avail-cloud-runner" alt="MIT license"></a>
  <a href="https://github.com/busdel/avail-cloud-runner/releases"><img src="https://img.shields.io/github/v/release/busdel/avail-cloud-runner" alt="Latest release"></a>
  <a href="https://pypi.org/project/avail-omics/"><img src="https://img.shields.io/pypi/dm/avail-omics" alt="Downloads"></a>
</p>

<p align="center">
</p>

---

## At a glance

| | |
|---|---|
| Current package | **avail-omics 1.10.3** in this repository; PyPI currently 1.10.2 until upload |
| Python | >=3.9 |
| Public demo | static preview + fixed de-identified CPU demo; no login/upload |
| Docs | [datasets/methods](docs/DATASETS_AND_METHODS.md), [package interface](docs/PACKAGE_INTERFACE.md), [web app](docs/WEBAPP.md) |
| Citation | [CITATION.cff](CITATION.cff) |

## What is AVAIL-AI?

A framework for multimodal clinical cohorts with **missing modalities**. The central object is a deterministic **reliability-dispersion advisor** that chooses between equal weighting and reliability-weighted fusion. RWAF is a shrinkage family, not a universal winner. Built for the oral&ndash;gut&ndash;brain axis in Parkinson's cognitive trajectory (HC vs MCI vs PDD), and generalizable to **any tabular omics layers**, with genuine missingness handled as data instead of discarded or fabricated.

### Pipeline

1. **Base learners** &mdash; one Random Forest per modality, leak-free leave-one-out (LOO)
2. **Meta-features** &mdash; `[p_1..p_K, flag_1..flag_K]` per subject (probabilities + availability flags)
3. **Advisor and fusion audit** &mdash; reliability dispersion is reported as an audit indicator; `fusion-run --fold-internal` computes reliability and rule selection inside each outer training fold;
   SimpleMean, Router, RWAF, availability flags + logistic regression, XGBoost, Random Forest,
   MLP and ModDrop are compared on identical folds
4. **Missingness benchmark** &mdash; complete-case, zero-fill, mean, median, KNN, MICE,
   feature-level imputation and MCAR/MAR/MNAR simulations
5. **Biomarker discovery** &mdash; SHAP importance + differential abundance (Mann&ndash;Whitney, BH-FDR)
6. **AI advisor** &mdash; model decision, biomarker plausibility with **real PubMed citations**
   (free NCBI E-utilities, no API key), structured interpretation
7. **Publication figures** &mdash; PDF plus 600 dpi PNG/TIFF

### Why it is different

- **Missingness is data, not noise** &mdash; availability flags enter the
  representation; sparse subjects are kept, never imputed away or dropped.
  Subjects with no modality at all are excluded by the public pipeline and
  reported. In the reported four-cohort audit, AVAIL has 147 participants with
  base predictions and three coverage rows without a base prediction; both are
  reported separately.
- **Fold-internal and explicitly bounded** &mdash; fold-internal preprocessing,
  meta-level leave-one-out, and permutation nulls at chance. The repeated
  five-seed fusion analysis holds out-of-fold base predictions fixed; a true
  nested refit sensitivity is reported for CNP in manuscript Table S28.
- **Advisor-first, not leaderboard-first** &mdash; the question is when to use equal weighting
  and when to use reliability weighting. RWAF is one option in a shrinkage family, not a
  universal winner. The benchmark is quantified against fusion, imputation, supervised
  baselines and missingness simulations.
- **Role-separated public evidence** &mdash; **MetaCardis** (n=1087;
  reproduction + coverage), **AVAIL cohort** (n=150; application check),
  **HMP2 / IBD** (n=131; development/threshold cohort with a negative five-seed result),
  **UCLA CNP (OpenNeuro ds000030)** (n=272; boundary test).
- **Group-aware readouts** &mdash; every run reports HC / MCI / PDD breakdowns:
  coverage by group, per-class one-vs-rest AUC, and group profiles of the top
  differential features (with individual subjects shown).
- **Yours to run** &mdash; local runner, self-hosted, Docker/Colab, or your own
  server. Raw data is never sent to AI providers or used for model training;
  user jobs run on the compute you choose. The local-runner
  bundle can also act as a worker (`python run_me.py --serve`) so the web page
  dispatches jobs straight to your machine, no pip install needed.

## Current evidence snapshot (four-cohort benchmark, 2026-12)

The central result is advisor selection, not a winning fusion rule. D is
reliability dispersion; the advisor threshold is 0.10. See
[docs/DATASETS_AND_METHODS.md](docs/DATASETS_AND_METHODS.md) for definitions.

| Cohort | D | Advisor | SimpleMean | RWAF | Reading |
|---|---:|---|---:|---:|---|
| AVAIL | 0.200 | RWAF | 0.6785 | 0.7241 | gain; advisor selects RWAF |
| MetaCardis | 0.261 | RWAF | 0.9370 | 0.9656 | gain; advisor selects RWAF |
| HMP2 | 0.038 | SimpleMean | 0.6592 | 0.6519 | RWAF not stable; advisor avoids it |
| CNP | 0.044 | SimpleMean | 0.6131 | 0.6274 | fixed-posterior exploratory; interval crosses zero |

A 100-permutation pipeline-level check in AVAIL refitted the full nested pipeline and gave empirical p = 0.0099 for both SimpleMean and RWAF. The fixed-posterior advisor regret is 0.000 in AVAIL, MetaCardis and HMP2,
0.0143 in CNP. The four-cohort mean is 0.0036; CNP is the only post-threshold cohort. In a true nested refit sensitivity in CNP,
SimpleMean was 0.6141 versus RWAF 0.6119, which supports the advisor's
SimpleMean selection there. In AVAIL, the true nested refit preserved the
direction but reduced the gain: SimpleMean 0.6810 versus RWAF 0.6887
(+0.0077, 95% fold interval -0.0017 to +0.0170). No independent external cohort is available, and the high-dispersion branch still lacks external validation.

The take-home message is **regime selection, coverage and honest reporting**,
not a state-of-the-art 3-class leaderboard. The software and reproducible
evaluation protocol are the contribution.

### Limitations

- CNP has only 14 participants with partial coverage; it is a boundary
  test, not a second strongly incomplete cohort.
- No independent external cohort is included; CNP is a post-threshold boundary test only.
- The CNP gain is small and its fixed-posterior paired bootstrap interval crosses zero. A true nested refit sensitivity in CNP favored SimpleMean by 0.0022 (0.6141 versus 0.6119).
- The AVAIL cohort is an application/regression check, not external validation.
- The HMP2 direction was not stable across repeated splits; SimpleMean remains
  the safer default there.

## Validation suite and coverage audit

The reference evaluation uses role-separated evidence rather than a leaderboard:

| Cohort | n | What it tests |
|---|---:|---|
| **MetaCardis** | 1087 (CC 536) | natural, informative missingness |
| **AVAIL cohort** | 150 | end-to-end software use; no new biology |
| **HMP2 / IBD** | 131 (CC 82) | development/threshold cohort; negative five-seed result |
| **UCLA CNP (ds000030)** | 272 (CC 258) | boundary test; natural but modest missingness |

The software provides `fusion-run --fold-internal` for outer-fold-internal reliability and rule selection. The **ds004856 coverage audit** is intentionally not a performance result.
Its processed OpenNeuro tables contain 295 amyloid-labeled subjects, but the
complete-case intersection (MRI + tau + cognition) has **60 subjects and zero
amyloid-positive subjects**; all 73 MRI-absent subjects are positive and the
60 tau-available subjects are negative. A single availability indicator
reaches AUC 0.82, so complete-case and all-subject AUCs are not interpretable
as biological estimates. The cohort is retained only to show that
complete-case analysis can be structurally non-estimable; it is not used to
claim diagnostic accuracy.



The companion AVAIL cohort (n=150) is an application/regression check:
biological interpretation belongs to the application-specific analysis; this repository
uses the same verified cohort to exercise the command line, figures, report
and R export end to end.

## Cloud runner demo

The original cloud-runner landing is preserved as a static demo at
[cloud-runner/](cloud-runner/); it links to the public demo, package and deployment documentation.

## Public demo

A fixed, de-identified CPU demo is available at [demo/](demo/). It accepts no
account and no uploads; user data stays in the package, local runner,
Docker/Colab or a user-owned worker. Screenshots and the privacy model are in
[docs/WEBAPP.md](docs/WEBAPP.md).

## Install the Python package

**PyPI: [avail-omics](https://pypi.org/project/avail-omics/)** (latest: **v1.10.2**, MIT, Python **>=3.9**) &mdash; `pip install avail-omics`

**Colab:** [open the AVAIL-omics notebook](https://colab.research.google.com/github/busdel/avail-cloud-runner/blob/main/examples/AVAIL_Colab.ipynb) to run the CNP excerpt and the fusion advisor without a local install.

**Release status:** PyPI currently serves **1.10.2**; this repository contains the **1.10.3** update (fold-internal fusion path and inner-CV fix). Earlier `1.0.x`–`1.9.2` releases are yanked; `1.9.3`, `1.9.4` and `1.9.5` remain available as prior stable releases.


```bash
pip install avail-omics            # core (CPU is fine)
pip install "avail-omics[deep]"    # + torch, TabNet, TabPFN, TabICL

avail-omics run-generic --data-root mydata --out results
avail-omics robustness  --data-root mydata --out results   # leak-free permutation
avail-omics sensitivity --data-root mydata --out results   # modality ablation
avail-omics figures     --out results
avail-omics report      --out results   # AI advisor report (own LLM key)
avail-omics chat        --out results   # results-grounded Dr. AVAIL agent
avail-omics fusion-advise --base base.tsv --labels labels.tsv --out advisor
avail-omics fusion-run  --base base.tsv --labels labels.tsv --out fusion  # add --inner-cv to tune beta/epsilon
avail-omics fusion-run  --base base.tsv --labels labels.tsv --out fusion_oof --fold-internal  # outer-fold-internal reliability
avail-omics plot --out results --data-root mydata \
    --type network,roc,availability,umap,volcano,forest   # soft-palette figures
```

Generic data layout (any omics layers):

```
mydata/
  metadata.tsv        # SampleID + Group (+ optional Age, Education, Sex)
  features/
    brain.tsv         # rows = samples, first column = SampleID, rest = features
    stool16S.tsv
  compositional.txt   # optional: one modality name per line (log/CLR layers)
```

Outputs: `meta_benchmark_results.tsv`, `per_class_auc.tsv`, `loo_predictions.tsv`,
`biomarkers_top20_per_modality.tsv`, `diff_abundance_*.tsv`, publication figures,
and the AI advisor report (with PubMed literature).

## OCI images and security posture

Prebuilt OCI archives are currently published with the
[v1.9.5 release](https://github.com/busdel/avail-cloud-runner/releases/tag/v1.9.5).
PyPI currently serves 1.10.2; the repository contains 1.10.3. OCI archives will be rebuilt for the next image release.

- **Core**: `avail-omics-1.9.5.oci.tar`
- **Deep**: `avail-omics-deep-1.9.5.oci.tar` (split into three release parts)
- **Hardened optional**: trixie-based core/deep variants with **0 Critical**;
  53/54 High base-image findings remain and are documented. These are in the
  separate hardened delivery package, not in the main release assets.

The main images are **research-grade**, non-root, CLI-only artifacts. They are
not hardened internet-facing services and do not contain patient data or API
keys. Python dependencies have no known vulnerabilities in the audit. High
findings are Debian base-image packages, mostly without a fixed version; no
Trivy ignore file is used. The internal audit and external pentest scope are
included in the release/package documentation; an independent test has not
yet been performed. See [container/README.md](container/README.md).

## Library interface

The same package is both a CLI and a Python library. Full interface reference:
[docs/PACKAGE_INTERFACE.md](docs/PACKAGE_INTERFACE.md).

```python
from avail_omics.generic import run_generic_pipeline
from avail_omics import viz

run_generic_pipeline("mydata", "results", classes=["HC", "MCI", "PDD"])
viz.plot_roc_calibration("results")
viz.plot_availability("mydata")
```

Standard output includes benchmark tables, per-class AUC, LOO predictions,
biomarkers/differential abundance, and `fig1`–`fig9` as PDF/PNG/TIFF.

## Visualization toolkit (v1.10.3)

Soft-palette, publication-ready figures from the package:

The package API exposes
`network`, `roc`, `availability`, `umap`, `volcano`, `forest`, and module-aware
network figures; the application-specific examples are kept outside the wheel.

```bash
avail-omics plot --out results --data-root mydata \
  --type network,roc,availability,umap,volcano,forest

# module-aware network, SparCC-like correlations, cross-module edges
avail-omics plot --out results --data-root mydata --modality taxa \
  --type network_modules --method sparcc --combined --taxonomy taxonomy.tsv
```

Figures use the CPAL palette and a publication-style preset (Arial,
7–8 pt, 600 dpi PDF/PNG/TIFF, panel letters). For dense networks, use the
clean `module_panels` (selected-module networks + cross-module heatmap) or
`module_summary` (module sizes, cross-module heatmap, strongest pairs)
instead of a hairball; `--method sparcc|spearman|pearson` selects the
correlation.

Also included: UMAP/PCA, volcano and forest plots. Correlations: `sparcc`
(CLR approximation), `spearman` or `pearson`. Full gallery:

**Module-aware network** — automatic community detection, per-module panels
or `--combined` single view with cross-module edges, hub highlighting,
taxonomy colouring and a `cross_module_edges.tsv` export.

## R interoperability

```bash
avail-omics export-r --out results --data-root mydata \
  --dest r_export --taxonomy taxonomy.tsv
```

Writes phyloseq-ready `otu_table.tsv`, `sample_data.tsv`, `tax_table.tsv`,
`feature_table.tsv`, result/network tables and an R guide covering
**phyloseq**, **vegan**, **igraph**, **SpiecEasi**, **NetCoMi** and
**mixOmics/PMA**. No R packages are bundled. Full guide:
[docs/R_INTEROP.md](docs/R_INTEROP.md).

## Research platform and own-data analysis

- **Research platform:** https://busdel.github.io/avail-cloud-runner/ &mdash; static introduction; **no uploads, no public compute**.
- **Canonical project page:** https://busdel.github.io/avail-cloud-runner/
- **Own data:** install the package, use the local runner, Docker, Colab or your
  own worker. See [BYO_COMPUTE.md](BYO_COMPUTE.md) (four deployment tiers),
  [DATA_SECURITY.md](DATA_SECURITY.md) and [WORKER.md](WORKER.md).

Imaging is first-class: raw rs-fMRI and T1 volumes are processed end-to-end
(Schaefer-100 connectivity + optional radiomics) on **your** machine &mdash; see
[IMAGING_ADAPTER.md](IMAGING_ADAPTER.md).

## LLM advisor

Optional AI automation (model selection, biomarker literature synthesis, results
interpretation). Any OpenAI-compatible endpoint works. Supported defaults are
Gemini 3.6 Flash, DeepSeek Chat, OpenAI GPT-4o mini, Groq GPT-OSS-120B,
OpenRouter Nemotron 3 Super 120B and **local Gemma 3 4B through Ollama**. The
local Gemma path needs no API key and keeps the explanation on the user machine.
The package-level chat agent refuses clinical-advice requests before any model
call.

```bash
avail-omics set-key            # saves to ~/.config/avail/llm_key (0600)
avail-omics report --out results   # llm_advisor.json + llm_advisor_report.md
avail-omics chat --out results     # results-grounded Dr. AVAIL agent
avail-omics figures --out results
avail-omics advise  --out results
```

Local Gemma:

```bash
ollama pull gemma3:4b
ollama serve
export AVAIL_LLM_PROVIDER=gemma
export AVAIL_LLM_MODEL=gemma3:4b
avail-omics chat --out results
```

If the web app shows `AI unavailable: No LLM API key found`, the core
pipeline is still working; only the optional AI layer is disabled. Set a
provider key, or run the web app on the same machine as Ollama with
`AVAIL_LLM_PROVIDER=gemma`. A cloud-hosted web app cannot reach a laptop's
`127.0.0.1:11434`; use a hosted key or a reachable Ollama endpoint there.

## Documentation

| File | What it covers |
|---|---|
| [DEPLOY.md](DEPLOY.md) | One-command deployment of the web platform |
| [BYO_COMPUTE.md](BYO_COMPUTE.md) | The four bring-your-own-compute tiers & security model |
| [WORKER.md](WORKER.md) | Attach your own server as a compute worker |
| [IMAGING_ADAPTER.md](IMAGING_ADAPTER.md) | Raw rs-fMRI / T1 processing protocol |
| [DATA_SECURITY.md](DATA_SECURITY.md) | Outbound-call inventory, offline mode |
| [CHANGELOG.md](CHANGELOG.md) | Release history |
| [docs/DATASETS_AND_METHODS.md](docs/DATASETS_AND_METHODS.md) | Cohort cards, leakage controls, models, factorial designs, limitations |
| [docs/WEBAPP.md](docs/WEBAPP.md) | Web app tour, privacy model, screenshots |
| [docs/PACKAGE_INTERFACE.md](docs/PACKAGE_INTERFACE.md) | CLI, Python API, output contract, figure exports |
| [container/README.md](container/README.md) | OCI image build, smoke test and test plan |

## Data & tools

External datasets and methods used by the platform and the demo:

- **OpenNeuro ds000030** — Poldrack RA et al., *A phenome-wide examination of
  neural and cognitive function* (CC0) — [DOI 10.1038/sdata.2016.110](https://doi.org/10.1038/sdata.2016.110)
- **Schaefer atlas** — [DOI 10.1093/cercor/bhx179](https://doi.org/10.1093/cercor/bhx179)
- **Nilearn** — [DOI 10.3389/fninf.2014.00014](https://doi.org/10.3389/fninf.2014.00014) ·
  **AFNI** — [DOI 10.1006/cbmr.1996.0014](https://doi.org/10.1006/cbmr.1996.0014) ·
  **PyRadiomics** — [DOI 10.1158/0008-5472.CAN-17-0339](https://doi.org/10.1158/0008-5472.CAN-17-0339)
- **scikit-learn** — [JMLR 2011](https://jmlr.org/papers/v12/pedregosa11a.html) ·
  **SHAP** — [arXiv:1705.07874](https://arxiv.org/abs/1705.07874) ·
  **PubMed E-utilities** — [NCBI documentation](https://www.ncbi.nlm.nih.gov/books/NBK25499/)

## Repository layout

```
avail_ai/avail_ai/      # the avail-omics Python package
run_generic.py          # generic multi-omics pipeline entry point
BYO_COMPUTE.md          # bring-your-own-compute tiers & security guide
.github/workflows/run.yml   # free-cloud compute backend (GitHub Actions)
```

## Citation

If you use AVAIL-AI in academic work, please cite it &mdash; machine-readable
metadata is in [CITATION.cff](CITATION.cff):

```bibtex
@software{delice2026avail,
  title   = {AVAIL Research Platform: availability-aware multimodal analytics for incomplete clinical cohorts},
  author  = {Delice, Busranur and Kaplan, Ahmet and Yildirim, Suleyman},
  version = {1.10.3},
  year    = {2026},
  url     = {https://busdel.github.io/avail-cloud-runner/}
}
```

Citation metadata will be updated when a DOI is assigned.

## Authors

- **Busranur Delice**
- **Ahmet Kaplan** — corresponding author
- **Suleyman Yildirim** — corresponding author

## License

MIT &mdash; see [LICENSE](LICENSE).
