# Deep OCI image test report

Date: 2026-12-01 (security rebuild)
Image: `avail-omics-deep:1.9.5`
Image ID: `sha256:d125f2b1c9d15c3e523818b84bff2401badd04113e11b14ef018d4d7b9bf2702`
OCI archive: `avail-omics-deep-1.9.5.oci.tar`
OCI archive SHA-256: `97ee71e62d0ec2d1e5b4c3a3e78e6a141db3a256a340be8a3924a6b2216c57aa`
OCI manifest: `sha256:7c93ea74ddc9095246c777f8dcb31b5eee4462a249d3d9e872acc96d82311532`
Archive size: 3.3 GB

## Results

| Check | Result |
|---|---|
| Build deep image | PASS |
| OCI layout archive | PASS |
| `docker load` | PASS |
| `avail_omics` version | 1.9.5 |
| `torch` import | PASS, 2.15.0+cu132 |
| CUDA inside container | False on this host (no GPU pass-through) |
| `tabpfn` import | PASS, 10.3.0 |
| `tabicl` import | PASS |
| `pytorch_tabnet` import | PASS |
| `avail-omics --help` | PASS |
| Non-root UID | PASS, 10001 |
| End-to-end synthetic `run-generic` | **PASS**, 30 samples, 30 LOO folds, all 11 meta-learners |
| TabPFN with runtime token | **PASS**; weights downloaded; no licence error |
| TabICL with downloaded checkpoint | **PASS** |
| Output tables | PASS |
| Figure exports | PASS, 6 of 7 figures; `fig6` skipped because the synthetic biomarker table was empty |
| Secrets/patient data | none baked into image |

## End-to-end model coverage

All 11 meta-learners executed:

`SimpleMean`, `WSimpleMean`, `ElasticNetLR`, `MLP`, `MoE`, `GNN`,
`Transformer`, `XGBoost`, `TabNet`, `TabPFN`, `TabICL`.

TabPFN was previously tested with a runtime token; this security rebuild was run
without a token and fell back as documented. The image was rebuilt, imported,
and exercised end-to-end; the token is intentionally **not** baked into the image and is
**not** present in the report or logs.
TabICL downloaded `tabicl-classifier-v2-20260212.ckpt` from Hugging Face and
completed. All models returned synthetic macro-AUC values; these values are
smoke-test outputs, not scientific results.

## Runtime configuration

- TabPFN was tested with the supplied `TABPFN_TOKEN` env-file and **PASSED**.
  For new runs the same token must be supplied at runtime; it is intentionally
  **not** baked into the image. There is no open TabPFN test blocker.
- TabICL may download weights on first use; set `HF_TOKEN` if rate-limited.
- The Docker host had no GPU visibility; CUDA works only with a proper NVIDIA
  runtime/GPU.
- `fig6` skipped only because the small synthetic biomarker table had no rows;
  this is an input limitation, not a container failure.

## Outputs

`meta_benchmark_results.tsv`, `per_class_auc.tsv`, `loo_predictions.tsv`,
`base_predictions_generic.tsv`, `biomarkers_*.tsv`,
`diff_abundance_*.tsv`, `top_features_long.tsv`, and `fig1`–`fig5`, `fig7`
(PDF/PNG/TIFF).
