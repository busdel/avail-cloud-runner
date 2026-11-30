# Deep OCI image test report

Date: 2026-11-30
Image: `avail-omics-deep:1.9.5`
Image ID: `sha256:834eb82de6edc960813aa8c914779f8aac7a1dd772056dcf8673260547af29af`
OCI archive: `avail-omics-deep-1.9.5.oci.tar`
OCI archive SHA-256: `3e51af498a113e75f76f0163e5cb344bb18b7e38a7253f4c04cf2eadae3e4e37`
OCI manifest: `sha256:baf2ef9fa93245ba23ded8259dc44b83fe36dd893db9e728ad0e06a02be012ff`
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
| End-to-end synthetic `run-generic` | PASS, 30 samples, 30 LOO folds, all 11 meta-learners |
| Output tables | PASS |
| Figure exports | PASS, 6 of 7 figures; `fig6` skipped because the synthetic biomarker table was empty |
| Secrets/patient data | none baked into image |

## End-to-end model coverage

All 11 meta-learners executed:

`SimpleMean`, `WSimpleMean`, `ElasticNetLR`, `MLP`, `MoE`, `GNN`,
`Transformer`, `XGBoost`, `TabNet`, `TabPFN`, `TabICL`.

TabICL downloaded its checkpoint from Hugging Face during the test and completed.
TabPFN hit `TabPFNLicenseError` because the one-time licence acceptance/token
was not supplied in the container; the pipeline logged the warning and fell
back for that model. TabPFN is therefore **present and importable but not
independently validated end-to-end** in this run.

## Runtime caveats

- TabPFN requires the user's one-time licence acceptance and `TABPFN_TOKEN`
  at runtime. The token is **not** baked into the image.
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
