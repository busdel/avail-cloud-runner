# OCI image test report

Date: 2026-12-01 (security rebuild)
Image: `avail-omics:1.9.5`
Image ID: `sha256:642751c2f9f580d4de0e250537ce80e519e9deb1bd5eabfd2589dc865d9103ba`
OCI archive: `avail-omics-1.9.5.oci.tar`
OCI archive SHA-256: `15a6f4f624fa0a236ace9f14826d452f95e313f9b146fa657019ef31c3d3a5cd`
OCI manifest: `sha256:2e15bf6e7c142bd56ad79b2316b39d3880e472c44a3d1357f812636bca88df29`
Size: 656 MiB (686,934,016 bytes)
Docker: 29.1.3; Buildx: 0.39.1

## Results

| Check | Result |
|---|---|
| Build image | PASS |
| OCI layout archive | PASS (`oci-layout`, `index.json`, blobs) |
| Run as non-root | PASS (`uid=10001(avail)`) |
| Import `avail_omics` | PASS, version **1.9.5** |
| `avail-omics --help` | PASS |
| Synthetic `run-generic` | PASS |
| Output tables | PASS (`meta_benchmark_results.tsv`, `per_class_auc.tsv`, `loo_predictions.tsv`) |
| Figure exports | PASS (`fig1`–`fig7` PDF/PNG/TIFF where estimable) |
| Security | No secrets or patient data baked into image |

## Known limitation

The image installs the **core** package, not `[deep]`. PyTorch/TabNet/TabPFN/TabICL
optional models are therefore not bundled; the generic pipeline falls back or
skips them and reports this in the log. For the full deep zoo, build with:

```dockerfile
RUN python -m pip install --no-cache-dir "avail-omics[deep]==1.9.5"
```

This is documented rather than hidden. The web platform image is separate
(`render/Dockerfile`) and is not this CLI image.

## Reproduce

```bash
docker build -f container/Dockerfile -t avail-omics:1.9.5 .
docker run --rm --entrypoint id avail-omics:1.9.5
docker run --rm --entrypoint python avail-omics:1.9.5 -c 'import avail_omics; print(avail_omics.__version__)'
docker run --rm -v "$PWD/testdata:/work/data:ro" -v "$PWD/out:/results" \
  avail-omics:1.9.5 run-generic --data-root /work/data --out /results
```
