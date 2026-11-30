# AVAIL OCI image test plan

Status: **PASS**. See [TEST_REPORT.md](TEST_REPORT.md) for the executed build and smoke tests.

## 1. Build gates

| Check | Expected |
|---|---|
| Buildx builds `container/Dockerfile` | exit 0 |
| Image labels | title, version, source, license, revision, created |
| Image user | UID 10001, non-root |
| `python -c "import avail_omics; print(avail_omics.__version__)"` | `1.9.5` |
| `avail-omics --help` | exit 0, commands listed |
| OCI archive | `type=oci` tar produced |

## 2. CLI smoke tests

```bash
docker run --rm --entrypoint python IMAGE -c "import avail_omics; print(avail_omics.__version__)"
docker run --rm IMAGE avail-omics --help
```

Expected: no traceback; version **1.9.5**.

## 3. End-to-end synthetic run

Use a small, synthetic AVAIL layout (metadata.tsv + features/*.tsv):

```bash
docker run --rm \
  -v "$PWD/testdata:/work/testdata:ro" \
  -v "$PWD/out:/results" \
  IMAGE avail-omics run-generic \
    --data-root /work/testdata --out /results
```

Check:
- `meta_benchmark_results.tsv` exists
- `per_class_auc.tsv` exists
- `loo_predictions.tsv` exists
- figure outputs exist when the run is large enough
- exit code 0

## 4. Compare/plot smoke tests

```bash
docker run --rm -v "$PWD/out:/results" IMAGE avail-omics figures --out /results
docker run --rm -v "$PWD/out:/results" IMAGE avail-omics compare \
  --entry test=/results --out /results/compare
```

## 5. Security checks

- Container runs as **10001**, not root.
- No secrets or API keys in image layers.
- No patient data in image.
- No upload/web server exposed by this image.
- Network access is only needed for optional LLM/PubMed features.

## 6. Reproducibility

Record:
- `container/Dockerfile` SHA-256
- image digest (`docker image inspect --format '{{.Id}}'`)
- OCI tar SHA-256
- package version and Python version
- exact command and output directory

```bash
docker image inspect avail-omics:1.9.5 --format '{{.Id}}'
sha256sum avail-omics-1.9.5.oci.tar
```

## 7. Pass criteria

All build gates and CLI smoke tests pass; synthetic run exits 0 and creates the
expected tables. Any missing optional model/dependency is reported, not hidden.
A failed OCI build is a release blocker for the container artifact.
