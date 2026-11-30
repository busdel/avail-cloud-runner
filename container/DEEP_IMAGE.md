# AVAIL deep OCI image

`container/Dockerfile.deep` builds the full **11-model** image, including
PyTorch, TabNet, TabPFN and TabICL. It is much larger than the core image.

## Build

```bash
docker build -f container/Dockerfile.deep \
  --build-arg AVAIL_VERSION=1.9.5 \
  -t avail-omics-deep:1.9.5 .
```

OCI archive:

```bash
docker buildx build --builder default \
  --build-arg AVAIL_VERSION=1.9.5 \
  -f container/Dockerfile.deep -t avail-omics-deep:1.9.5 \
  --output type=oci,dest=avail-omics-deep-1.9.5.oci.tar .
```

## Runtime notes

- The image runs as UID/GID **10001**.
- TabPFN still requires the user's one-time license acceptance and
  `TABPFN_TOKEN` at runtime; the key is never baked into the image.
- TabICL weights may download on first use; set `HF_TOKEN` if rate-limited.
- No patient data or API keys are included.

## Test

```bash
docker run --rm --entrypoint python avail-omics-deep:1.9.5 - <<'PY'
import avail_omics, torch, tabpfn, tabicl, pytorch_tabnet
print("avail", avail_omics.__version__, "cuda", torch.cuda.is_available())
PY
docker run --rm avail-omics-deep:1.9.5 --help >/dev/null
```
