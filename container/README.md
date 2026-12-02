# AVAIL OCI image

This directory defines an OCI-compatible image for the `avail-omics` command
line. The image is **not** a clinical device and does not contain patient data.

## Build

Requires Docker/Buildx with a running daemon:

```bash
cd /path/to/avail-cloud-runner
docker buildx build \
  --build-arg AVAIL_VERSION=1.9.5 \
  --build-arg VCS_REF="$(git rev-parse --short HEAD)" \
  --build-arg BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  -f container/Dockerfile -t avail-omics:1.9.5 \
  --output type=docker .
```

Build an OCI image archive instead of loading it:

```bash
docker buildx build \
  --build-arg AVAIL_VERSION=1.9.5 \
  -f container/Dockerfile -t avail-omics:1.9.5 \
  --output type=oci,dest=avail-omics-1.9.5.oci.tar .
```

## Run

```bash
docker run --rm avail-omics:1.9.5 --help
docker run --rm -v "$PWD/mydata:/work/mydata:ro" \
  -v "$PWD/results:/results" avail-omics:1.9.5 \
  run-generic --data-root /work/mydata --out /results
```

The image runs as UID/GID **10001**, not root. Mount data read-only when
possible.

## What this image is
- CLI/analysis image: `run-generic`, `figures`, `compare`, `plot`, `report`,
  `chat`, `export-r`.
- No web server, no uploads, no LLM key baked in.
- The web platform has its own `render/Dockerfile`; do not use this image as a
  public web endpoint.

## Verification
See [TEST_PLAN.md](TEST_PLAN.md). The local workflow template
`.github/workflows/oci-image.yml` is included in the package but is not yet
enabled on GitHub for this release (the push token lacks `workflow` scope);
build with the commands above or run the included smoke test.

## Deep image

`container/Dockerfile.deep` contains PyTorch/TabNet/TabPFN/TabICL and is
much larger (~3.3 GB OCI archive). See `container/DEEP_IMAGE.md` and
`container/TEST_REPORT_DEEP.md`. TabPFN was tested with the supplied runtime
token; the token is not baked into the image and must be supplied for new runs.

## Hardened optional images

`Dockerfile.core.trixie` and `Dockerfile.deep.hardened` build the optional
Debian trixie variants. They have 0 Critical findings but still have High
base-image findings. See `TEST_REPORT_HARDENED.md`,
`TEST_REPORT_DEEP_HARDENED.md` and `HARDENED_TRIVY_SUMMARY.md`. These are
separate optional artifacts, not the main release images.
