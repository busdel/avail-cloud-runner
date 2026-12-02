# Hardened core OCI test report

Date: 2026-12-02
Image: `avail-omics-core-trixie:1.9.5`
Base: `python:3.12-slim-trixie` (Debian 13), non-root UID 10001
Image ID: `sha256:f87a76204f060bd05deb678cea192ec3c8e708ad0f6249815dc9bad80f41a0b3`
OCI archive: `avail-omics-core-trixie-1.9.5.oci.tar`
OCI manifest: `sha256:677b1254016e55f6e5076d3181eba74ca5aecb26f4bee002af54b4b608507e37`
OCI SHA-256: `bfc76a041a2c6f79020ca5057e45df492d0160ec36ac8aa24197311853dd527f`

## Results
- `--help`: PASS
- `import avail_omics`: PASS, 1.9.5
- Synthetic `run-generic` (30 samples): PASS; tables written
- Trivy: **0 Critical, 53 High**, 85 Medium, 85 Low, 12 Unknown
- Non-root: PASS (UID 10001)

This is an optional hardened variant. The main tested research-grade image
remains the default. High findings remain and are documented in
`trivy_reports/trivy-core-trixie.json`.
