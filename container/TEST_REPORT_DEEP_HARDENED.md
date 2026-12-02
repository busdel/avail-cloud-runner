# Hardened deep OCI test report

Date: 2026-12-02
Image: `avail-omics-deep-hardened:1.9.5`
Base: `python:3.12-slim-trixie` (Debian 13), non-root UID 10001
Image ID: `sha256:01f876ffdb49b06eeb0c37662af0c67cbbe114e8f4a541047fc38bd915ea814f`
OCI archive: `avail-omics-deep-trixie-1.9.5.oci.tar`
OCI manifest: `sha256:7740fff83c349394ad584c47dba906988787780c79456560d2d4e94a58da762f`
OCI SHA-256: `0b1a364e3cd8920622329b4a7e7b9bbefd955c3210e3da6913b385ff6bc8e6ef`

## Results
- `import avail_omics, torch, tabpfn, tabicl, pytorch_tabnet`: PASS
- Torch: 2.15.0+cu132; CUDA False on this host
- Trivy: **0 Critical, 54 High**, 91 Medium, 88 Low, 12 Unknown
- Non-root: PASS (UID 10001)

TabPFN/TabICL still require runtime model/licence configuration; no token is
baked into the image. High findings remain and are documented in
`trivy_reports/trivy-deep-trixie.json`.
