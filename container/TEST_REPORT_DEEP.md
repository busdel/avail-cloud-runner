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
| `avail_omics` version | 1.9.5 |
| `torch` import | PASS, 2.15.0+cu132 |
| CUDA inside container | False on this Docker host (no GPU pass-through) |
| `tabpfn` import | PASS, 10.3.0 |
| `tabicl` import | PASS |
| `pytorch_tabnet` import | PASS |
| `avail-omics --help` | PASS |
| Non-root UID | PASS, 10001 |
| Secrets/patient data | none baked into image |

## Runtime caveats

- TabPFN still requires the user's one-time license acceptance and
  `TABPFN_TOKEN` at runtime. The token is **not** baked into the image.
- TabICL may download weights on first use; set `HF_TOKEN` if rate-limited.
- Docker host had no GPU visibility; CUDA is available only when the container
  is run with a proper NVIDIA runtime/GPU.
- Full 11-model synthetic validation depends on those runtime credentials and
  GPU/CPU resources; the image itself contains all four deep libraries.
