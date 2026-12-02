# Hardened OCI Trivy comparison (2026-12-02)

| Image | Critical | High | Medium | Low | Unknown |
|---|---:|---:|---:|---:|---:|
| Core trixie | **0** | 53 | 85 | 85 | 12 |
| Deep trixie | **0** | 54 | 91 | 88 | 12 |

The hardened variants remove the two Critical findings present in the
bookworm/security-rebuilt images. High findings remain in Python/base
packages and must be documented honestly. These are optional variants; the
main tested research-grade OCI artifacts remain unchanged.
