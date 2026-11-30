#!/usr/bin/env bash
set -euo pipefail
IMAGE="${1:?usage: $0 IMAGE [synthetic-data-dir]}"
DATA="${2:-}"
echo "[oci] package version"
docker run --rm --entrypoint python "$IMAGE" -c 'import avail_omics; print(avail_omics.__version__)'
echo "[oci] help"
docker run --rm "$IMAGE" --help >/dev/null
if [ -n "$DATA" ]; then
  OUT="$(mktemp -d)"
  chmod 777 "$OUT"
  echo "[oci] synthetic run -> $OUT"
  docker run --rm -v "$DATA:/work/data:ro" -v "$OUT:/results" "$IMAGE" \
    run-generic --data-root /work/data --out /results
  test -s "$OUT/meta_benchmark_results.tsv"
  test -s "$OUT/per_class_auc.tsv"
  test -s "$OUT/loo_predictions.tsv"
  echo "[oci] PASS"
else
  echo "[oci] PASS (CLI only; pass a data dir for end-to-end test)"
fi
