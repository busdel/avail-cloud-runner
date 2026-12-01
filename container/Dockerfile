# syntax=docker/dockerfile:1.7
FROM python:3.11-slim-bookworm

ARG AVAIL_VERSION=1.9.5
ARG VCS_REF=unknown
ARG BUILD_DATE=unknown

LABEL org.opencontainers.image.title="AVAIL-omics" \
      org.opencontainers.image.description="Availability-aware multimodal integration for incomplete clinical cohorts" \
      org.opencontainers.image.version="${AVAIL_VERSION}" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/busdel/avail-cloud-runner" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.created="${BUILD_DATE}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    AVAIL_OFFLINE=0

RUN apt-get update \
 && apt-get -y dist-upgrade \
 && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 avail \
 && useradd --system --uid 10001 --gid avail --create-home --home-dir /home/avail avail

RUN python -m pip install --quiet --no-cache-dir "avail-omics==${AVAIL_VERSION}"

WORKDIR /work
RUN mkdir -p /work /results && chown -R avail:avail /work /results
USER avail

ENTRYPOINT ["avail-omics"]
CMD ["--help"]
