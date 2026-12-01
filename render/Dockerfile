FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN apt-get update \
 && apt-get -y dist-upgrade \
 && apt-get install -y --no-install-recommends gcc g++ libgomp1 \
 && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 avail \
 && useradd --system --uid 10001 --gid avail --create-home --home-dir /home/avail avail

RUN pip install --no-cache-dir \
        numpy pandas scikit-learn scipy statsmodels matplotlib seaborn \
        openpyxl networkx xgboost flask waitress jinja2 markdown

COPY --chown=avail:avail app/ /app/
COPY --chown=avail:avail entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh \
 && mkdir -p /app/uploads /app/data_demos \
 && chown -R avail:avail /app

ENV AVAIL_WEB_ROOT=/app \
    AVAIL_WEB_PORT=8090 \
    AVAIL_ALLOW_SERVER_RUN=0 \
    AVAIL_MAX_UPLOAD_MB=2048 \
    AVAIL_PYTHON=python3 \
    PYTHONPATH=/app:/app/avail_ai

EXPOSE 8090
USER avail
CMD ["bash", "entrypoint.sh"]
