FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 10001 driftsense
COPY requirements.txt .
RUN python -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements.txt
COPY driftsense driftsense
COPY configs configs
COPY --chown=driftsense:driftsense artifacts artifacts
COPY --chown=driftsense:driftsense reports reports
RUN mkdir -p /app/data && chown driftsense:driftsense /app/data
USER driftsense
EXPOSE 8000
CMD ["python","-m","uvicorn","driftsense.api:app","--host","0.0.0.0","--port","8000"]
