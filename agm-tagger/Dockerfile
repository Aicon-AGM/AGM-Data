FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml constraints.txt ./
COPY src ./src
COPY configs ./configs
COPY tools/gold-notebook.html ./tools/gold-notebook.html
RUN pip install --no-cache-dir -c constraints.txt . \
    && groupadd --gid 10001 agm \
    && useradd --system --uid 10001 --gid agm agm \
    && install -d -o agm -g agm /data/state
USER agm
EXPOSE 8000
CMD ["uvicorn", "agm_tagger.main:app", "--host", "0.0.0.0", "--port", "8000"]
