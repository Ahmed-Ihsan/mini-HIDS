# Standard library only: nothing is installed, and the benchmark is not copied in.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
WORKDIR /app
COPY hids/__init__.py hids/__init__.py
COPY hids/live hids/live
# new volumes take their ownership from these directories
RUN mkdir -p /var/lib/minihids /run/minihids /run/proxy /var/log/tetragon \
    && chown 65532:65532 /var/lib/minihids /run/minihids
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python", "-m", "hids.live"]
