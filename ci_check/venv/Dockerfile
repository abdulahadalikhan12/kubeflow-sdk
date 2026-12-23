FROM python:3.12-slim-bookworm
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir numpy torch --index-url https://download.pytorch.org/whl/cpu
ENV PATH="/opt/venv/bin:$PATH"
