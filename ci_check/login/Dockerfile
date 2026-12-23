# The opposite case: the environment is only on PATH in a login shell.
FROM python:3.12-slim-bookworm
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir numpy torch --index-url https://download.pytorch.org/whl/cpu \
 && echo 'export PATH=/opt/venv/bin:$PATH' > /etc/profile.d/venv.sh
