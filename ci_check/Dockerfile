ARG BASE
FROM ${BASE}
ARG KIND
RUN if ! command -v python3 >/dev/null; then \
  apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 python3-pip python3-venv >/dev/null; fi
ENV PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
# nopip:   venv without pip (what "uv venv" creates), system Python has pip
# syssite: torch in the system Python, venv with --system-site-packages on top, no torchrun in the venv
RUN if [ "$KIND" = nopip ]; then \
    python3 -m venv --without-pip /opt/venv; \
  else \
    python3 -m pip install -q --no-cache-dir numpy torch --index-url https://download.pytorch.org/whl/cpu \
    && python3 -m venv --system-site-packages /opt/venv; \
  fi \
  && python3 -m pip --python /opt/venv/bin/python install -q six
ENV PATH="/opt/venv/bin:$PATH"
