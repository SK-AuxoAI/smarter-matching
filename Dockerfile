FROM python:3.12-slim-trixie AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        ca-certificates \
        unixodbc-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./

RUN python -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && /opt/venv/bin/python -m pip install --no-cache-dir -r requirements.txt


FROM python:3.12-slim-trixie AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        libgssapi-krb5-2 \
    && python -c "import urllib.request; urllib.request.urlretrieve('https://packages.microsoft.com/config/debian/13/packages-microsoft-prod.deb', '/tmp/packages-microsoft-prod.deb')" \
    && dpkg -i /tmp/packages-microsoft-prod.deb \
    && rm /tmp/packages-microsoft-prod.deb \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y --no-install-recommends \
        msodbcsql18 \
        unixodbc \
    && driver_path="$(sed -n 's/^Driver=//p' /etc/odbcinst.ini | head -n 1)" \
    && echo "Registered SQL driver: ${driver_path}" \
    && test -n "${driver_path}" \
    && test -r "${driver_path}" \
    && ldd "${driver_path}" \
    && ! ldd "${driver_path}" | grep -q "not found" \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

# Packaging tools are required only while building the virtual environment.
# Keep them out of the runtime image to reduce attack surface and avoid
# shipping build-time vulnerability metadata.
RUN find /opt/venv/lib/python3.12/site-packages -maxdepth 1 \
        \( -name 'setuptools' -o -name 'setuptools-*.dist-info' -o -name 'pkg_resources' -o -name 'pip' -o -name 'pip-*.dist-info' -o -name 'wheel' -o -name 'wheel-*.dist-info' \) \
        -exec rm -rf {} +

COPY app ./app
COPY models ./models

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
