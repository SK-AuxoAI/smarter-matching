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

# Packaging tools (pip/setuptools/wheel) are only needed to build the venv,
# so they are removed before the venv is copied into the runtime image.
RUN python -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && /opt/venv/bin/python -m pip install --no-cache-dir -r requirements.txt \
    && /opt/venv/bin/python -m pip uninstall -y setuptools wheel \
    && find /opt/venv/lib/python3.12/site-packages -maxdepth 1 \
        \( -name 'pip' -o -name 'pip-*.dist-info' -o -name 'pkg_resources' \) \
        -exec rm -rf {} + \
    && rm -f /opt/venv/bin/pip*


FROM python:3.12-slim-trixie AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    HOME=/app \
    PATH="/opt/venv/bin:$PATH"

# Debian packages the service needs at runtime, derived from `ldd` over the
# interpreter, the venv's native extensions and the msodbcsql18 driver, plus
# their dependency closure. Every other package is purged below.
#   libc/gcc runtime : libc6 libgcc-s1 gcc-14-base libstdc++6 libgomp1 libcrypt1
#   Python stdlib    : libffi8 zlib1g libzstd1 libbz2-1.0 liblzma5 tzdata netbase
#   TLS              : libssl3t64 openssl openssl-provider-legacy ca-certificates
#                      (openssl owns /usr/lib/ssl -> /etc/ssl, OpenSSL's CA path)
#   SQL Server ODBC  : msodbcsql18 libodbc2 libodbcinst2 unixodbc-common libltdl7
#                      libkrb5-3 libkrb5support0 libk5crypto3 libgssapi-krb5-2
#                      libcom-err2 libkeyutils1
ARG RUNTIME_PACKAGES="base-files base-passwd netbase tzdata ca-certificates \
    libc6 libgcc-s1 gcc-14-base libstdc++6 libgomp1 libcrypt1 \
    libffi8 zlib1g libzstd1 libbz2-1.0 liblzma5 \
    libssl3t64 openssl openssl-provider-legacy \
    msodbcsql18 libodbc2 libodbcinst2 unixodbc-common libltdl7 \
    libkrb5-3 libkrb5support0 libk5crypto3 libgssapi-krb5-2 libcom-err2 libkeyutils1"

# 1. Install runtime deps. libgssapi-krb5-2 is required by the msodbcsql18
#    driver (libgssapi_krb5.so.2) but is not pulled in by its package metadata.
# 2. Remove the base image's system pip (unused; the app runs from /opt/venv).
# 3. Add an unprivileged user before passwd/adduser are purged.
# 4. Refresh the linker cache, then purge every package not listed above:
#    shells, coreutils, util-linux, perl, apt/dpkg, PAM, ncurses, sqlite, etc.
#    None are used by the service, and they carried the OS CVEs that have no
#    Debian fix yet. Their prerm/postrm scripts are deleted first because they
#    need /bin/sh, which is itself being removed; the scripts only clean up
#    package-owned state (alternatives, PAM config). dpkg and the libraries it
#    links against are purged last, in a single call.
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
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/* /var/log/* /tmp/* \
    && rm -rf /usr/local/lib/python3.12/site-packages/pip \
              /usr/local/lib/python3.12/site-packages/pip-*.dist-info \
              /usr/local/bin/pip* \
    && echo 'app:x:10001:10001::/app:/usr/sbin/nologin' >> /etc/passwd \
    && echo 'app:x:10001:' >> /etc/group \
    && mkdir -p /app \
    && ldconfig \
    && last="dpkg libmd0 libselinux1 libpcre2-8-0" \
    && purge="$(dpkg-query -W -f='${Package}\n' \
        | grep -vxF "$(printf '%s\n' $RUNTIME_PACKAGES $last)")" \
    && for p in $purge $last; do \
         rm -f /var/lib/dpkg/info/"$p".prerm /var/lib/dpkg/info/"$p".postrm \
               /var/lib/dpkg/info/"$p":*.prerm /var/lib/dpkg/info/"$p":*.postrm; \
       done \
    && dpkg --purge --force-remove-essential --force-remove-protected --force-depends --no-triggers $purge \
    && dpkg --purge --force-remove-essential --force-remove-protected --force-depends --force-bad-path --no-triggers $last

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY app ./app
COPY models ./models

# No shell remains in the image, so this uses exec form. It fails the build if
# a purged package turns out to be required by the app, TLS or the ODBC driver.
RUN ["python", "-c", "import ctypes, ssl, pyodbc, app.main; ctypes.CDLL('/opt/microsoft/msodbcsql18/lib64/' + __import__('os').listdir('/opt/microsoft/msodbcsql18/lib64')[0]); assert 'ODBC Driver 18 for SQL Server' in pyodbc.drivers(), pyodbc.drivers(); assert ssl.create_default_context().cert_store_stats()['x509_ca'] > 0; print('smoke test OK')"]

USER 10001:10001

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
