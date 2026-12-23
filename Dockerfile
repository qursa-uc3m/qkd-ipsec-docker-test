ARG PROFILE=modern
FROM ubuntu:22.04 AS legacy
FROM debian:trixie-slim AS modern
FROM ${PROFILE} AS tools
ARG PROFILE
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential autoconf automake libtool pkg-config cmake ninja-build \
    ca-certificates git curl libssl-dev libcurl4-openssl-dev libjansson-dev \
    python3-dev uuid-dev libgmp-dev iproute2 iputils-ping openssl \
    && rm -rf /var/lib/apt/lists/*

ARG STRONGSWAN_VERSION=6.2.0
ARG STRONGSWAN_SHA256=d405b2e3e741a2b97bd12e283dc7ab92af343f6372bd73c22a4c5c9293730557
COPY scripts/build_strongswan.sh scripts/add_timing_hooks.py /
RUN --mount=type=tmpfs,target=/build bash /build_strongswan.sh

FROM tools AS pq
COPY scripts/build_liboqs.sh /
RUN --mount=type=tmpfs,target=/build if [ "$PROFILE" = legacy ]; then bash /build_liboqs.sh; fi

FROM pq AS wrapper
ARG ETSI_API_VERSION=014
ARG QKD_BACKEND=qukaydee
ENV ETSI_API_VERSION=${ETSI_API_VERSION} QKD_BACKEND=${QKD_BACKEND}
COPY scripts/build_qkd_etsi.sh /
RUN --mount=type=tmpfs,target=/build bash /build_qkd_etsi.sh

ARG QKD_INITIATION_MODE=client
ENV QKD_INITIATION_MODE=${QKD_INITIATION_MODE} OPENSSL_MODULES=/usr/local/lib/ossl-modules
COPY scripts/build_qkd_kem_provider.sh /
RUN --mount=type=tmpfs,target=/build bash /build_qkd_kem_provider.sh

FROM wrapper AS test
ARG PLUGIN_VERSION=1.1.0
RUN --mount=type=tmpfs,target=/build cd /build && \
    git clone --depth 1 --branch "$PLUGIN_VERSION" https://github.com/qursa-uc3m/qkd-plugins-strongswan.git plugins && \
    cd plugins && autoreconf -i && ./configure --with-strongswan-headers=/usr/include/strongswan \
    --with-qkd-etsi-api=/usr/local --with-qkd-kem-provider="$OPENSSL_MODULES" \
    --with-etsi-api-version="$ETSI_API_VERSION" --with-qkd-initiation-mode="$QKD_INITIATION_MODE" \
    --enable-timing-log --with-timing-log-file=/tmp/plugin_timing.csv && \
    make -j4 && make check && make install
COPY scripts/set_env.sh /
COPY strongswan.conf /etc/strongswan.conf

FROM test AS benchmark
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pandas python3-yaml python3-pip tcpdump tshark iptables net-tools procps \
    && rm -rf /var/lib/apt/lists/*
