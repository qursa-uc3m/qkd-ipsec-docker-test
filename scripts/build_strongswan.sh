#!/bin/bash
set -euo pipefail

cd /build
curl -fsSL --retry 3 "https://download.strongswan.org/strongswan-$STRONGSWAN_VERSION.tar.gz" -o swan.tar.gz
echo "$STRONGSWAN_SHA256  swan.tar.gz" | sha256sum -c -
tar -xzf swan.tar.gz --strip-components=1
python3 /add_timing_hooks.py /build
./configure --prefix=/usr --sysconfdir=/etc --libdir=/usr/lib --libexecdir=/usr/lib \
    --with-dev-headers=/usr/include/strongswan --disable-defaults \
    --enable-charon --enable-ikev2 --enable-nonce --enable-random \
    --enable-openssl --enable-hmac --enable-kdf --enable-ml --enable-sha3 \
    --enable-pem --enable-pkcs1 --enable-pkcs8 --enable-x509 --enable-pubkey \
    --enable-constraints --enable-pki --enable-socket-default --enable-kernel-netlink \
    --enable-swanctl --enable-resolve --enable-eap-identity --enable-eap-md5 \
    --enable-eap-dynamic --enable-eap-tls --enable-updown --enable-vici
make -j4
make install
ln -s /usr/lib/ipsec/charon /charon
