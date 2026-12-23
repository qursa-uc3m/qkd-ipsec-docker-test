#!/bin/bash
set -euo pipefail

cd /build
case "$PROFILE" in
    modern) version=0.3.0 ;;
    legacy) version=0.1.2 ;;
    *) exit 1 ;;
esac
share=ON
if [ "$QKD_INITIATION_MODE" = server ]; then share=OFF; fi
git clone --depth 1 --branch "$version" https://github.com/qursa-uc3m/qkd-kem-provider.git provider
cmake -S provider -B out -GNinja -DETSI_014_API=OFF -DETSI_${ETSI_API_VERSION}_API=ON \
    -DQKD_KEY_ID_CH="$share" -DCMAKE_BUILD_TYPE=Release
cmake --build out -j4 --target qkdkemprovider
install -Dm755 out/lib/qkdkemprovider.so "$OPENSSL_MODULES/qkdkemprovider.so"
