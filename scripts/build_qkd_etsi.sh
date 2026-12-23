#!/bin/bash
set -euo pipefail

cd /build
git init -q wrapper
git -C wrapper fetch --depth 1 https://github.com/qursa-uc3m/qkd-etsi-api-c-wrapper.git 666ecd471284e5e18bf906afbf3e9f67c6aef929
git -C wrapper checkout --detach FETCH_HEAD
cmake -S wrapper -B out -GNinja -DENABLE_ETSI014=OFF -DENABLE_ETSI004=OFF \
    -DENABLE_ETSI${ETSI_API_VERSION}=ON -DQKD_BACKEND="${QKD_BACKEND//-/_}" -DBUILD_TESTS=OFF
cmake --build out -j4
cmake --install out
ldconfig

if [ "$QKD_BACKEND" = python_client ]; then
    # Python extension modules need the interpreter symbols in global scope.
    libpython=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("INSTSONAME"))')
    unlink /charon
    printf '#!/bin/sh\nexport LD_PRELOAD=%s\nexec /usr/lib/ipsec/charon "$@"\n' "$libpython" > /charon
    chmod 755 /charon
    git init -q etsi004
    git -C etsi004 fetch --depth 1 https://github.com/QUBIP/etsi-qkd-004.git 53dfffbf9c03aca1fd8c395d84fbb40681404ef6
    git -C etsi004 checkout --detach FETCH_HEAD
    install -Dm644 etsi004/client/client.py /usr/local/lib/qkd/qkd_client.py
    install -Dm644 etsi004/server/server.py /opt/004/server.py
    install -Dm644 etsi004/server/key_manager/key_manager.py /opt/004/key_manager/key_manager.py
fi
