#!/bin/bash
set -euo pipefail

image=${1:?pass the test image}
api=$(docker run --rm "$image" printenv ETSI_API_VERSION)
lab=$(mktemp -d)
net=qkd-${lab##*.}
alice=$net-alice
bob=$net-bob
kmes=()
cleanup() {
    if [ "$?" -ne 0 ]; then
        for c in "$alice" "$bob"; do
            docker logs --tail 25 "$c" 2>&1 || true
        done
    fi
    docker rm -f "$alice" "$bob" "${kmes[@]}" >/dev/null 2>&1 || true
    docker network rm "$net" >/dev/null
    rm -rf "$lab"
}
docker network create --internal "$net" >/dev/null
trap cleanup EXIT

openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj /CN=kme \
    -addext "subjectAltName=DNS:kme,DNS:kme-alice,DNS:kme-bob" \
    -out "$lab/cert.pem" -keyout "$lab/key.pem" 2>/dev/null
psk=$(openssl rand -hex 32)
common=(--network "$net" -v "$lab:/lab:ro"
    -e SERVER_CERT_PEM=/lab/cert.pem -e CLIENT_CERT_PEM=/lab/cert.pem
    -e SERVER_CERT_KEY=/lab/key.pem -e CLIENT_CERT_KEY=/lab/key.pem
    -e QOS_JITTER=10 -e QOS_TIMEOUT=60000 -e QOS_KEY_CHUNK_SIZE=32)
start_kme() {
    local name=$1
    shift
    kmes+=("$net-$name")
    docker run -d "${common[@]}" --name "$net-$name" --network-alias "$name" "$@" >/dev/null
}
fresh_buffer() {
    openssl rand 5000 > "$lab/buffer"
}
if [ "$api" = 004 ]; then
    fresh_buffer
    for name in kme-alice kme-bob; do
        start_kme "$name" -v "$lab/buffer:/buffer" -e BUFFER_PATH=/buffer "$image" python3 /opt/004/server.py
    done
else
    cp "$(dirname "$0")/kme014.py" "$lab"
    start_kme kme "$image" python3 /lab/kme014.py
fi

start_peer() {
    local name=$1
    docker run -d "${common[@]}" --name "$net-$name" --cap-add=NET_ADMIN \
        -e IS_TLS_SERVER="$2" -e QKD_MASTER_SAE=alice -e QKD_SLAVE_SAE=bob \
        -e QKD_MASTER_KME_HOSTNAME=https://kme:8443 -e QKD_SLAVE_KME_HOSTNAME=https://kme:8443 \
        --env=QKD_{MASTER,SLAVE}_CA_CERT_PATH=/lab/cert.pem \
        --env=QKD_{MASTER,SLAVE}_CERT_PATH=/lab/cert.pem --env=QKD_{MASTER,SLAVE}_KEY_PATH=/lab/key.pem \
        -e QKD_SOURCE_URI="client://$name:0" -e QKD_DEST_URI="server://kme-$name:25575" \
        -e SERVER_ADDRESS="kme-$name" "$image" /charon >/dev/null
    docker exec "$net-$name" timeout 10 sh -c 'until swanctl --stats >/dev/null 2>&1; do sleep .2; done'
}
start_peer alice 0
start_peer bob 1
ip() { docker inspect -f '{{range.NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$1"; }
a=$(ip "$alice")
b=$(ip "$bob")

configure() {
    docker exec -i "$net-$1" sh -ec 'cat > /etc/swanctl/swanctl.conf
        swanctl --load-all' <<CFG
connections {
    lab {
        version = 2
        local_addrs = $2
        remote_addrs = $4
        proposals = aes128-sha256-$5
        local {
            auth = psk
            id = $1
        }
        remote {
            auth = psk
            id = $3
        }
        children {
            net {
                local_ts = $2/32
                remote_ts = $4/32
                esp_proposals = aes128-sha256
            }
        }
    }
}
secrets {
    ike-lab {
        id-1 = alice
        id-2 = bob
        secret = 0x$psk
    }
}
CFG
}

swan() { docker exec "$alice" swanctl "$@"; }
traffic() {
    docker exec "$alice" ping -c1 -W3 "$b"
    swan --list-sas | grep -E 'in .* [1-9][0-9]* packets'
}

for proposal in qkd qkd_mlkem3; do
    echo "Testing $proposal"
    configure alice "$a" bob "$b" "$proposal"
    configure bob "$b" alice "$a" "$proposal"
    if [ "$api" = 004 ]; then fresh_buffer; fi
    swan --initiate --child net --timeout 15
    traffic
    before=$(swan --list-sas | grep -oE '^lab: #[0-9]+, ESTABLISHED')
    if [ "$api" = 004 ]; then fresh_buffer; fi
    swan --rekey --ike lab
    for i in {1..30}; do
        after=$(swan --list-sas | grep -oE '^lab: #[0-9]+, ESTABLISHED' || true)
        if [[ -n "$after" && "$after" != "$before" ]]; then break; fi
        sleep .3
    done
    [[ -n "$after" && "$after" != "$before" ]]
    traffic
    swan --terminate --ike lab --timeout 10
done

docker stop -t 1 "${kmes[@]}" >/dev/null
if swan --initiate --child net --timeout 15 >"$lab/offline.log" 2>&1; then
    echo "Tunnel accepted with KME offline" >&2
    exit 1
fi
grep -E 'creating KE payload failed|NO_PROPOSAL_CHOSEN' "$lab/offline.log"
sas=$(swan --list-sas --ike lab)
test -z "$sas"
docker exec "$bob" swanctl --stats >/dev/null
echo "KME offline, no tunnel established"
