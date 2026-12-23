"""One-use ETSI 014 keys for the isolated tunnel test."""
import base64
import json
import secrets
import ssl
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit


class KME(BaseHTTPRequestHandler):
    keys = {}

    def reply(self, key_id, key):
        data = json.dumps({"keys": [{"key_ID": key_id, "key": key}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if urlsplit(self.path).path != "/api/v1/keys/bob/enc_keys":
            return self.send_error(404)
        key_id = str(uuid.uuid4())
        self.keys[key_id] = base64.b64encode(secrets.token_bytes(32)).decode()
        self.reply(key_id, self.keys[key_id])

    def do_POST(self):
        if self.path != "/api/v1/keys/alice/dec_keys":
            return self.send_error(404)
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        key_id = data["key_IDs"][0]["key_ID"]
        key = self.keys.pop(key_id, None)
        if key is None:
            return self.send_error(404)
        self.reply(key_id, key)


context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
context.load_cert_chain("/lab/cert.pem", "/lab/key.pem")
context.load_verify_locations("/lab/cert.pem")
context.verify_mode = ssl.CERT_REQUIRED
with HTTPServer(("0.0.0.0", 8443), KME) as server:
    server.socket = context.wrap_socket(server.socket, server_side=True)
    server.serve_forever()
