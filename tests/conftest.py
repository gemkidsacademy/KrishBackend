"""Starts the real main.py for the tests that need it, against an empty
PostgreSQL database in TEST_DATABASE_URL. Nothing outside is contacted."""
import hashlib
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock

import pytest

DATABASE = os.environ.get("TEST_DATABASE_URL")


def vector(tokens):
    """The same words always give the same vector, and shared words a close one."""
    values = [0.0] * 64
    for token in tokens:
        values[int(hashlib.sha256(str(token).encode()).hexdigest(), 16) % 64] += 1.0
    return values


class FakeOpenAI(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/v1/embeddings" and body["model"] == "text-embedding-3-large"
        texts = body["input"]
        if isinstance(texts, str) or isinstance(texts[0], int):
            texts = [texts]
        vectors = [vector(t if isinstance(t, list) else words(t)) for t in texts]
        if body.get("encoding_format") == "base64":
            import base64

            import numpy as np
            vectors = [base64.b64encode(np.array(v, dtype="float32").tobytes()).decode() for v in vectors]
        answer = json.dumps({
            "object": "list", "model": body["model"],
            "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *_):
        pass


def words(text):
    """One number a word. Stands in for OpenAI's own word list, which tiktoken
    would download."""
    return [int(hashlib.sha256(w.encode()).hexdigest()[:8], 16) for w in re.findall(r"\w+", text.lower())]


class Encoding:
    def encode(self, text, **_):
        return words(text)

    encode_ordinary = encode


@pytest.fixture(scope="session")
def main():
    """The real main.py. Tests that use it are skipped without a database."""
    if not DATABASE:
        pytest.skip("needs TEST_DATABASE_URL")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    ).decode()
    os.environ.update({
        "DATABASE_URL": DATABASE, "OPENAI_API_KEY": "test",
        "OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
        "OPENAI_API_BASE": f"http://127.0.0.1:{server.server_port}/v1",
        "GOOGLE_APPLICATION_CREDENTIALS_JSON": json.dumps({
            "type": "service_account", "project_id": "test", "private_key": key,
            "client_email": "test@example.com", "token_uri": "http://127.0.0.1:9/token",
        }),
    })
    os.environ["GCP_SERVICE_ACCOUNT_JSON"] = os.environ["GOOGLE_APPLICATION_CREDENTIALS_JSON"]
    # main.py lists its Google Drive folder while it starts.
    import googleapiclient.discovery
    drive = MagicMock()
    drive.files().list().execute.return_value = {"files": []}
    googleapiclient.discovery.build = lambda *_, **__: drive
    import tiktoken
    tiktoken.get_encoding = tiktoken.encoding_for_model = lambda *_: Encoding()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import main as app_module
    app_module.Base.metadata.create_all(bind=app_module.engine)
    yield app_module
    server.shutdown()
