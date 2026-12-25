"""Starts the real main.py with the packages in requirements.txt and searches
booklets, so an upgrade that breaks either is noticed before it is live.

Needs an empty PostgreSQL database in TEST_DATABASE_URL and everything in
requirements.txt. Nothing outside is contacted: OpenAI is played by a small
server here, Google Drive by an empty folder and Google Cloud Storage by a
dictionary.
"""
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
if not DATABASE:
    pytest.skip("needs TEST_DATABASE_URL", allow_module_level=True)

HERE = Path(__file__).resolve().parent
# Saved by LangChain 0.3.27 and FAISS 1.7.4, the versions before the upgrade.
# The bucket holds many stores written by them.
SAVED_BEFORE = HERE / "data" / "vectorstore_langchain_0_3"
PAGES = {
    "fractions": "Fractions: add the numerators when the denominators match",
    "planets": "Planets: Jupiter is the largest planet in the solar system",
    "commas": "Commas: separate the items in a list with commas",
}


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


@pytest.fixture(scope="module")
def main():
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
    sys.path.insert(0, str(HERE.parent))
    import main as app_module
    yield app_module
    server.shutdown()


class Bucket(dict):
    """Just enough of a Google Cloud Storage client and bucket."""

    def list_blobs(self, *_, prefix):
        return [self.blob(name) for name in self if name.startswith(prefix)]

    def bucket(self, _):
        return self

    def blob(self, name):
        bucket = self

        class Blob:
            def exists(self):
                return name in bucket

            def download_as_bytes(self):
                return bucket[name]

            def download_to_filename(self, path):
                Path(path).write_bytes(bucket[name])

        blob = Blob()
        blob.name = name
        return blob


@pytest.fixture
def bucket(main, monkeypatch):
    bucket = Bucket()
    monkeypatch.setattr(main, "gcs_client", bucket)
    monkeypatch.setattr(main, "gcs_bucket", bucket)
    monkeypatch.setattr(main, "upload_to_gcs", lambda data, name: bucket.__setitem__(name, data))
    return bucket


def booklet_pdf():
    import fitz
    pdf = fitz.open()
    for text in PAGES.values():
        pdf.new_page().insert_text((72, 72), text)
    return pdf.tobytes()


def save_booklet(main, monkeypatch):
    monkeypatch.setattr(main, "download_pdf", lambda _: booklet_pdf())
    main.create_vectorstore_for_pdf({"id": "1", "name": "Week 1.pdf", "path": "Year 5/Week 1.pdf"})


def best_page(store, question):
    return store.similarity_search(question, k=1)[0].metadata["page_number"]


def test_the_app_starts_and_finds_the_right_booklet_page(main):
    from fastapi.testclient import TestClient
    import faiss
    import numpy as np

    db = main.SessionLocal()
    db.query(main.Embedding).delete()
    for number, text in enumerate(PAGES.values(), start=1):
        db.add(main.Embedding(
            pdf_name=f"Week {number}.pdf", class_name="Year 5", pdf_link="", chunk_text=text,
            page_number=number, chunk_index=1, chunk_id=str(number),
            embedding_vector=vector(words(text))))
    db.commit()
    db.close()

    with TestClient(main.app) as client:  # startup builds the search index
        assert client.get("/up").json() == {"status": "ok"}  # the outside monitor's page
        assert main.FAISS_INDEX.ntotal == 3
        question = np.array([main.embedding_model.embed_query("the largest planet")], dtype="float32")
        faiss.normalize_L2(question)

        def search(allowed):
            only = faiss.IDSelectorBatch(np.array(allowed, dtype="int64"))
            _, found = main.FAISS_INDEX.search(question, 2, params=faiss.SearchParameters(sel=only))
            return [main.FAISS_METADATA[i]["page_number"] for i in found[0] if i >= 0]

        assert search([0, 1, 2])[0] == 2
        assert sorted(search([0, 2])) == [1, 3]  # never a booklet that isn't allowed


@pytest.mark.parametrize("load", ["load_vectorstore_from_gcs", "load_vectorstore_from_gcs_in_memory"])
@pytest.mark.parametrize("saved", ["now", "before the upgrade"])
def test_saved_booklets_can_be_searched(main, bucket, monkeypatch, load, saved):
    prefix = "Year 5/vectorstore_Week 1/"
    if saved == "now":
        save_booklet(main, monkeypatch)
    else:
        for file in SAVED_BEFORE.iterdir():
            bucket[prefix + file.name] = file.read_bytes()
    store = getattr(main, load)(prefix, main.embedding_model)
    assert best_page(store, "which planet is the largest") == 2
    assert best_page(store, "add fractions with matching denominators") == 1
    assert store.similarity_search("commas in a list", k=1)[0].page_content == PAGES["commas"]
