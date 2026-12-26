"""Dense retrieval: biomedical bi-encoders + FAISS (NumPy fallback for tests / small corpora).

Recommended encoders
  * MedCPT (Jin et al., 2023): asymmetric query/article encoders trained on PubMed search
    logs — ``ncbi/MedCPT-Query-Encoder`` + ``ncbi/MedCPT-Article-Encoder``.
  * Any sentence-transformers model, e.g. ``pritamdeka/S-PubMedBert-MS-MARCO`` or
    ``BAAI/bge-base-en-v1.5`` (use its query instruction prefix).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from clinicite.utils import require


class Encoder(Protocol):
    dim: int

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...
    def encode_docs(self, titles: list[str], abstracts: list[str]) -> np.ndarray: ...


def _l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


class SentenceTransformerEncoder:
    def __init__(self, model_name: str, query_prefix: str = "", doc_prefix: str = "",
                 batch_size: int = 128, device: str | None = None):
        st = require("sentence_transformers", "retrieval")
        self.model = st.SentenceTransformer(model_name, device=device)
        self.query_prefix, self.doc_prefix, self.batch_size = query_prefix, doc_prefix, batch_size
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode_queries(self, texts):
        return self.model.encode([self.query_prefix + t for t in texts], batch_size=self.batch_size,
                                 normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    def encode_docs(self, titles, abstracts):
        texts = [f"{self.doc_prefix}{t}. {a}" for t, a in zip(titles, abstracts)]
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=True).astype(np.float32)


class MedCPTEncoder:
    """MedCPT uses separate query/article towers with [CLS] pooling (no normalisation in the paper;
    we L2-normalise so inner product = cosine and FAISS IP indexes behave consistently)."""

    def __init__(self, device: str | None = None, batch_size: int = 64):
        self.torch = require("torch", "train")
        tf = require("transformers", "train")
        self.device = device or ("cuda" if self.torch.cuda.is_available() else "cpu")
        self.q_tok = tf.AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
        self.q_model = tf.AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder").to(self.device).eval()
        self.d_tok = tf.AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder")
        self.d_model = tf.AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder").to(self.device).eval()
        self.batch_size = batch_size
        self.dim = 768

    def _run(self, tok, model, inputs, max_length):
        out = []
        for i in range(0, len(inputs), self.batch_size):
            chunk = inputs[i : i + self.batch_size]
            if isinstance(chunk[0], tuple):  # (title, abstract) sentence pairs
                args = ([c[0] for c in chunk], [c[1] for c in chunk])
            else:
                args = (list(chunk),)
            enc = tok(*args, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
            with self.torch.no_grad(), self.torch.autocast(self.device, enabled=self.device == "cuda"):
                emb = model(**{k: v.to(self.device) for k, v in enc.items()}).last_hidden_state[:, 0, :]
            out.append(emb.float().cpu().numpy())
        return _l2norm(np.concatenate(out)).astype(np.float32)

    def encode_queries(self, texts):
        return self._run(self.q_tok, self.q_model, list(texts), 64)

    def encode_docs(self, titles, abstracts):
        return self._run(self.d_tok, self.d_model, list(zip(titles, abstracts)), 512)


class DenseIndex:
    """Inner-product index over L2-normalised vectors. Uses FAISS when available."""

    def __init__(self, embeddings: np.ndarray, doc_ids: list[str], use_faiss: bool = True,
                 hnsw_m: int | None = None):
        self.doc_ids = list(doc_ids)
        self.emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.faiss = None
        if use_faiss:
            try:
                import faiss

                self.faiss = faiss
            except ImportError:
                self.faiss = None
        if self.faiss is not None:
            d = self.emb.shape[1]
            if hnsw_m:  # approximate, fast on CPU for 500k docs
                self.index = self.faiss.IndexHNSWFlat(d, hnsw_m, self.faiss.METRIC_INNER_PRODUCT)
                self.index.hnsw.efSearch = 128
            else:  # exact
                self.index = self.faiss.IndexFlatIP(d)
            self.index.add(self.emb)

    def search_vectors(self, q: np.ndarray, k: int = 100) -> list[list[tuple[str, float]]]:
        q = np.ascontiguousarray(q, dtype=np.float32)
        k = min(k, len(self.doc_ids))
        if self.faiss is not None:
            scores, idx = self.index.search(q, k)
        else:
            sims = q @ self.emb.T
            idx = np.argsort(-sims, axis=1, kind="stable")[:, :k]
            scores = np.take_along_axis(sims, idx, axis=1)
        return [[(self.doc_ids[i], float(s)) for i, s in zip(row_i, row_s) if i >= 0]
                for row_i, row_s in zip(idx, scores)]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "embeddings.npy", self.emb.astype(np.float16))  # half the disk
        (path / "doc_ids.txt").write_text("\n".join(self.doc_ids))

    @classmethod
    def load(cls, path: str | Path, **kw) -> DenseIndex:
        path = Path(path)
        emb = np.load(path / "embeddings.npy").astype(np.float32)
        return cls(emb, (path / "doc_ids.txt").read_text().splitlines(), **kw)


class DenseRetriever:
    def __init__(self, encoder: Encoder, index: DenseIndex):
        self.encoder, self.index = encoder, index

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        return self.index.search_vectors(self.encoder.encode_queries([query]), k)[0]

    def search_batch(self, queries: list[str], k: int = 100) -> list[list[tuple[str, float]]]:
        return self.index.search_vectors(self.encoder.encode_queries(queries), k)
