import numpy as np
from scipy.sparse import csr_matrix
from typing import Tuple, List
import os

from algorithms.similarity import find_top_k_similar
from algorithms.svd import truncated_svd


class LSAModel:
    def __init__(self, k: int = 10):
        self.k = k
        self.document_embeddings_normalized = None
        self.U_k = None
        self.sigma_k = None
        self.Vt_k = None

    def fit(self, tfidf_matrix: csr_matrix):
        tfidf_dense = tfidf_matrix.toarray()

        self.U_k, self.sigma_k, self.Vt_k = truncated_svd(tfidf_dense, self.k)
        V_k = self.Vt_k.T

        document_embeddings = (V_k @ self.sigma_k)

        self.document_embeddings_normalized = self.normalize_embeddings(document_embeddings)

        return self

    def normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms > 1e-7, norms, 1.0)
        return embeddings / norms

    def get_similar_documents(self, doc_idx: int, top_k: int = 5) -> List[Tuple[int, float]]:

        return find_top_k_similar(doc_idx, self.document_embeddings_normalized, k=top_k)

    def find_query_embedding(self, query_tfidf_vector: np.ndarray) -> np.ndarray:
        if query_tfidf_vector.ndim == 1:
            query_tfidf_vector = query_tfidf_vector.reshape(-1, 1)

        sigma_k_inv = np.zeros_like(self.sigma_k)
        for i in range(self.k):
            if self.sigma_k[i, i] > 1e-7:
                sigma_k_inv[i, i] = 1.0 / self.sigma_k[i, i]

        query_embedding = (sigma_k_inv @ self.U_k.T @ query_tfidf_vector).T
        return query_embedding.flatten()

    def find_similar_to_query(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[int, float]]:
        query_length = np.linalg.norm(query_embedding)
        if query_length > 1e-7:
            query_normalized = query_embedding / query_length
        else:
            query_normalized = query_embedding

        similarities = self.document_embeddings_normalized @ query_normalized

        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = [(int(idx), float(similarities[idx])) for idx in top_indices]

        return results

    def save(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        np.save(os.path.join(output_dir, 'document_embeddings_normalized.npy'), self.document_embeddings_normalized.astype(np.float32))
        np.save(os.path.join(output_dir, 'U_k.npy'), self.U_k.astype(np.float32))
        np.save(os.path.join(output_dir, 'sigma_k.npy'), self.sigma_k.astype(np.float32))
        np.save(os.path.join(output_dir, 'Vt_k.npy'), self.Vt_k.astype(np.float32))

    def load(self, input_dir: str):
        self.document_embeddings_normalized = np.load(os.path.join(input_dir, 'document_embeddings_normalized.npy'))
        self.U_k = np.load(os.path.join(input_dir, 'U_k.npy'))
        self.sigma_k = np.load(os.path.join(input_dir, 'sigma_k.npy'))
        self.Vt_k = np.load(os.path.join(input_dir, 'Vt_k.npy'))
        return self
