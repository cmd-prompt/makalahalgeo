from typing import List, Tuple, Dict, Any
import numpy as np


class ProductSearchEngine:
    def __init__(self, lsa_model, vectorizer, product_index):
        self.lsa_model = lsa_model
        self.vectorizer = vectorizer
        self.product_index = product_index

    def search(self, query: str, top_k: int = 10, min_similarity: float = 0.0) -> List[Tuple[int, float, Dict[str, Any]]]:
        if not query or not query.strip():
            return []

        from lsa.preprocessing import normalize_text
        normalized_query = normalize_text(query)

        if len(normalized_query) < 3:
            print(f"Warning: Query is very short ({len(normalized_query)} chars). Results may be limited.")

        try:
            query_tfidf = self.vectorizer.transform([normalized_query])

            if query_tfidf.nnz == 0:
                print("No matching trigrams found in vocabulary. Try different search terms.")
                return []

            query_vector = query_tfidf[:, 0].toarray().flatten()
            query_embedding = self.lsa_model.find_query_embedding(query_vector)
            similar_docs = self.lsa_model.find_similar_to_query(query_embedding, top_k=top_k)

            results = []
            for idx, score in similar_docs:
                if score >= min_similarity:
                    product_data = self.product_index.get_product_by_idx(idx)
                    results.append((idx, score, product_data))

            return results

        except Exception as e:
            print(f"Error during search: {str(e)}")
            return []

    def get_total_products(self) -> int:
        return self.product_index.get_total_products()
