import numpy as np
from scipy.sparse import csr_matrix, lil_matrix
from typing import List, Dict
from collections import defaultdict
import math


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = ' '.join(text.split())
    text = text.strip()
    return text


def extract_character_trigrams(text: str, include_word_boundaries: bool = True) -> List[str]:
    trigrams = []

    if include_word_boundaries:
        words = text.split()
        for word in words:
            if len(word) == 0:
                continue
            padded_word = '##' + word + '##'
            for i in range(len(padded_word) - 2):
                trigram = padded_word[i:i+3]
                trigrams.append(trigram)
    else:
        for i in range(len(text) - 2):
            if text[i:i+3].strip():
                trigram = text[i:i+3]
                trigrams.append(trigram)

    return trigrams


class CharacterTrigramTFIDF:
    def __init__(self, min_df: int = 2, max_df: float = 0.8):
        self.min_df = min_df
        self.max_df = max_df
        self.vocabulary_ = None
        self.idf_values_ = None
        self.n_documents_ = 0

    def fit(self, documents: List[str]) -> 'CharacterTrigramTFIDF':
        self.n_documents_ = len(documents)
        df_counter = defaultdict(int)

        for doc in documents:
            normalized_doc = normalize_text(doc)
            trigrams = extract_character_trigrams(normalized_doc, include_word_boundaries=True)
            unique_trigrams = set(trigrams)
            for trigram in unique_trigrams:
                df_counter[trigram] += 1

        max_df_count = int(self.max_df * self.n_documents_)
        filtered_trigrams = []

        for trigram, df in df_counter.items():
            if df >= self.min_df and df <= max_df_count:
                filtered_trigrams.append(trigram)

        filtered_trigrams.sort()
        self.vocabulary_ = {trigram: idx for idx, trigram in enumerate(filtered_trigrams)}
        self.idf_values_ = np.zeros(len(self.vocabulary_))

        for trigram, idx in self.vocabulary_.items():
            df = df_counter[trigram]
            self.idf_values_[idx] = math.log(self.n_documents_ / df)

        return self

    def transform(self, documents: List[str]) -> csr_matrix:
        if self.vocabulary_ is None:
            raise ValueError("Vectorizer has not been fitted. Call fit() first.")

        n_docs = len(documents)
        n_features = len(self.vocabulary_)
        tfidf_matrix = lil_matrix((n_features, n_docs))

        for doc_idx, doc in enumerate(documents):
            normalized_doc = normalize_text(doc)
            trigrams = extract_character_trigrams(normalized_doc, include_word_boundaries=True)
            tf_counter = defaultdict(int)
            for trigram in trigrams:
                if trigram in self.vocabulary_:
                    tf_counter[trigram] += 1

            total_trigrams = len(trigrams)
            if total_trigrams == 0:
                continue

            for trigram, count in tf_counter.items():
                trigram_idx = self.vocabulary_[trigram]
                if count > 0:
                    tf = 1 + math.log(count)
                else:
                    tf = 0
                tfidf_value = tf * self.idf_values_[trigram_idx]
                tfidf_matrix[trigram_idx, doc_idx] = tfidf_value

        return tfidf_matrix.tocsr()

    def fit_transform(self, documents: List[str]) -> csr_matrix:
        self.fit(documents)
        return self.transform(documents)

    def get_feature_names(self) -> List[str]:
        if self.vocabulary_ is None:
            return []
        sorted_items = sorted(self.vocabulary_.items(), key=lambda x: x[1])
        return [trigram for trigram, idx in sorted_items]
