import os
from typing import Tuple
from lsa.lsa_model import LSAModel
from lsa.preprocessing import CharacterTrigramTFIDF, normalize_text
from data.data_loader import load_products_csv, ProductIndex


def build_search_index(
    csv_path: str,
    k: int = 10,
    cache_dir: str = 'cache'
) -> Tuple[LSAModel, CharacterTrigramTFIDF, ProductIndex]:
    print(f"Loading products from {csv_path}...")
    df, product_names = load_products_csv(csv_path)
    print(f"Loaded {len(product_names)} products")

    product_index = ProductIndex(df)

    print("Normalizing product names...")
    normalized_names = [normalize_text(name) for name in product_names]

    print("Building character trigram TF-IDF matrix...")
    vectorizer = CharacterTrigramTFIDF(min_df=2, max_df=0.8)
    tfidf_matrix = vectorizer.fit_transform(normalized_names)

    print(f"Vocabulary size: {len(vectorizer.vocabulary_)} trigrams")
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")

    print(f"Training LSA model with k={k} dimensions...")
    lsa_model = LSAModel(k=k)
    lsa_model.fit(tfidf_matrix)

    print(f"LSA model trained successfully")
    print(f"Document embeddings shape: {lsa_model.document_embeddings_normalized.shape}")

    return lsa_model, vectorizer, product_index
