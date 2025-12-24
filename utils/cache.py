import os
import pickle
import json
from typing import Tuple
from datetime import datetime


def save_search_index(lsa_model, vectorizer, product_index, cache_dir: str):
    os.makedirs(cache_dir, exist_ok=True)
    print(f"Saving search index to {cache_dir}...")

    lsa_model_dir = os.path.join(cache_dir, 'lsa_model')
    lsa_model.save(lsa_model_dir)
    print(f"  - LSA model saved to {lsa_model_dir}")

    vectorizer_path = os.path.join(cache_dir, 'vectorizer.pkl')
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"  - Vectorizer saved to {vectorizer_path}")

    product_index_path = os.path.join(cache_dir, 'product_index.pkl')
    with open(product_index_path, 'wb') as f:
        pickle.dump(product_index, f)
    print(f"  - Product index saved to {product_index_path}")

    metadata = {
        'timestamp': datetime.now().isoformat(),
        'k': lsa_model.k,
        'n_products': product_index.get_total_products(),
        'vocab_size': len(vectorizer.vocabulary_) if vectorizer.vocabulary_ else 0
    }

    metadata_path = os.path.join(cache_dir, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  - Metadata saved to {metadata_path}")



def load_search_index(cache_dir: str):
    print(f"Loading search index from {cache_dir}...")
    from lsa.lsa_model import LSAModel

    try:
        lsa_model_dir = os.path.join(cache_dir, 'lsa_model')
        if not os.path.exists(lsa_model_dir):
            raise FileNotFoundError(f"LSA model directory not found: {lsa_model_dir}")

        metadata_path = os.path.join(cache_dir, 'metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            k = metadata.get('k', 100)
        else:
            k = 100

        lsa_model = LSAModel(k=k)
        lsa_model.load(lsa_model_dir)
        print(f"  - LSA model loaded from {lsa_model_dir}")

        vectorizer_path = os.path.join(cache_dir, 'vectorizer.pkl')
        if not os.path.exists(vectorizer_path):
            raise FileNotFoundError(f"Vectorizer file not found: {vectorizer_path}")

        with open(vectorizer_path, 'rb') as f:
            vectorizer = pickle.load(f)
        print(f"  - Vectorizer loaded from {vectorizer_path}")

        product_index_path = os.path.join(cache_dir, 'product_index.pkl')
        if not os.path.exists(product_index_path):
            raise FileNotFoundError(f"Product index file not found: {product_index_path}")

        with open(product_index_path, 'rb') as f:
            product_index = pickle.load(f)
        print(f"  - Product index loaded from {product_index_path}")

        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

        return lsa_model, vectorizer, product_index

    except Exception as e:
        print(f"Error loading cache: {str(e)}")
        raise


def is_cache_valid(cache_dir: str, csv_path: str) -> bool:
    if not os.path.exists(cache_dir):
        return False

    required_files = [
        os.path.join(cache_dir, 'lsa_model', 'U_k.npy'),
        os.path.join(cache_dir, 'vectorizer.pkl'),
        os.path.join(cache_dir, 'product_index.pkl'),
        os.path.join(cache_dir, 'metadata.json')
    ]

    for file_path in required_files:
        if not os.path.exists(file_path):
            return False

    if not os.path.exists(csv_path):
        return True

    csv_mtime = os.path.getmtime(csv_path)
    metadata_path = os.path.join(cache_dir, 'metadata.json')
    cache_mtime = os.path.getmtime(metadata_path)

    return cache_mtime > csv_mtime


def clear_cache(cache_dir: str):
    import shutil
    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
        print(f"Cache cleared: {cache_dir}")
    else:
        print(f"Cache directory does not exist: {cache_dir}")
