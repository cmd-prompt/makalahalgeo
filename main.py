import os
import sys

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from lsa.train import build_search_index
from search.search_engine import ProductSearchEngine
from utils.cache import save_search_index, load_search_index, is_cache_valid
from cli.product_search_cli import main as cli_main


def main():
    csv_path = os.path.join(project_root, 'productsclassified.csv')
    cache_dir = os.path.join(project_root, 'cache')
    k = 10



 
    use_cache = is_cache_valid(cache_dir, csv_path)

    if use_cache:
        print()
        try:
            lsa_model, vectorizer, product_index = load_search_index(cache_dir)
        except Exception as e:
            print(f"\nError loading cache: {str(e)}")
            print("Rebuilding search index...\n")
            use_cache = False

    if not use_cache:

        try:
            lsa_model, vectorizer, product_index = build_search_index(
                csv_path,
                k=k,
                cache_dir=cache_dir
            )

            print("\nCaching")
            save_search_index(lsa_model, vectorizer, product_index, cache_dir)

        except Exception as e:
            print(f"\nError building search index: {str(e)}")
            import traceback
            traceback.print_exc()
            return

    search_engine = ProductSearchEngine(lsa_model, vectorizer, product_index)


    try:
        cli_main(search_engine)
    except KeyboardInterrupt:
        print("\n\nSearch interrupted by user.")
    except Exception as e:
        print(f"\nError during search: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
