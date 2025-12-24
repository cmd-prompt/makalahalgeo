import math
from typing import List, Tuple, Dict, Any


class SearchResultsPaginator:
    def __init__(self, results: List[Tuple[int, float, Dict[str, Any]]], page_size: int = 10):
        self.results = results
        self.page_size = page_size
        self.current_page = 0
        self.total_pages = math.ceil(len(results) / page_size) if len(results) > 0 else 0

    def get_current_page(self) -> List[Tuple[int, float, Dict[str, Any]]]:
        if self.total_pages == 0:
            return []
        start_idx = self.current_page * self.page_size
        end_idx = min(start_idx + self.page_size, len(self.results))
        return self.results[start_idx:end_idx]

    def next_page(self) -> bool:
        if self.current_page < self.total_pages - 1:
            self.current_page += 1
            return True
        return False

    def prev_page(self) -> bool:
        if self.current_page > 0:
            self.current_page -= 1
            return True
        return False

    def display_page(self, query: str = ""):
        if self.total_pages == 0:
            print("No results found.")
            return

        if query:
            print(f'SEARCH RESULTS: "{query}"')
        print(f"Found {len(self.results)} matching products (Page {self.current_page + 1} of {self.total_pages})")

        current_results = self.get_current_page()

        for i, (idx, score, product) in enumerate(current_results, start=1):
            result_num = self.current_page * self.page_size + i

            print(f"{result_num}. {product['name']}")
            print(f"   Score: {score:.4f}")

            description = product.get('description', '')
            if description:
                if len(description) > 150:
                    description = description[:147] + "..."
                print(f"   Description: {description}")

            classification = product.get('classification', '')
            if classification:
                print(f"   Category: {classification}")

            print()

        print("=" * 60)

        nav_options = []
        if self.current_page > 0:
            nav_options.append("[p]revious")
        if self.current_page < self.total_pages - 1:
            nav_options.append("[n]ext")
        nav_options.append("[s]earch")
        nav_options.append("[q]uit")

        print("Commands: " + " | ".join(nav_options))
        print("=" * 60 + "\n")


def main(search_engine):
    print(f"Indexed {search_engine.get_total_products()} products")
    print("Type 'help' for commands, 'quit' to exit")

    current_paginator = None
    current_query = ""

    while True:
        if current_paginator is None:
            user_input = input("Enter search query (or 'quit' to exit): ").strip()
        else:
            user_input = input("Command: ").strip().lower()

        if not user_input:
            continue

        if user_input in ['quit', 'q', 'exit']:
            break

        if user_input == 'help':
            print("\nAvailable commands:")
            print("  - Type a search query to search for products")
            print("  - 'n' or 'next' - Go to next page of results")
            print("  - 'p' or 'prev' - Go to previous page")
            print("  - 's' or 'search' - Start a new search")
            print("  - 'q' or 'quit' - Exit the program")
            print()
            continue

        if current_paginator is not None:
            if user_input in ['n', 'next']:
                if current_paginator.next_page():
                    current_paginator.display_page(current_query)
                else:
                    print("Already at the last page.")
                continue

            if user_input in ['p', 'prev', 'previous']:
                if current_paginator.prev_page():
                    current_paginator.display_page(current_query)
                else:
                    print("Already at the first page.")
                continue

            if user_input in ['s', 'search']:
                current_paginator = None
                current_query = ""
                print()
                continue

        query = user_input if current_paginator is None else user_input

        if query in ['n', 'next', 'p', 'prev', 'previous', 's', 'search']:
            continue

        print(f"\nSearching for: '{query}'...")

        results = search_engine.search(query, top_k=100, min_similarity=0.1)

        current_paginator = SearchResultsPaginator(results, page_size=10)
        current_query = query

        current_paginator.display_page(current_query)
