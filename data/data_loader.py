import pandas as pd
import ast
from typing import List, Tuple, Dict, Any


def safe_parse_list_field(field: str) -> List[str]:
    if not isinstance(field, str):
        return []
    if not field.strip():
        return []
    try:
        parsed = ast.literal_eval(field)
        if isinstance(parsed, list):
            return parsed
        else:
            return []
    except (ValueError, SyntaxError):
        return []


def load_products_csv(csv_path: str) -> Tuple[pd.DataFrame, List[str]]:
    df = pd.read_csv(csv_path)
    product_names = []
    for name in df['name']:
        if pd.isna(name):
            product_names.append("")
        else:
            product_names.append(str(name))
    return df, product_names


class ProductIndex:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.product_names = []
        for name in df['name']:
            if pd.isna(name):
                self.product_names.append("")
            else:
                self.product_names.append(str(name))

    def get_product_by_idx(self, idx: int) -> Dict[str, Any]:
        if idx < 0 or idx >= len(self.df):
            return {"name": "", "description": ""}

        row = self.df.iloc[idx]
        name = row['name'] if not pd.isna(row['name']) else ""
        description = ""

        if 'description' in row and not pd.isna(row['description']):
            desc_field = row['description']
            if isinstance(desc_field, str):
                parsed_desc = safe_parse_list_field(desc_field)
                if parsed_desc:
                    description = ' '.join(parsed_desc)
                else:
                    description = desc_field

        if not description and 'fulldescription' in row and not pd.isna(row['fulldescription']):
            fulldesc_field = row['fulldescription']
            if isinstance(fulldesc_field, str):
                parsed_fulldesc = safe_parse_list_field(fulldesc_field)
                if parsed_fulldesc:
                    description = ' '.join(parsed_fulldesc[:3])
                else:
                    description = fulldesc_field[:200]

        return {
            "name": str(name),
            "description": description,
            "classification": row.get('Classification', '') if 'Classification' in row else ''
        }

    def get_total_products(self) -> int:
        return len(self.df)

    def get_all_names(self) -> List[str]:
        return self.product_names
