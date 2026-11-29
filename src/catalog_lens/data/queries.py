"""Example DuckDB SQL over the split parquet files. Run: python -m catalog_lens.data.queries"""
import duckdb

from catalog_lens.config import load_config

QUERIES = {
    "usage counts by gender": """
        SELECT gender, usage, COUNT(*) AS n FROM products GROUP BY ALL ORDER BY gender, n DESC""",
    "top 10 articleTypes": """
        SELECT articleType, COUNT(*) AS n FROM products GROUP BY 1 ORDER BY n DESC LIMIT 10""",
    "usage by season": """
        PIVOT (SELECT season, usage FROM products) ON usage USING COUNT(*) ORDER BY season""",
}


def main() -> None:
    data = load_config()["paths"]["data"]
    con = duckdb.connect()
    con.execute(f"CREATE VIEW products AS SELECT * FROM read_parquet('{data}/*.parquet')")
    for name, sql in QUERIES.items():
        print(f"\n== {name} ==")
        print(con.sql(sql))


if __name__ == "__main__":
    main()
