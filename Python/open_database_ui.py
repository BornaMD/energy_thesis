from pathlib import Path
import duckdb


PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_ROOT / "Data" / "thesis.duckdb"


def open_database_ui() -> None:
    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            "The database does not exist yet. "
            "Run build_database.py first."
        )

    connection = duckdb.connect(str(DATABASE_PATH))

    print(f"Opening database:\n{DATABASE_PATH.resolve()}")
    print("DuckDB UI: http://localhost:4213")
    print("Leave this program running while using the UI.")

    connection.execute("CALL start_ui()")

    try:
        input("\nPress Enter to close DuckDB and stop the UI...")
    finally:
        connection.close()


if __name__ == "__main__":
    open_database_ui()