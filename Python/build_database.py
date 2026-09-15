from pathlib import Path
import duckdb


# Project locations
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "Data"
DATABASE_PATH = DATA_DIR / "thesis.duckdb"


# Every source file and its destination in DuckDB
FILES_TO_IMPORT = [
    {
        "path": DATA_DIR
        / "raw"
        / "entsoe_nl_offshore_wind_2025_raw.parquet",
        "schema": "raw",
        "table": "entsoe_nl_offshore_wind_2025",
    },
    {
        "path": DATA_DIR
        / "reference"
        / "wind_parks.csv",
        "schema": "reference",
        "table": "wind_parks",
    },
    {
        "path": DATA_DIR
        / "processed"
        / "nl_offshore_wind_2025_processed.parquet",
        "schema": "processed",
        "table": "nl_offshore_wind_2025",
    },
    {
        "path": DATA_DIR
        / "processed"
        / "offshore_wind_scenario_summary_2027.parquet",
        "schema": "processed",
        "table": "offshore_wind_scenario_summary_2027",
    },
    {
        "path": DATA_DIR
        / "processed"
        / "offshore_wind_scenarios_2027.parquet",
        "schema": "processed",
        "table": "offshore_wind_scenarios_2027",
    },
    {
        "path": DATA_DIR
        / "processed"
        / "wind_park_scenarios.parquet",
        "schema": "processed",
        "table": "wind_park_scenarios",
    },
    {
        "path": DATA_DIR
        / "processed"
        / "wind_parks.parquet",
        "schema": "processed",
        "table": "wind_parks",
    },
]


def sql_identifier(name: str) -> str:
    """Safely quote a DuckDB schema or table name."""
    return '"' + name.replace('"', '""') + '"'


def sql_path(path: Path) -> str:
    """Safely format a file path for a DuckDB SQL query."""
    return str(path.resolve()).replace("'", "''")


def import_file(
    connection: duckdb.DuckDBPyConnection,
    file_path: Path,
    schema: str,
    table: str,
) -> None:
    """Import one CSV or Parquet file as a permanent DuckDB table."""

    if not file_path.exists():
        raise FileNotFoundError(f"Could not find: {file_path}")

    schema_sql = sql_identifier(schema)
    table_sql = sql_identifier(table)
    file_path_sql = sql_path(file_path)

    connection.execute(
        f"CREATE SCHEMA IF NOT EXISTS {schema_sql}"
    )

    extension = file_path.suffix.lower()

    if extension == ".parquet":
        read_expression = (
            f"read_parquet('{file_path_sql}')"
        )

    elif extension == ".csv":
        read_expression = f"""
            read_csv_auto(
                '{file_path_sql}',
                header = true,
                sample_size = -1
            )
        """

    else:
        raise ValueError(
            f"Unsupported file type: {file_path.suffix}"
        )

    connection.execute(
        f"""
        CREATE OR REPLACE TABLE {schema_sql}.{table_sql} AS
        SELECT *
        FROM {read_expression}
        """
    )

    row_count = connection.execute(
        f"""
        SELECT COUNT(*)
        FROM {schema_sql}.{table_sql}
        """
    ).fetchone()[0]

    print(
        f"Imported {file_path.name} "
        f"into {schema}.{table}: {row_count:,} rows"
    )


def build_database() -> None:
    """Create or rebuild all configured DuckDB tables."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # DuckDB creates the database here if it does not exist.
    connection = duckdb.connect(str(DATABASE_PATH))

    try:
        for file_config in FILES_TO_IMPORT:
            import_file(
                connection=connection,
                file_path=file_config["path"],
                schema=file_config["schema"],
                table=file_config["table"],
            )

        print("\nTables currently in DuckDB:")

        tables = connection.execute(
            """
            SELECT schema_name, table_name
            FROM duckdb_tables()
            WHERE internal = false
            ORDER BY schema_name, table_name
            """
        ).fetchall()

        for schema_name, table_name in tables:
            print(f"  {schema_name}.{table_name}")

        print(f"\nDatabase saved at:\n{DATABASE_PATH.resolve()}")

    finally:
        connection.close()


if __name__ == "__main__":
    build_database()