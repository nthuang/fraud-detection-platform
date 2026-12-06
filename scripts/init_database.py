"""Apply the initial schema explicitly; never drop or reset existing data."""
import os
from pathlib import Path
import psycopg


def main():
    dsn = os.environ.get('FRAUD_DATABASE_URL')
    if not dsn:
        raise SystemExit('Set FRAUD_DATABASE_URL first.')
    schema_dir = Path(__file__).resolve().parents[1] / 'sql'
    with psycopg.connect(dsn, connect_timeout=5) as conn:
        for schema in sorted(schema_dir.glob("[0-9][0-9][0-9]_*.sql")):
            conn.execute(schema.read_text())
    print('Database schema initialized.')


if __name__ == '__main__':
    main()
