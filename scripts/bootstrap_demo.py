"""Initialize the isolated demo database, artifacts, replay, queues and monitoring."""
import os
from pathlib import Path
from fraud_detection.demo import prepare_bundle, seed_bundle
from init_database import main as migrate


def main():
    # This entrypoint is intentionally restricted to the dedicated Compose service.
    dsn = os.environ.get('FRAUD_DATABASE_URL','')
    if os.getenv('FRAUD_DEMO_MODE') != '1' or not dsn.endswith('@db:5432/fraud_demo') or os.getenv('FRAUD_PROJECT_ROOT') != '/demo/bundle':
        raise SystemExit('Use compose.demo.yaml; refusing to seed a non-demo database or path.')
    migrate()
    root = prepare_bundle(Path('/demo'))
    checkpoint, report = seed_bundle(root, dsn)
    print(f"DEMO READY: {checkpoint['scored_rows']} scored synthetic rows; {len(report['windows'])} windows; {len(report['alerts'])} alerts.")


if __name__ == '__main__': main()
