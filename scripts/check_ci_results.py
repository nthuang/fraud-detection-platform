"""Reject missing, empty, failed or skipped CI test reports."""
import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def check_report(path: Path) -> int:
    root = ET.parse(path).getroot()
    cases = list(root.iter('testcase'))
    if not cases:
        raise ValueError(f'{path}: no tests executed')
    bad = [case.get('name', '<unnamed>') for case in cases
           if any(case.find(tag) is not None for tag in ('skipped', 'failure', 'error'))]
    if bad:
        raise ValueError(f'{path}: tests skipped or unsuccessful: {", ".join(bad)}')
    print(f'{path}: {len(cases)} successful tests, no skips')
    return len(cases)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', nargs='+', type=Path)
    args = parser.parse_args()
    try:
        for report in args.reports:
            check_report(report)
    except (OSError, ET.ParseError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
