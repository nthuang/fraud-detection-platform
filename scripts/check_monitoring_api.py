"""Read-only HTTP smoke test for a persisted monitoring report."""
import argparse
import httpx


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stream',default='replay-test-v1')
    p.add_argument('--base-url',default='http://127.0.0.1:8000')
    args=p.parse_args()
    with httpx.Client(base_url=args.base_url,timeout=30) as c:
        def get(path):
            r=c.get(f'/monitoring/{args.stream}/{path}');r.raise_for_status();return r.json()
        s=get('summary'); w=get('windows'); d=get('drift'); a=get('alerts')
        assert s['aggregate']['transactions']==sum(x['metrics']['transactions'] for x in w['windows'])
        assert len(d)==14 and s['alert_count']==len(a)
        assert s['scored_rows']==s['aggregate']['transactions']
        print(f"transactions={s['scored_rows']:,} fixed_windows={len(w['windows'])} rolling_windows={len(w['rolling'])} alerts={len(a)}")
    print('PASS: monitoring summary, windows, drift and alerts.')


if __name__=='__main__':main()
