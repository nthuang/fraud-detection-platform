import argparse
import json
from uuid import uuid4
import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    args = parser.parse_args()
    stream = 'smoke-'+uuid4().hex
    with httpx.Client(base_url=args.url, timeout=60) as client:
        for route in ('/ready','/database/ready'):
            client.get(route).raise_for_status()
        def send(step, ident, amount=100., expected=200):
            resp = client.post('/transactions/score',json={'stream_id':stream,'transaction_id':ident,'step':step,'type':'TRANSFER','amount':amount,'nameDest':'Cdemo'})
            if resp.status_code != expected:
                raise RuntimeError(f'Expected {expected}, got {resp.status_code}: {resp.text}')
            return resp.json()
        a = send(1,'tx1'); b = send(1,'tx2',200.)
        c = send(2,'tx3',300.)
        assert a['features']['recipient_prior_count'] == b['features']['recipient_prior_count'] == 0
        assert c['features']['recipient_prior_count'] == 2
        assert c['features']['recipient_prior_total'] == 300
        assert c['features']['recipient_prior_mean'] == 150
        assert c['features']['amount_to_recipient_mean'] == 2
        assert send(1,'tx1') == dict(a,replayed=True)
        send(1,'tx1',999.,expected=409)
        send(1,'late',expected=409)
        direct = client.post('/predict',json=c['features']); direct.raise_for_status()
        assert direct.json() == c['prediction']
        print(json.dumps(c,indent=2))
        print('PASS: same-hour exclusion, next-hour history, exact retry, conflict, and prediction parity.')
        print(f'Synthetic demo stream retained in database: {stream}')


if __name__ == '__main__':
    main()
