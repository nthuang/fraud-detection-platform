"""Initialize historical state and replay an immutable PaySim Parquet source."""
import argparse
import json
import os
from pathlib import Path
from fraud_detection.api import load_service
from fraud_detection.replay import ReplaySpec, ReplayRepository, fingerprint, run_replay


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stream',default='replay-test-v1')
    p.add_argument('--source',type=Path,default=Path('data/raw/paysim.parquet'))
    p.add_argument('--start-step',type=int,default=595)
    p.add_argument('--end-step',type=int,default=743)
    p.add_argument('--batch-size',type=int,default=50000)
    p.add_argument('--stop-after-batches',type=int)
    p.add_argument('--hour-delay',type=float,default=0.)
    args=p.parse_args()
    dsn=os.environ.get('FRAUD_DATABASE_URL')
    if not dsn: p.error('Set FRAUD_DATABASE_URL first')
    if not args.source.is_file(): p.error('Missing raw Parquet source')
    svc=load_service(Path.cwd())
    print('Fingerprinting raw source...',flush=True)
    spec=ReplaySpec(args.stream,fingerprint(args.source),svc.model_version,args.start_step,args.end_step)
    cp=run_replay(ReplayRepository(dsn),spec,args.source,svc.predictor.predict,args.batch_size,args.stop_after_batches,args.hour_delay,progress=lambda msg: print(msg,flush=True))
    print(json.dumps(cp,indent=2))
    print('Replay complete.' if cp['completed'] else 'Replay paused at committed checkpoint. Rerun with the same stream and source to resume.')


if __name__=='__main__': main()
