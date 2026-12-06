"""Bounded-memory, checkpointed offline replay. No labels enter model features."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import re
import time
import numpy as np
import pandas as pd
from .features import RAW_COLUMNS, validate_raw, validate_features
from .stateful import Conflict


@dataclass(frozen=True)
class ReplaySpec:
    stream_id: str
    source_sha256: str
    model_version: str
    start_step: int = 595
    end_step: int = 743

    def __post_init__(self):
        if not re.fullmatch(r'replay-[A-Za-z0-9_-]{1,121}', self.stream_id):
            raise ValueError('Use a stream ID beginning replay- (max 128 characters)')
        if not re.fullmatch(r'[0-9a-f]{64}', self.source_sha256):
            raise ValueError('Expected a SHA-256 source fingerprint')
        if not 1 <= self.start_step <= self.end_step <= 32767:
            raise ValueError('Invalid replay step range')


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validated_chunk(frame: pd.DataFrame) -> pd.DataFrame:
    raw = validate_raw(frame).reset_index(drop=True)
    raw['type'] = raw.type.astype(str)
    raw['nameDest'] = raw.nameDest.astype(str)
    if not raw.step.is_monotonic_increasing:
        raise ValueError('Raw Parquet is not chronological; sort upstream before replay')
    labels = frame['isFraud'].reset_index(drop=True)
    if not labels.isin([0, 1]).all():
        raise ValueError('Invalid replay outcome labels')
    raw['isFraud'] = labels.astype('int8')
    return raw


def source_batches(path: Path, batch_size: int, skip: int = 0):
    """Yield absolute row offsets; skip committed rows even if batch size changes."""
    import pyarrow.parquet as pq
    if batch_size < 1 or skip < 0:
        raise ValueError('Invalid batch size or checkpoint')
    offset = 0
    previous_step = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=[*RAW_COLUMNS, 'isFraud']):
        n = batch.num_rows
        if offset + n <= skip:
            offset += n
            continue
        start = max(0, skip - offset)
        df = validated_chunk(batch.slice(start).to_pandas())
        if int(df.step.iloc[0]) < previous_step:
            raise ValueError('Raw Parquet batches are not chronological')
        previous_step = int(df.step.iloc[-1])
        yield offset + start, df
        offset += n
    if offset < skip:
        raise Conflict('Checkpoint exceeds source row count')


def replay_segments(frame: pd.DataFrame, start_step: int, end_step: int):
    """History may span hours; scoring segments must contain exactly one hour."""
    if not frame.step.is_monotonic_increasing:
        raise ValueError('Input must be chronological')
    history = frame[frame.step < start_step]
    if len(history):
        yield False, history
    for _, group in frame[(frame.step >= start_step) & (frame.step <= end_step)].groupby('step', sort=False, observed=True):
        yield True, group


def features_for_hour(raw: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Vectorized feature construction with one prior aggregate per recipient."""
    if raw.empty or raw.step.nunique() != 1:
        raise ValueError('Scoring batch must contain exactly one hour')
    step = int(raw.step.iloc[0])
    out = raw[['type', 'amount', 'nameDest']].merge(history, on='nameDest', how='left', validate='many_to_one', sort=False)
    out['recipient_prior_count'] = out['count'].fillna(0).astype('int64')
    out['recipient_prior_total'] = out['total'].fillna(0.).astype(float)
    if ((out['last_step'].notna()) & (out['last_step'] >= step)).any():
        raise ValueError('History contains current or future hour')
    if ((out.recipient_prior_count > 0) != out.last_step.notna()).any():
        raise ValueError('History count and last step disagree')
    out['recipient_prior_mean'] = out.recipient_prior_total / out.recipient_prior_count.replace(0, np.nan)
    out['recipient_hours_since_last'] = step - out.last_step.astype(float)
    out['recipient_is_new'] = (out.recipient_prior_count == 0).astype('int8')
    out['amount_to_recipient_mean'] = out.amount / out.recipient_prior_mean.replace(0, np.nan)
    out['log_amount'] = np.log1p(out.amount)
    out['recipient_is_merchant'] = out.nameDest.str.startswith('M').astype('int8')
    angle = 2 * np.pi * ((step - 1) % 24) / 24
    out['hour_sin'], out['hour_cos'] = np.sin(angle), np.cos(angle)
    return validate_features(out)


def json_records(frame: pd.DataFrame) -> list[dict]:
    return frame.astype(object).where(frame.notna(), None).to_dict('records')


class ReplayRepository:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def connect(self):
        import psycopg
        return psycopg.connect(self.dsn, connect_timeout=5, options='-c statement_timeout=120000 -c lock_timeout=15000')

    def initialize(self, spec: ReplaySpec):
        with self.connect() as conn:
            conn.execute('INSERT INTO fraud_platform.streams (stream_id,model_version) VALUES (%s,%s) ON CONFLICT DO NOTHING', (spec.stream_id,spec.model_version))
            version, watermark = conn.execute('SELECT model_version,max_step FROM fraud_platform.streams WHERE stream_id=%s FOR UPDATE', (spec.stream_id,)).fetchone()
            if version != spec.model_version:
                raise Conflict('Replay stream model mismatch')
            exists = conn.execute('SELECT 1 FROM fraud_platform.replay_checkpoints WHERE stream_id=%s',(spec.stream_id,)).fetchone()
            if not exists and watermark != 0:
                raise Conflict('Cannot adopt an existing scored stream')
            conn.execute('''INSERT INTO fraud_platform.replay_checkpoints (stream_id,source_sha256,start_step,end_step)
                VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING''', (spec.stream_id,spec.source_sha256,spec.start_step,spec.end_step))
            return self._checkpoint(conn,spec)

    @staticmethod
    def _checkpoint(conn,spec):
        from psycopg.rows import dict_row
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute('SELECT * FROM fraud_platform.replay_checkpoints WHERE stream_id=%s FOR UPDATE',(spec.stream_id,))
            cp = cur.fetchone()
        if cp is None or (cp['source_sha256'],cp['start_step'],cp['end_step']) != (spec.source_sha256,spec.start_step,spec.end_step):
            raise Conflict('Replay source or step range changed; choose a new stream')
        return cp

    def commit_batch(self,spec: ReplaySpec,offset: int,raw: pd.DataFrame,score: bool,predict):
        """Commit history, scores, outcomes and checkpoint together or roll all back."""
        from psycopg.types.json import Jsonb
        raw = validated_chunk(raw)
        if raw.empty:
            raise ValueError('Empty batch')
        lo,hi = int(raw.step.iloc[0]),int(raw.step.iloc[-1])
        if (score and not (lo == hi and spec.start_step <= lo <= spec.end_step)) or (not score and hi >= spec.start_step):
            raise ValueError('Batch crosses replay phase boundary')
        with self.connect() as conn:
            version,watermark = conn.execute('SELECT model_version,max_step FROM fraud_platform.streams WHERE stream_id=%s FOR UPDATE',(spec.stream_id,)).fetchone()
            cp = self._checkpoint(conn,spec)
            if version != spec.model_version or cp['completed'] or cp['next_row'] != offset or lo < watermark:
                raise Conflict('Replay checkpoint advanced, stream complete, or model/order mismatch; restart from checkpoint')
            conn.execute('CREATE TEMP TABLE replay_input (source_row bigint, step integer, transaction_type text, amount double precision, recipient_id text) ON COMMIT DROP')
            with conn.cursor().copy('COPY replay_input FROM STDIN') as copy:
                for i,row in enumerate(raw.itertuples(index=False)):
                    copy.write_row((offset+i,int(row.step),str(row.type),float(row.amount),str(row.nameDest)))
            if score:
                records = conn.execute('''SELECT r.recipient_id, COALESCE(SUM(h.tx_count),0), COALESCE(SUM(h.amount_total),0), MAX(h.step)
                    FROM (SELECT DISTINCT recipient_id FROM replay_input) r LEFT JOIN fraud_platform.recipient_hour h
                    ON h.stream_id=%s AND h.recipient_id=r.recipient_id AND h.step < %s GROUP BY r.recipient_id''',(spec.stream_id,lo)).fetchall()
                history = pd.DataFrame([(name,int(count),float(total),last) for name,count,total,last in records],columns=['nameDest','count','total','last_step'])
                features = features_for_hour(raw,history)
                predictions = predict(features)
                if len(predictions) != len(raw):
                    raise ValueError('Predictor returned wrong row count')
                frows, prows = json_records(features),json_records(predictions)
                with conn.cursor().copy('COPY fraud_platform.transactions (stream_id,transaction_id,step,transaction_type,amount,recipient_id,features,prediction) FROM STDIN') as copy:
                    for i,row in enumerate(raw.itertuples(index=False)):
                        copy.write_row((spec.stream_id,f'row-{offset+i:012d}',int(row.step),str(row.type),float(row.amount),str(row.nameDest),Jsonb(frows[i]),Jsonb(prows[i])))
                # Ground truth is persisted separately only after prediction.
                with conn.cursor().copy('COPY fraud_platform.replay_outcomes (stream_id,transaction_id,source_row,is_fraud) FROM STDIN') as copy:
                    for i,label in enumerate(raw.isFraud):
                        copy.write_row((spec.stream_id,f'row-{offset+i:012d}',offset+i,int(label)))
            conn.execute('''INSERT INTO fraud_platform.recipient_hour AS h (stream_id,recipient_id,step,tx_count,amount_total)
                SELECT %s,recipient_id,step,COUNT(*),SUM(amount) FROM replay_input GROUP BY recipient_id,step
                ON CONFLICT (stream_id,recipient_id,step) DO UPDATE SET tx_count=h.tx_count+EXCLUDED.tx_count,amount_total=h.amount_total+EXCLUDED.amount_total''',(spec.stream_id,))
            conn.execute('UPDATE fraud_platform.streams SET max_step=%s WHERE stream_id=%s',(hi,spec.stream_id))
            conn.execute('UPDATE fraud_platform.replay_checkpoints SET next_row=next_row+%s,history_rows=history_rows+%s,scored_rows=scored_rows+%s WHERE stream_id=%s',(len(raw),0 if score else len(raw),len(raw) if score else 0,spec.stream_id))
            return self._checkpoint(conn,spec)

    def finish(self,spec,offset):
        with self.connect() as conn:
            conn.execute('SELECT 1 FROM fraud_platform.streams WHERE stream_id=%s FOR UPDATE',(spec.stream_id,))
            cp = self._checkpoint(conn,spec)
            if cp['next_row'] != offset or not cp['scored_rows']:
                raise Conflict('Checkpoint changed or requested period contains no scored transactions')
            conn.execute('UPDATE fraud_platform.replay_checkpoints SET completed=true WHERE stream_id=%s',(spec.stream_id,))
            return self._checkpoint(conn,spec)


def run_replay(repo,spec,path,predict,batch_size=50000,stop_after_batches=None,hour_delay=0.,progress=print):
    if not 1 <= batch_size <= 100000 or hour_delay < 0 or (stop_after_batches is not None and stop_after_batches < 1):
        raise ValueError('Invalid replay controls')
    cp = repo.initialize(spec)
    if cp['completed']:
        return cp
    start = time.perf_counter(); initial = cp['next_row']; batches = 0; last_scored_hour = None
    for offset,frame in source_batches(path,batch_size,initial):
        for score,segment in replay_segments(frame,spec.start_step,spec.end_step):
            if score:
                hour = int(segment.step.iloc[0])
                if last_scored_hour is not None and hour != last_scored_hour and hour_delay:
                    time.sleep(hour_delay)
                last_scored_hour = hour
            cp = repo.commit_batch(spec,offset+int(segment.index[0]),segment,score,predict)
            batches += 1
            if batches % 10 == 0 or score:
                elapsed=max(time.perf_counter()-start,1e-9)
                progress(f"history={cp['history_rows']:,} scored={cp['scored_rows']:,} step={int(segment.step.iloc[-1])} rows/s={(cp['next_row']-initial)/elapsed:,.0f}")
            if stop_after_batches is not None and batches >= stop_after_batches:
                return cp
        if int(frame.step.iloc[-1]) > spec.end_step:
            break
    return repo.finish(spec,cp['next_row'])
