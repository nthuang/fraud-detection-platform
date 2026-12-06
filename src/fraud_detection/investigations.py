"""Retrospective, capacity-constrained queues; labels are never inputs to selection."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from decimal import Decimal
from collections import defaultdict
import math
from typing import Literal
from .stateful import Conflict
from .postgres import DatabaseUnavailable

Strategy = Literal['probability', 'expected_value']
Status = Literal['open', 'in_review', 'closed']
Disposition = Literal['suspected_fraud', 'cleared', 'inconclusive']


class NotFound(LookupError):
    pass


@dataclass(frozen=True)
class QueuePolicy:
    capacity_rate: float
    preventable_fraction: float
    investigation_cost: float
    decision_threshold: float

    def __post_init__(self):
        for value in (self.capacity_rate, self.preventable_fraction, self.decision_threshold):
            if not 0 <= value <= 1:
                raise ValueError('Invalid policy fraction')
        if not math.isfinite(self.investigation_cost) or self.investigation_cost < 0:
            raise ValueError('Invalid investigation cost')

    @classmethod
    def from_metadata(cls, metadata):
        if metadata.get('policy_frozen_before_test') is not True:
            raise ValueError('Expected frozen decision policy')
        return cls(float(metadata['maximum_policy_alert_rate']), float(metadata['preventable_fraud_fraction']),
                   float(metadata['investigation_cost']), float(metadata['decision_threshold']))


@dataclass(frozen=True)
class Candidate:
    transaction_id: str
    step: int
    amount: float
    probability: float
    eligible: bool

    def __post_init__(self):
        if not self.transaction_id or not 1 <= self.step <= 32767 or not math.isfinite(self.amount) or self.amount < 0 or not 0 <= self.probability <= 1:
            raise ValueError('Invalid candidate')
        if type(self.eligible) is not bool:
            raise ValueError('Invalid eligibility')


def plan_queue(candidates: list[Candidate], start: int, end: int, strategy: Strategy, policy: QueuePolicy):
    """Fixed, nonoverlapping 24-hour windows anchored at start; no carryover.

    Include all scored rows in the capacity denominator. Rank only eligible rows.
    Deterministic ties by chronological step and stable transaction ID.
    """
    if strategy not in ('probability', 'expected_value') or not 1 <= start <= end <= 32767:
        raise ValueError('Invalid strategy or period')
    by_window = defaultdict(list)
    seen = set()
    for c in candidates:
        if c.transaction_id in seen or not start <= c.step <= end:
            raise ValueError('Duplicate or out-of-period candidate')
        if c.eligible != (c.probability >= policy.decision_threshold):
            raise ValueError('Stored eligibility disagrees with frozen threshold')
        seen.add(c.transaction_id)
        by_window[start + ((c.step - start)//24)*24].append(c)
    windows, cases = [], []
    for first in range(start, end+1, 24):
        rows = by_window[first]
        eligible = [c for c in rows if c.eligible]
        capacity = int(Decimal(str(policy.capacity_rate)) * len(rows))
        def score(c):
            return c.probability if strategy == 'probability' else c.probability * c.amount * policy.preventable_fraction
        ordered = sorted(eligible, key=lambda c: (-score(c), c.step, c.transaction_id))[:capacity]
        windows.append(dict(start_step=first, end_step=min(first+23,end), transactions=len(rows), eligible=len(eligible), capacity=capacity, selected=len(ordered)))
        cases.extend(dict(transaction_id=c.transaction_id, window_start=first, priority_rank=i, priority_score=score(c)) for i,c in enumerate(ordered,1))
    return windows,cases


def validate_transition(previous: Status, new: Status, disposition: Disposition | None):
    if (previous,new) not in {('open','in_review'),('in_review','closed')}:
        raise Conflict('Invalid case transition')
    if (new == 'closed') != (disposition is not None) or (disposition is not None and disposition not in ('suspected_fraud','cleared','inconclusive')):
        raise Conflict('Closing requires a valid disposition; other transitions forbid it')


def evaluation_metrics(total, fraud_count, selected, detected, total_fraud_amount, captured, policy: QueuePolicy):
    """Retrospective simulation metrics, never actual recoveries or analyst labels."""
    cost = selected * policy.investigation_cost + (total_fraud_amount - captured) * policy.preventable_fraction
    return dict(transactions=total, fraud_count=fraud_count, selected=selected, true_positives=detected,
                false_positives=selected-detected, alert_rate=selected/total if total else None,
                precision=detected/selected if selected else None, recall=detected/fraud_count if fraud_count else None,
                total_fraud_amount=total_fraud_amount, detected_fraud_amount=captured,
                fraud_value_captured=captured/total_fraud_amount if total_fraud_amount else None,
                hypothetical_total_cost=cost, hypothetical_savings=total_fraud_amount*policy.preventable_fraction-cost,
                evaluation_kind='retrospective_synthetic')


class InvestigationRepository:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def connect(self):
        try:
            import psycopg
            from psycopg.rows import dict_row
            return psycopg.connect(self.dsn, connect_timeout=5, row_factory=dict_row,
                                   options='-c statement_timeout=60000 -c lock_timeout=10000')
        except Exception as exc:
            raise DatabaseUnavailable('Database connection unavailable') from exc

    @staticmethod
    def _run(conn, stream, strategy):
        row = conn.execute('SELECT * FROM fraud_platform.investigation_runs WHERE stream_id=%s AND strategy=%s',(stream,strategy)).fetchone()
        if row is None:
            raise NotFound('Investigation run not found')
        return row

    def build(self, stream, strategy, policy: QueuePolicy, model_version):
        """Build once per stream/strategy, atomically; exact reruns are no-ops."""
        with self.connect() as conn:
            s = conn.execute('SELECT model_version FROM fraud_platform.streams WHERE stream_id=%s FOR UPDATE',(stream,)).fetchone()
            cp = conn.execute('SELECT * FROM fraud_platform.replay_checkpoints WHERE stream_id=%s',(stream,)).fetchone()
            if not s or not cp or not cp['completed']:
                raise Conflict('Require a completed replay stream')
            if s['model_version'] != model_version:
                raise Conflict('Replay model version differs from current artifact')
            existing = conn.execute('SELECT * FROM fraud_platform.investigation_runs WHERE stream_id=%s AND strategy=%s',(stream,strategy)).fetchone()
            if existing:
                if existing['model_version'] != model_version or any(existing[k] != v for k,v in asdict(policy).items()):
                    raise Conflict('Existing queue has a different policy; do not overwrite cases')
                return {'created':False, **self._summary(conn,stream,strategy)}
            # No join to replay_outcomes during selection.
            rows = conn.execute('''SELECT transaction_id,step,amount,(prediction->>'fraud_probability')::double precision AS probability,
                (prediction->>'requires_investigation')::boolean AS eligible FROM fraud_platform.transactions WHERE stream_id=%s''',(stream,)).fetchall()
            if len(rows) != cp['scored_rows']:
                raise Conflict('Scored row count differs from completed checkpoint')
            windows,cases = plan_queue([Candidate(**r) for r in rows],cp['start_step'],cp['end_step'],strategy,policy)
            conn.execute('''INSERT INTO fraud_platform.investigation_runs (stream_id,strategy,model_version,capacity_rate,preventable_fraction,investigation_cost,decision_threshold)
                VALUES (%s,%s,%s,%s,%s,%s,%s)''',(stream,strategy,model_version,policy.capacity_rate,policy.preventable_fraction,policy.investigation_cost,policy.decision_threshold))
            with conn.cursor().copy('COPY fraud_platform.investigation_windows (stream_id,strategy,start_step,end_step,transactions,eligible,capacity,selected) FROM STDIN') as copy:
                for w in windows:
                    copy.write_row((stream,strategy,w['start_step'],w['end_step'],w['transactions'],w['eligible'],w['capacity'],w['selected']))
            with conn.cursor().copy('COPY fraud_platform.investigation_cases (stream_id,strategy,transaction_id,window_start,priority_rank,priority_score) FROM STDIN') as copy:
                for c in cases:
                    copy.write_row((stream,strategy,c['transaction_id'],c['window_start'],c['priority_rank'],c['priority_score']))
            return {'created':True, **self._summary(conn,stream,strategy)}

    def _summary(self,conn,stream,strategy):
        run = self._run(conn,stream,strategy)
        windows = conn.execute('SELECT start_step,end_step,transactions,eligible,capacity,selected FROM fraud_platform.investigation_windows WHERE stream_id=%s AND strategy=%s ORDER BY start_step',(stream,strategy)).fetchall()
        counts = conn.execute('SELECT status,count(*) AS count FROM fraud_platform.investigation_cases WHERE stream_id=%s AND strategy=%s GROUP BY status',(stream,strategy)).fetchall()
        return {'run':run,'windows':windows,'status_counts':{k:next((r['count'] for r in counts if r['status']==k),0) for k in ('open','in_review','closed')},
                'totals':{k:sum(w[k] for w in windows) for k in ('transactions','eligible','capacity','selected')}}

    def summary(self,stream,strategy):
        with self.connect() as conn:
            conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
            return self._summary(conn,stream,strategy)

    def list_cases(self,stream,strategy,status=None,limit=50,offset=0):
        with self.connect() as conn:
            self._run(conn,stream,strategy)
            return conn.execute('''SELECT c.*,t.step,t.transaction_type,t.amount,t.recipient_id,t.prediction FROM fraud_platform.investigation_cases c
                JOIN fraud_platform.transactions t USING(stream_id,transaction_id) WHERE c.stream_id=%s AND c.strategy=%s
                AND (%s::text IS NULL OR c.status=%s) ORDER BY c.window_start,c.priority_rank LIMIT %s OFFSET %s''',(stream,strategy,status,status,limit,offset)).fetchall()

    def case(self,stream,strategy,tx):
        with self.connect() as conn:
            row=conn.execute('''SELECT c.*,t.step,t.transaction_type,t.amount,t.recipient_id,t.features,t.prediction,r.model_version
                FROM fraud_platform.investigation_cases c JOIN fraud_platform.transactions t USING(stream_id,transaction_id)
                JOIN fraud_platform.investigation_runs r USING(stream_id,strategy)
                WHERE c.stream_id=%s AND c.strategy=%s AND c.transaction_id=%s''',(stream,strategy,tx)).fetchone()
            if row is None: raise NotFound('Case not found')
            return row

    def events(self,stream,strategy,tx):
        with self.connect() as conn:
            if not conn.execute('SELECT 1 FROM fraud_platform.investigation_cases WHERE stream_id=%s AND strategy=%s AND transaction_id=%s',(stream,strategy,tx)).fetchone():
                raise NotFound('Case not found')
            return conn.execute('SELECT * FROM fraud_platform.investigation_events WHERE stream_id=%s AND strategy=%s AND transaction_id=%s ORDER BY revision',(stream,strategy,tx)).fetchall()

    def update(self,stream,strategy,tx,*,expected_revision,new_status,disposition,actor,note):
        if not actor.strip() or not note.strip():
            raise ValueError('Actor and note must be nonblank')
        with self.connect() as conn:
            key=(stream,strategy,tx)
            row=conn.execute('SELECT * FROM fraud_platform.investigation_cases WHERE stream_id=%s AND strategy=%s AND transaction_id=%s FOR UPDATE',key).fetchone()
            if row is None: raise NotFound('Case not found')
            if row['revision'] != expected_revision: raise Conflict('Case revision changed; refresh before updating')
            validate_transition(row['status'],new_status,disposition)
            revision=expected_revision+1
            conn.execute('''INSERT INTO fraud_platform.investigation_events (stream_id,strategy,transaction_id,revision,previous_status,new_status,disposition,actor,note)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)''',(*key,revision,row['status'],new_status,disposition,actor,note))
            return conn.execute('''UPDATE fraud_platform.investigation_cases SET status=%s,disposition=%s,revision=%s,updated_at=now()
                WHERE stream_id=%s AND strategy=%s AND transaction_id=%s RETURNING *''',(new_status,disposition,revision,*key)).fetchone()

    def evaluate(self,stream,strategy):
        with self.connect() as conn:
            conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
            run=self._run(conn,stream,strategy)
            p=QueuePolicy(**{k:run[k] for k in QueuePolicy.__dataclass_fields__})
            r=conn.execute('''SELECT COUNT(*) AS total, COUNT(o.is_fraud) AS labeled, COUNT(*) FILTER(WHERE o.is_fraud=1) AS fraud_count,
                COUNT(c.transaction_id) AS selected, COUNT(c.transaction_id) FILTER(WHERE o.is_fraud=1) AS detected,
                COALESCE(SUM(t.amount) FILTER(WHERE o.is_fraud=1),0) AS total_fraud_amount,
                COALESCE(SUM(t.amount) FILTER(WHERE o.is_fraud=1 AND c.transaction_id IS NOT NULL),0) AS captured
                FROM fraud_platform.transactions t LEFT JOIN fraud_platform.replay_outcomes o USING(stream_id,transaction_id)
                LEFT JOIN fraud_platform.investigation_cases c ON c.stream_id=t.stream_id AND c.transaction_id=t.transaction_id AND c.strategy=%s WHERE t.stream_id=%s''',(strategy,stream)).fetchone()
            if r.pop('labeled') != r['total']: raise Conflict('Incomplete ground truth; cannot evaluate')
            return evaluation_metrics(**r,policy=p)
