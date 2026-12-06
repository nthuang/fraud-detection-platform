"""PostgreSQL repository. One transaction and stream lock per raw score."""
from __future__ import annotations
from .stateful import Transaction, RecipientHistory, Conflict, build_features


class DatabaseUnavailable(RuntimeError):
    pass


class PostgresRepository:
    def __init__(self, dsn: str):
        self.dsn = dsn

    def _connect(self):
        try:
            import psycopg
            return psycopg.connect(self.dsn, connect_timeout=5, options='-c statement_timeout=30000 -c lock_timeout=10000')
        except Exception as exc:
            raise DatabaseUnavailable('Database connection unavailable') from exc

    def ready(self) -> bool:
        try:
            with self._connect() as conn:
                return conn.execute("SELECT to_regclass('fraud_platform.streams') IS NOT NULL AND to_regclass('fraud_platform.transactions') IS NOT NULL AND to_regclass('fraud_platform.recipient_hour') IS NOT NULL").fetchone()[0]
        except Exception:
            return False

    def score(self, tx: Transaction, model_version: str, predict):
        if tx.stream_id.startswith("replay-"):
            raise Conflict("Replay stream IDs are reserved for the replay worker")
        try:
            import psycopg
        except ImportError as exc:
            raise DatabaseUnavailable('Database driver unavailable') from exc
        try:
            return self._score(tx, model_version, predict)
        except (psycopg.OperationalError, psycopg.errors.LockNotAvailable,
                psycopg.errors.QueryCanceled, psycopg.errors.UndefinedTable,
                psycopg.errors.InvalidSchemaName) as exc:
            raise DatabaseUnavailable('Database unavailable or schema not initialized') from exc

    def _score(self, tx: Transaction, model_version: str, predict):
        with self._connect() as conn:
            from psycopg.types.json import Jsonb
            conn.execute('INSERT INTO fraud_platform.streams (stream_id, model_version) VALUES (%s,%s) ON CONFLICT DO NOTHING', (tx.stream_id, model_version))
            version, watermark = conn.execute('SELECT model_version,max_step FROM fraud_platform.streams WHERE stream_id=%s FOR UPDATE', (tx.stream_id,)).fetchone()
            previous = conn.execute('SELECT step,transaction_type,amount,recipient_id,features,prediction FROM fraud_platform.transactions WHERE stream_id=%s AND transaction_id=%s', (tx.stream_id,tx.transaction_id)).fetchone()
            if previous is not None:
                if tuple(previous[:4]) != (tx.step,tx.type,tx.amount,tx.nameDest):
                    raise Conflict('Transaction ID already exists with different input')
                return self._result(tx, version, previous[4], previous[5], True)
            if version != model_version:
                raise Conflict('Stream belongs to another model version; use a new stream')
            if tx.step < watermark:
                raise Conflict('New transaction is older than stream watermark')
            count,total,last = conn.execute('SELECT COALESCE(SUM(tx_count),0), COALESCE(SUM(amount_total),0), MAX(step) FROM fraud_platform.recipient_hour WHERE stream_id=%s AND recipient_id=%s AND step < %s', (tx.stream_id,tx.nameDest,tx.step)).fetchone()
            features = build_features(tx, RecipientHistory(int(count),float(total),last))
            prediction = predict(features)
            conn.execute('INSERT INTO fraud_platform.transactions (stream_id,transaction_id,step,transaction_type,amount,recipient_id,features,prediction) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)', (tx.stream_id,tx.transaction_id,tx.step,tx.type,tx.amount,tx.nameDest,Jsonb(features),Jsonb(prediction)))
            conn.execute('''INSERT INTO fraud_platform.recipient_hour AS h (stream_id,recipient_id,step,tx_count,amount_total) VALUES (%s,%s,%s,1,%s)
                ON CONFLICT (stream_id,recipient_id,step) DO UPDATE SET tx_count=h.tx_count+1,amount_total=h.amount_total+EXCLUDED.amount_total''', (tx.stream_id,tx.nameDest,tx.step,tx.amount))
            conn.execute('UPDATE fraud_platform.streams SET max_step=GREATEST(max_step,%s) WHERE stream_id=%s', (tx.step,tx.stream_id))
            # Context manager commits before caller receives result; failures roll back all changes.
            return self._result(tx, version, features, prediction, False)

    @staticmethod
    def _result(tx, version, features, prediction, replayed):
        return {'stream_id':tx.stream_id,'transaction_id':tx.transaction_id,'step':tx.step,'model_version':version,'replayed':replayed,'features':features,'prediction':prediction}
