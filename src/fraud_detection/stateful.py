from dataclasses import dataclass
from typing import Callable, Protocol
import math
import pandas as pd
from .features import validate_features


class Conflict(ValueError):
    """Duplicate ID with different input, out-of-order event, or model change."""


@dataclass(frozen=True)
class Transaction:
    stream_id: str
    transaction_id: str
    step: int
    type: str
    amount: float
    nameDest: str

    def payload(self):
        return {"step": self.step, "type": self.type, "amount": self.amount, "nameDest": self.nameDest}


@dataclass(frozen=True)
class RecipientHistory:
    count: int = 0
    total: float = 0.0
    last_step: int | None = None


def build_features(tx: Transaction, history: RecipientHistory) -> dict:
    """History must contain only transactions with step < tx.step."""
    if history.count < 0 or not math.isfinite(history.total) or history.total < 0:
        raise ValueError("Invalid recipient history")
    if history.count == 0 and (history.total != 0 or history.last_step is not None):
        raise ValueError("Invalid empty recipient history")
    if history.count and (history.last_step is None or not 1 <= history.last_step < tx.step):
        raise ValueError("History must precede the current hour")
    mean = history.total / history.count if history.count else None
    angle = 2 * math.pi * ((tx.step - 1) % 24) / 24
    row = {"type": tx.type, "amount": tx.amount, "log_amount": math.log1p(tx.amount),
           "recipient_is_merchant": int(tx.nameDest.startswith("M")),
           "hour_sin": math.sin(angle), "hour_cos": math.cos(angle),
           "recipient_prior_count": history.count, "recipient_prior_total": history.total,
           "recipient_prior_mean": mean,
           "recipient_hours_since_last": tx.step - history.last_step if history.last_step is not None else None,
           "recipient_is_new": int(history.count == 0),
           "amount_to_recipient_mean": tx.amount / mean if mean else None}
    validate_features(pd.DataFrame([row]))
    return row


class Repository(Protocol):
    def ready(self) -> bool: ...
    def score(self, tx: Transaction, model_version: str,
              predict: Callable[[dict], dict]) -> dict: ...


def score_transaction(repository: Repository, tx: Transaction, model_version: str, predict: Callable[[dict], dict]) -> dict:
    return repository.score(tx, model_version, predict)
