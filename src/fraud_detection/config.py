from pathlib import Path
from dataclasses import dataclass

@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def model(self) -> Path:
        return self.root / "models" / "final_fraud_model.joblib"

    @property
    def policy(self) -> Path:
        return self.root / "models" / "decision_policy.json"

    @property
    def test_data(self) -> Path:
        return self.root / "data" / "processed" / "test.parquet"

    @property
    def evaluation(self) -> Path:
        return self.root / "models" / "final_evaluation_metadata.json"
