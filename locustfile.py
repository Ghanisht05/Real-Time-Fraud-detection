# Optional Locust harness (`uv sync --extra loadtest && locust -f locustfile.py`).
# The reproducible README number comes from `make loadtest`, which needs no
# extra service; this exists for anyone who wants the Locust UI.
import json
import random

from locust import HttpUser, between, task


class DecisionUser(HttpUser):
    wait_time = between(0.0, 0.01)

    def on_start(self) -> None:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
        from data.duckdb_io import RAW_TRANSACTIONS, read_parquet
        from serving.replay import transactions_from_frame

        frame = read_parquet(RAW_TRANSACTIONS).tail(20000)
        self.pool = [json.loads(t.model_dump_json()) for t in transactions_from_frame(frame)]

    @task
    def decide(self) -> None:
        self.client.post("/decide", json=random.choice(self.pool), name="/decide")
