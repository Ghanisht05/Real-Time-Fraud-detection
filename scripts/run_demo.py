"""`make demo`: the ten-minute path for a reviewer with zero context.

Produces, in one command:
  1. a live stream of transactions (with fraud typologies injected),
  2. a scored decision log with reason codes,
  3. a latency histogram,
  4. printed headline numbers pointing at the generated reports.

Everything it needs must already exist (`make all`).  If it does not, this
script says exactly which command to run rather than failing obscurely.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core.config import ARTIFACT_DIR, get_settings  # noqa: E402
from data.duckdb_io import DECISION_LOG, RAW_TRANSACTIONS, data_path  # noqa: E402

PYTHON = sys.executable


def _require(path: Path, command: str) -> None:
    if not path.exists():
        raise SystemExit(f"missing {path}\n  -> run `{command}` first")


def _run(module: str, *args: str) -> None:
    print(f"\n$ python -m {module} {' '.join(args)}", flush=True)
    result = subprocess.run([PYTHON, "-m", module, *args], cwd=ROOT, check=False)
    if result.returncode != 0:
        raise SystemExit(f"{module} failed with exit code {result.returncode}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end demo")
    parser.add_argument("--tps", type=float, default=200.0)
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument(
        "--fraud-rate",
        type=float,
        default=0.05,
        help="fraud injected into the demo clip; boosted above the real 0.7%% "
        "so a 20-second stream actually contains something to catch",
    )
    parser.add_argument("--skip-loadtest", action="store_true")
    args = parser.parse_args(argv)

    settings = get_settings()
    _require(Path(data_path(RAW_TRANSACTIONS)), "make data")
    _require(Path(settings.models_path) / "lgbm_v1" / "model_card.json", "make train")
    _require(ARTIFACT_DIR / "thresholds.json", "make thresholds")

    started = time.time()
    _run(
        "simulator.producer",
        "--tps", str(args.tps),
        "--duration", str(args.duration),
        "--fraud-rate", str(args.fraud_rate),
    )
    _run("serving.consumer")
    if not args.skip_loadtest:
        _run("serving.loadtest", "--tps", "500", "--duration", "20")
    _run("monitoring.exporter")
    _run("training.report")

    print(f"\ndemo finished in {time.time() - started:.0f}s")
    print(f"  decision log : {data_path(DECISION_LOG)}")
    print(f"  results      : {settings.reports_path / 'RESULTS.md'}")
    print("  analyst queue: streamlit run dashboards/streamlit_app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
