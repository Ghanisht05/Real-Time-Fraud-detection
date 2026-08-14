"""Materialise the offline feature table for training.

Order matters and is the whole point:

  1. split by time first, so the training window is known;
  2. fit the target-encoding table on the training window only, using only
     chargebacks that had landed by the training cutoff;
  3. materialise every feature with that published table;
  4. overwrite the *training* rows' encodings with out-of-fold values.

Validation, test and the online path all use the published table, which is what
keeps offline and online identical.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from core.config import ARTIFACT_DIR, get_settings
from core.logging_setup import get_logger
from data.duckdb_io import FEATURES_TABLE, RAW_TRANSACTIONS, data_path, read_parquet, write_parquet
from features.definitions import get_registry
from features.offline import OfflineMaterialiser
from features.target_encoding import fit_target_encoding, out_of_fold_encoding
from training.splits import describe, entity_overlap, out_of_time_split

LOG = get_logger(__name__)

TE_TABLE_PATH = "target_encoding.json"
SPLIT_METADATA_PATH = "split.json"


def build(
    source: str = RAW_TRANSACTIONS,
    output: str = FEATURES_TABLE,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    graph_engine: str = "unionfind",
) -> Path:
    registry = get_registry()
    settings = get_settings()
    frame = read_parquet(source).sort_values("event_ts", kind="stable").reset_index(drop=True)

    split = out_of_time_split(frame, train_fraction, validation_fraction)
    te_config = registry.target_encoding_config
    columns = list(te_config["columns"])

    published = fit_target_encoding(
        frame[split.train],
        columns,
        smoothing=float(te_config["smoothing"]),
        min_count=int(te_config["min_count"]),
        cutoff=split.boundaries.train_end,
    )
    artifact_dir = Path(settings.models_path).parent
    artifact_dir.mkdir(parents=True, exist_ok=True)
    published.save(artifact_dir / TE_TABLE_PATH)

    features = OfflineMaterialiser(registry).materialise(
        frame, target_encoding=published, graph_engine=graph_engine
    )
    features = features.sort_values("ts_ms", kind="stable").reset_index(drop=True)

    # Re-split on the materialised frame (row order is identical, but be explicit).
    split = out_of_time_split(features, train_fraction, validation_fraction)
    oof = out_of_fold_encoding(
        features[split.train],
        columns,
        smoothing=float(te_config["smoothing"]),
        n_time_folds=int(te_config["n_time_folds"]),
        min_count=int(te_config["min_count"]),
    )
    for column in oof.columns:
        features.loc[split.train, column] = oof[column].to_numpy()

    features["split"] = "test"
    features.loc[split.train, "split"] = "train"
    features.loc[split.validation, "split"] = "validation"

    path = write_parquet(features, output)

    metadata = {
        "rows": len(features),
        "features": registry.names,
        "feature_config_version": registry.version,
        "boundaries": split.boundaries.as_dict(),
        "windows": describe(features, split),
        "entity_overlap": entity_overlap(features, split),
        "target_encoding_prior": published.prior,
        "target_encoding_rows": published.n_rows,
        "source": str(data_path(source)),
        "output": str(path),
    }
    (ARTIFACT_DIR / SPLIT_METADATA_PATH).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    LOG.info(
        "features_built", **{key: metadata[key] for key in ("rows", "boundaries", "entity_overlap")}
    )
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the offline feature table")
    parser.add_argument("--input", default=RAW_TRANSACTIONS)
    parser.add_argument("--output", default=FEATURES_TABLE)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--graph-engine", choices=("unionfind", "networkx"), default="unionfind")
    args = parser.parse_args(argv)

    path = build(
        args.input, args.output, args.train_fraction, args.validation_fraction, args.graph_engine
    )
    metadata = json.loads((ARTIFACT_DIR / SPLIT_METADATA_PATH).read_text(encoding="utf-8"))
    print(f"wrote {metadata['rows']:,} rows x {len(metadata['features'])} features to {path}")
    for name, window in metadata["windows"].items():
        print(
            f"  {name:<11} {window['rows']:>8,} rows  "
            f"fraud={window['fraud']:>5,} ({window['fraud_rate']:.4%})  "
            f"{window['start'][:10]} -> {window['end'][:10]}"
        )
    print(f"  entity overlap: {metadata['entity_overlap']}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


def load_features(path: str = FEATURES_TABLE) -> tuple[pd.DataFrame, dict[str, object]]:
    """Feature table plus the split metadata written alongside it."""
    frame = read_parquet(path)
    metadata_path = ARTIFACT_DIR / SPLIT_METADATA_PATH
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    )
    return frame, metadata
