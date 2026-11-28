"""Data contracts: the files that cross task boundaries (task #47; see `_docs/data-contracts.md`).

No model code, no torch, no mlflow. Read and write cross-task files only through this package.
"""

from project1.core.contracts.dev_only import assert_dev_only, dev_count, split_index
from project1.core.contracts.maps import (
    MAP_DTYPE,
    MAP_GRID,
    MAPS_FILE,
    MAPS_INDEX_FILE,
    MapsData,
    MapsIndex,
    expected_map_bytes,
    read_maps,
    write_maps,
)
from project1.core.contracts.metric_table import (
    MetricRow,
    MetricTable,
    metric_table_paths,
    read_metric_table,
    read_metric_table_csv,
    write_metric_table,
)
from project1.core.contracts.paths import (
    LOCAL_ROOT,
    RUNS_VOLUME,
    checkpoint_dir,
    checkpoint_relpath,
    next_attempt,
    output_dir,
)
from project1.core.contracts.provenance import (
    PROVENANCE_FIELDS,
    SCHEMA_VERSION,
    ContractError,
    Provenance,
    ProvenanceBase,
)
from project1.core.contracts.run_metadata import (
    INFERENCE_METADATA_FIELDS,
    TRAIN_METADATA_FIELDS,
    InferenceMetadata,
    TrainMetadata,
    read_inference_metadata,
    read_train_metadata,
    write_inference_metadata,
    write_train_metadata,
)
from project1.core.contracts.scores import (
    SCORES_FILE,
    ScoreRow,
    ScoresFile,
    read_scores,
    sort_rows,
    write_scores,
)

__all__ = [
    "INFERENCE_METADATA_FIELDS",
    "LOCAL_ROOT",
    "MAPS_FILE",
    "MAPS_INDEX_FILE",
    "MAP_DTYPE",
    "MAP_GRID",
    "PROVENANCE_FIELDS",
    "RUNS_VOLUME",
    "SCHEMA_VERSION",
    "SCORES_FILE",
    "TRAIN_METADATA_FIELDS",
    "ContractError",
    "InferenceMetadata",
    "MapsData",
    "MapsIndex",
    "MetricRow",
    "MetricTable",
    "Provenance",
    "ProvenanceBase",
    "ScoreRow",
    "ScoresFile",
    "TrainMetadata",
    "assert_dev_only",
    "checkpoint_dir",
    "checkpoint_relpath",
    "dev_count",
    "expected_map_bytes",
    "metric_table_paths",
    "next_attempt",
    "output_dir",
    "read_inference_metadata",
    "read_maps",
    "read_metric_table",
    "read_metric_table_csv",
    "read_scores",
    "read_train_metadata",
    "sort_rows",
    "split_index",
    "write_inference_metadata",
    "write_maps",
    "write_metric_table",
    "write_scores",
    "write_train_metadata",
]
