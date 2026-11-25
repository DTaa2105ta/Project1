"""Data contracts: the files that cross task boundaries (task #47; see `_docs/data-contracts.md`).

No model code, no torch, no mlflow. Read and write cross-task files only through this package.
"""

from project1.contracts.dev_only import assert_dev_only, dev_count, split_index
from project1.contracts.maps import (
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
from project1.contracts.paths import (
    LOCAL_ROOT,
    RUNS_VOLUME,
    checkpoint_dir,
    checkpoint_relpath,
    next_attempt,
    output_dir,
)
from project1.contracts.provenance import (
    PROVENANCE_FIELDS,
    SCHEMA_VERSION,
    ContractError,
    Provenance,
    ProvenanceBase,
)
from project1.contracts.run_metadata import (
    INFERENCE_METADATA_FIELDS,
    TRAIN_METADATA_FIELDS,
    InferenceMetadata,
    TrainMetadata,
    read_inference_metadata,
    read_train_metadata,
    write_inference_metadata,
    write_train_metadata,
)
from project1.contracts.scores import (
    SCORES_FILE,
    ScoreRow,
    ScoresFile,
    read_scores,
    sort_rows,
    write_scores,
)
from project1.contracts.thresholds import (
    INF_TOKEN,
    THRESHOLDS_FILE,
    ThresholdsHeader,
    decode_threshold,
    encode_threshold,
    read_thresholds_header,
    write_thresholds_header,
)

__all__ = [
    "INF_TOKEN",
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
    "THRESHOLDS_FILE",
    "TRAIN_METADATA_FIELDS",
    "ContractError",
    "InferenceMetadata",
    "MapsData",
    "MapsIndex",
    "Provenance",
    "ProvenanceBase",
    "ScoreRow",
    "ScoresFile",
    "ThresholdsHeader",
    "TrainMetadata",
    "assert_dev_only",
    "checkpoint_dir",
    "checkpoint_relpath",
    "decode_threshold",
    "dev_count",
    "encode_threshold",
    "expected_map_bytes",
    "next_attempt",
    "output_dir",
    "read_inference_metadata",
    "read_maps",
    "read_scores",
    "read_thresholds_header",
    "read_train_metadata",
    "sort_rows",
    "split_index",
    "write_inference_metadata",
    "write_maps",
    "write_scores",
    "write_thresholds_header",
    "write_train_metadata",
]
