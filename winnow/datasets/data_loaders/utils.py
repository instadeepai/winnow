"""Shared spectrum file I/O and peptide normalization for dataset loaders."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Tuple, Union

import numpy as np
import polars as pl
import pandas as pd
from instanovo.utils.metrics import Metrics
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from winnow.utils.peptide import (
    is_missing_cell,
    as_token_list,
    is_usable_peptide_label,
    is_valid_peptide_tokens,
)

# Reserved metadata column for sequence-derived correctness
SEQUENCE_DERIVED_CORRECT_COLUMN = "correct"

if TYPE_CHECKING:
    from matchms import Spectrum

DataFrameT = Union[pd.DataFrame, pl.DataFrame]
logger = logging.getLogger(__name__)


def prediction_column_aliases(
    columns: Iterable[str],
    targets: Iterable[str],
    source_columns: Iterable[str],
    loader_name: str,
    spectrum_columns: Iterable[str],
) -> dict[str, str]:
    """Keep incoming values that would be overwritten by canonical prediction columns.

    Args:
        columns: Column names in the prediction table.
        targets: Canonical names created by the loader.
        source_columns: Inputs the loader reads to create the canonical columns.
        loader_name: Suffix identifying the input format.
        spectrum_columns: Names already in use in the separate spectrum table.

    Returns:
        Mapping of incoming column names to their format-specific aliases.

    Raises:
        ValueError: If an alias would collide with another input column.
    """
    columns = set(columns)
    occupied = columns | set(spectrum_columns)
    aliases = {
        name: f"{name}_{loader_name}"
        for name in sorted((columns & set(targets)) - set(source_columns))
    }
    for alias in aliases.values():
        if alias in occupied:
            raise ValueError(
                f"Cannot preserve prediction column: {alias!r} already exists."
            )
    if aliases:
        logger.warning(
            "Preserving incoming prediction columns as %s.", ", ".join(aliases.values())
        )
    return aliases


def df_from_matchms(spectra: list[Spectrum]) -> pl.DataFrame:
    """Convert a list of Matchms spectra to a polars DataFrame.

    Includes only metadata columns that matchms exposes for at least one spectrum.
    ``scan_number`` is always a 0-based enumerate index.

    Args:
        spectra: List of Matchms spectrum objects.

    Returns:
        The polars DataFrame.
    """
    metadata_map = {
        "precursor_mz": "precursor_mz",
        "charge": "precursor_charge",
        "retention_time": "retention_time",
    }
    sequence_keys = ("seq", "peptide_sequence")

    all_metadata_keys: set[str] = set()
    for spectrum in spectra:
        all_metadata_keys.update(spectrum.metadata.keys())

    active_columns = {
        mgf_key: col_name
        for mgf_key, col_name in metadata_map.items()
        if mgf_key in all_metadata_keys
    }

    sequence_key = next((k for k in sequence_keys if k in all_metadata_keys), None)

    data: dict[str, list[Any]] = {"scan_number": []}
    for col_name in active_columns.values():
        data[col_name] = []
    if sequence_key:
        data["sequence"] = []
    data["mz_array"] = []
    data["intensity_array"] = []

    for i, spectrum in enumerate(spectra):
        data["scan_number"].append(i)
        for mgf_key, col_name in active_columns.items():
            data[col_name].append(spectrum.metadata.get(mgf_key))
        if sequence_key:
            data["sequence"].append(spectrum.metadata.get(sequence_key))
        data["mz_array"].append(spectrum.peaks.mz)
        data["intensity_array"].append(spectrum.peaks.intensities)

    return pl.DataFrame(data)


def add_row_order_spectrum_ids(df: pl.DataFrame, experiment_name: str) -> pl.DataFrame:
    """Add ``experiment_name`` and ``spectrum_id`` as ``{experiment_name}:{row_index}``.

    Uses 0-based file row order for the index suffix, not ``scan_number``.
    Replaces any pre-existing ``experiment_name`` or ``spectrum_id`` columns.
    """
    drop_cols = [c for c in ("experiment_name", "spectrum_id") if c in df.columns]
    if drop_cols:
        df = df.drop(drop_cols)
    return (
        df.with_columns(pl.lit(experiment_name).alias("experiment_name").cast(pl.Utf8))
        .with_row_index("_row_index")
        .with_columns(
            (
                pl.col("experiment_name") + ":" + pl.col("_row_index").cast(pl.Utf8)
            ).alias("spectrum_id")
        )
        .drop("_row_index")
    )


def add_index_cols(df: pl.DataFrame, fp: Path | str) -> pl.DataFrame:
    """Add ``experiment_name`` and ``spectrum_id`` columns.

    If ``scan_number`` is present, ``spectrum_id`` is ``experiment_name:scan_number``.
    Otherwise uses a row index, matching InstaNovo's data_handler fallback.
    """
    exp_name = Path(fp).stem
    df = df.with_columns(pl.lit(exp_name).alias("experiment_name").cast(pl.Utf8))
    if "scan_number" in df.columns:
        df = df.with_columns(
            (
                pl.col("experiment_name") + ":" + pl.col("scan_number").cast(pl.Utf8)
            ).alias("spectrum_id")
        )
    else:
        df = df.with_row_index("idx")
        df = df.with_columns(
            (pl.col("experiment_name") + ":" + pl.col("idx").cast(pl.Utf8)).alias(
                "spectrum_id"
            )
        )
        df = df.drop("idx")
    return df


_add_index_cols_fn = add_index_cols


def replace_leucine_with_isoleucine(tokens: list[str]) -> list[str]:
    """Return a copy of ``tokens`` with leucine rewritten as isoleucine since they are structural isomers that Winnow treats as equivalent when judging peptide correctness.

    Args:
        tokens: ProForma residue tokens (e.g. from :func:`normalize_peptide_cell`).

    Returns:
        A new list where each exact token ``L`` is ``I``; all other tokens are
        unchanged.
    """
    return ["I" if token == "L" else token for token in tokens]


def _apply_token_postprocessing(
    tokens: list[str],
    *,
    residue_remapping: dict[str, str],
    output_leucine_as_isoleucine: bool = False,
) -> list[str]:
    if output_leucine_as_isoleucine:
        tokens = replace_leucine_with_isoleucine(tokens)
    return [residue_remapping.get(token, token) for token in tokens]


def normalize_peptide_cell(
    value: object,
    metrics: Metrics,
    *,
    residue_remapping: dict[str, str],
    output_leucine_as_isoleucine: bool = False,
    require_label: bool = False,
) -> list[str] | None:
    """Normalize one peptide cell to ProForma token list, or ``None`` if absent/empty.

    Args:
        value: Raw or tokenized cell from pandas or polars.
        metrics: InstaNovo metrics for string tokenization.
        residue_remapping: Modification token remapping table.
        output_leucine_as_isoleucine: When True, apply
            :func:`replace_leucine_with_isoleucine` to stored token lists.
        require_label: When True, return ``None`` for cells that fail
            :func:`is_usable_peptide_label` before tokenization (ground truth).
    """
    if require_label and not is_usable_peptide_label(value):
        return None
    if is_missing_cell(value):
        return None
    if isinstance(value, str):
        if value.strip() == "":
            return None
        tokens = metrics._split_peptide(value)
    else:
        tokens = as_token_list(value)
        if tokens is None:
            return None
    tokens = _apply_token_postprocessing(
        tokens,
        residue_remapping=residue_remapping,
        output_leucine_as_isoleucine=output_leucine_as_isoleucine,
    )
    return tokens if tokens else None


def _normalize_peptide_column_pandas(
    series: pd.Series,
    metrics: Metrics,
    *,
    residue_remapping: dict[str, str],
    require_label: bool,
    output_leucine_as_isoleucine: bool,
) -> pd.Series:
    return series.apply(
        lambda value: normalize_peptide_cell(
            value,
            metrics,
            residue_remapping=residue_remapping,
            output_leucine_as_isoleucine=output_leucine_as_isoleucine,
            require_label=require_label,
        )
    )


def _normalize_peptide_column_polars(
    series: pl.Series,
    metrics: Metrics,
    *,
    residue_remapping: dict[str, str],
    require_label: bool,
    output_leucine_as_isoleucine: bool,
) -> pl.Series:
    return series.map_elements(
        lambda value: normalize_peptide_cell(
            value,
            metrics,
            residue_remapping=residue_remapping,
            output_leucine_as_isoleucine=output_leucine_as_isoleucine,
            require_label=require_label,
        ),
        return_dtype=pl.List(pl.Utf8),
    )


def _prediction_has_valid_score(value: object) -> bool:
    """Return True when a confidence/score cell is present and non-NaN."""
    return not is_missing_cell(value)


def _row_evaluation_pandas(
    row: pd.Series,
    metrics: Metrics,
    *,
    sequence_col: str,
    prediction_col: str,
) -> tuple[int, bool]:
    sequence = as_token_list(row.get(sequence_col)) or []
    prediction = as_token_list(row.get(prediction_col)) or []
    sequence_valid = bool(row["valid_sequence"])
    prediction_valid = bool(row["valid_prediction"])
    num_matches = row_num_matches(
        sequence,
        prediction,
        metrics,
        sequence_valid=sequence_valid,
        prediction_valid=prediction_valid,
    )
    correct = row_is_correct(
        num_matches,
        sequence,
        prediction,
        sequence_valid=sequence_valid,
        prediction_valid=prediction_valid,
    )
    return num_matches, correct


def _row_evaluation_polars(
    row: dict[str, Any],
    metrics: Metrics,
    *,
    sequence_col: str,
    prediction_col: str,
) -> tuple[int, bool]:
    sequence = as_token_list(row.get(sequence_col)) or []
    prediction = as_token_list(row.get(prediction_col)) or []
    sequence_valid = bool(row["valid_sequence"])
    prediction_valid = bool(row["valid_prediction"])
    num_matches = row_num_matches(
        sequence,
        prediction,
        metrics,
        sequence_valid=sequence_valid,
        prediction_valid=prediction_valid,
    )
    correct = row_is_correct(
        num_matches,
        sequence,
        prediction,
        sequence_valid=sequence_valid,
        prediction_valid=prediction_valid,
    )
    return num_matches, correct


def _apply_score_validity_pandas(
    metadata: pd.DataFrame, score_col: str
) -> pd.DataFrame:
    if score_col not in metadata.columns:
        return metadata
    score_valid = metadata[score_col].map(_prediction_has_valid_score)
    metadata["valid_prediction"] = metadata["valid_prediction"] & score_valid
    return metadata


def _apply_score_validity_polars(
    metadata: pl.DataFrame, score_col: str
) -> pl.DataFrame:
    if score_col not in metadata.columns:
        return metadata
    score_valid = (
        pl.col(score_col)
        .map_elements(_prediction_has_valid_score, return_dtype=pl.Boolean)
        .fill_null(False)
    )
    return metadata.with_columns(
        (pl.col("valid_prediction") & score_valid).alias("valid_prediction")
    )


def _finalize_peptide_metadata_pandas(
    metadata: pd.DataFrame,
    metrics: Metrics,
    *,
    has_labels: bool,
    residue_remapping: dict[str, str],
    output_leucine_as_isoleucine: bool,
    sequence_col: str,
    prediction_col: str,
    score_col: str,
) -> pd.DataFrame:
    metadata[prediction_col] = _normalize_peptide_column_pandas(
        metadata[prediction_col],
        metrics,
        residue_remapping=residue_remapping,
        require_label=False,
        output_leucine_as_isoleucine=output_leucine_as_isoleucine,
    )
    metadata["valid_prediction"] = metadata[prediction_col].apply(
        is_valid_peptide_tokens
    )
    metadata = _apply_score_validity_pandas(metadata, score_col)

    if not has_labels:
        return metadata

    metadata[sequence_col] = _normalize_peptide_column_pandas(
        metadata[sequence_col],
        metrics,
        residue_remapping=residue_remapping,
        require_label=True,
        output_leucine_as_isoleucine=output_leucine_as_isoleucine,
    )
    metadata["valid_sequence"] = metadata[sequence_col].apply(is_valid_peptide_tokens)

    num_matches: list[int] = []
    correct: list[bool] = []
    for _, row in metadata.iterrows():
        nm, ok = _row_evaluation_pandas(
            row,
            metrics,
            sequence_col=sequence_col,
            prediction_col=prediction_col,
        )
        num_matches.append(nm)
        correct.append(ok)
    metadata["num_matches"] = num_matches
    metadata["correct"] = correct
    return metadata


def _finalize_peptide_metadata_polars(
    metadata: pl.DataFrame,
    metrics: Metrics,
    *,
    has_labels: bool,
    residue_remapping: dict[str, str],
    output_leucine_as_isoleucine: bool,
    sequence_col: str,
    prediction_col: str,
    score_col: str,
) -> pl.DataFrame:
    metadata = metadata.with_columns(
        _normalize_peptide_column_polars(
            metadata.get_column(prediction_col),
            metrics,
            residue_remapping=residue_remapping,
            require_label=False,
            output_leucine_as_isoleucine=output_leucine_as_isoleucine,
        ).alias(prediction_col),
    ).with_columns(
        pl.col(prediction_col)
        .map_elements(is_valid_peptide_tokens, return_dtype=pl.Boolean)
        .alias("valid_prediction"),
    )
    metadata = _apply_score_validity_polars(metadata, score_col)

    if not has_labels:
        return metadata

    metadata = metadata.with_columns(
        _normalize_peptide_column_polars(
            metadata.get_column(sequence_col),
            metrics,
            residue_remapping=residue_remapping,
            require_label=True,
            output_leucine_as_isoleucine=output_leucine_as_isoleucine,
        ).alias(sequence_col),
    ).with_columns(
        pl.col(sequence_col)
        .map_elements(is_valid_peptide_tokens, return_dtype=pl.Boolean)
        .fill_null(False)
        .alias("valid_sequence"),
    )

    metadata = metadata.with_columns(
        pl.struct([sequence_col, prediction_col, "valid_sequence", "valid_prediction"])
        .map_elements(
            lambda row: dict(
                zip(
                    ("num_matches", "correct"),
                    _row_evaluation_polars(
                        row,
                        metrics,
                        sequence_col=sequence_col,
                        prediction_col=prediction_col,
                    ),
                )
            ),
            return_dtype=pl.Struct(
                [
                    pl.Field("num_matches", pl.Int64),
                    pl.Field("correct", pl.Boolean),
                ]
            ),
        )
        .alias("_row_eval")
    ).unnest("_row_eval")
    return metadata


def finalize_peptide_metadata(
    metadata: DataFrameT,
    metrics: Metrics,
    *,
    has_labels: bool,
    residue_remapping: dict[str, str] | None = None,
    output_leucine_as_isoleucine: bool = False,
    sequence_col: str = "sequence",
    prediction_col: str = "prediction",
    score_col: str = "confidence",
) -> DataFrameT:
    """Normalize peptide columns, set validity flags, and compute match columns.

    Accepts pandas or polars frames and returns the same frame type. All logic
    delegates to cell-level helpers so behaviour is identical regardless of
    whether cells arrive as ``list``, ``np.ndarray``, ``pl.Series``, or ``str``.

    When ``score_col`` is present, rows with ``None``/NaN scores are marked
    ``valid_prediction=False`` in addition to token-level checks. The score
    check is skipped if the column is absent.

    Args:
        metadata: PSM metadata with peptide columns to normalise.
        metrics: InstaNovo metrics for tokenisation and residue matching.
        has_labels: When True, normalise ``sequence_col``, set ``valid_sequence``,
            and compute ``num_matches`` / ``correct``. When False, only
            ``prediction_col`` and ``valid_prediction`` are updated.
        residue_remapping: Input notation to ProForma token mapping. Defaults to
            ``metrics.residue_set.residue_remapping``.
        output_leucine_as_isoleucine: When True, apply
            :func:`replace_leucine_with_isoleucine` to stored token lists
            (legacy behaviour). Correctness labels always treat ``L`` and ``I``
            as equivalent regardless of this flag.
        sequence_col: Ground-truth peptide column name.
        prediction_col: Predicted peptide column name.
        score_col: Confidence or score column used to mark invalid predictions
            when values are missing or NaN.

    Returns:
        The input frame (pandas or polars) with normalised peptide columns and
        validity / match columns added or updated in place.
    """
    if residue_remapping is None:
        residue_remapping = metrics.residue_set.residue_remapping

    if isinstance(metadata, pl.DataFrame):
        return _finalize_peptide_metadata_polars(
            metadata,
            metrics,
            has_labels=has_labels,
            residue_remapping=residue_remapping,
            output_leucine_as_isoleucine=output_leucine_as_isoleucine,
            sequence_col=sequence_col,
            prediction_col=prediction_col,
            score_col=score_col,
        )
    return _finalize_peptide_metadata_pandas(
        metadata,
        metrics,
        has_labels=has_labels,
        residue_remapping=residue_remapping,
        output_leucine_as_isoleucine=output_leucine_as_isoleucine,
        sequence_col=sequence_col,
        prediction_col=prediction_col,
        score_col=score_col,
    )


def coerce_bool_labels(series: pd.Series, column: str) -> pd.Series:
    """Coerce a label series to bool, rejecting missing and non-bool/numeric values.

    Args:
        series: Label values to coerce.
        column: Column name used in error messages.

    Returns:
        Boolean series with the same index as ``series``.

    Raises:
        ValueError: If any values are missing, or values are not boolean/numeric.
    """
    if series.isna().any():
        raise ValueError(
            f"Label column {column!r} contains missing values; "
            "all selected rows must have a label."
        )
    if is_bool_dtype(series.dtype) or is_numeric_dtype(series.dtype):
        return series.astype(bool)
    # Object dtype with only bool cells is accepted; strings and other types are
    # rejected so they are not silently truthy-coerced.
    if (
        series.dtype == object
        and series.map(lambda value: isinstance(value, (bool, np.bool_))).all()
    ):
        return series.astype(bool)
    raise ValueError(
        f"Label column {column!r} must be a boolean or numeric series, "
        f"got {series.dtype}."
    )


def labelled_training_mask(metadata: pd.DataFrame) -> np.ndarray:
    """Return a boolean mask of rows eligible for supervised training or FDR fit.

    When a ``sequence`` column is present, ``valid_sequence`` and ``correct`` must already be
    finalised (e.g. by ``CalibrationDataset.__post_init__`` or a DatasetLoader).
    When neither column exists (e.g. precomputed labels only), all rows are
    included.
    """
    if "sequence" in metadata.columns:
        if "valid_sequence" not in metadata.columns:
            raise ValueError(
                "Metadata with a 'sequence' column requires a finalised "
                "'valid_sequence' column. Load data through a DatasetLoader or "
                "construct a CalibrationDataset instead of passing raw metadata."
            )
        if SEQUENCE_DERIVED_CORRECT_COLUMN not in metadata.columns:
            raise ValueError(
                "Metadata with a 'sequence' column requires a finalised "
                f"{SEQUENCE_DERIVED_CORRECT_COLUMN!r} column. Load data through "
                "a DatasetLoader or construct a CalibrationDataset instead of "
                "passing raw metadata."
            )
        return metadata["valid_sequence"].fillna(False).to_numpy(dtype=bool)
    return np.ones(len(metadata), dtype=bool)


def require_labelled_rows(metadata: pd.DataFrame, *, context: str) -> np.ndarray:
    """Return ``labelled_training_mask`` or raise when no rows are eligible."""
    mask = labelled_training_mask(metadata)
    if not mask.any():
        raise ValueError(
            f"{context} requires at least one row with valid_sequence=True."
        )
    return mask


def row_num_matches(
    sequence: list[str],
    prediction: list[str],
    metrics: Metrics,
    *,
    sequence_valid: bool,
    prediction_valid: bool,
) -> int:
    """Count residue matches between tokenized sequence and prediction.

    Leucine and isoleucine are treated as equivalent (``L`` → ``I`` on copies
    only; stored token lists are unchanged).
    """
    if not sequence_valid or not prediction_valid or not sequence or not prediction:
        return 0
    sequence_for_il_match = replace_leucine_with_isoleucine(sequence)
    prediction_for_il_match = replace_leucine_with_isoleucine(prediction)
    return metrics._novor_match(sequence_for_il_match, prediction_for_il_match)


def row_is_correct(
    num_matches: int,
    sequence: list[str],
    prediction: list[str],
    *,
    sequence_valid: bool,
    prediction_valid: bool,
) -> bool:
    """Return True when prediction is a full-length exact match to sequence."""
    if not sequence_valid or not prediction_valid:
        return False
    return num_matches == len(sequence) == len(prediction)


def has_ground_truth_sequence_labels(df: pl.DataFrame) -> bool:
    """Return True when ``sequence`` contains at least one non-empty label."""
    if "sequence" not in df.columns:
        return False
    return any(is_usable_peptide_label(value) for value in df["sequence"])


def load_spectrum_data(
    spectrum_path: Path | str, *, add_index_cols: bool = False
) -> Tuple[pl.DataFrame, bool]:
    """Load spectrum data from a Parquet, IPC, or MGF file.

    Args:
        spectrum_path: Path to spectrum data file (.parquet, .ipc, or .mgf).
        add_index_cols: If True, add ``experiment_name`` and ``spectrum_id`` to
            parquet/ipc inputs. MGF inputs always get these columns regardless.

    Returns:
        Tuple of (DataFrame containing spectrum data, whether ground truth labels exist).
    """
    spectrum_path = Path(spectrum_path)

    if spectrum_path.suffix == ".parquet":
        df = pl.read_parquet(spectrum_path)
    elif spectrum_path.suffix == ".ipc":
        df = pl.read_ipc(spectrum_path)
    elif spectrum_path.suffix == ".mgf":
        from matchms.importing import load_from_mgf

        spectra = list(load_from_mgf(str(spectrum_path)))
        df = df_from_matchms(spectra)
    else:
        raise ValueError(
            f"Unsupported file format for spectrum data: {spectrum_path.suffix}. "
            "Supported formats are .parquet, .ipc and .mgf."
        )

    if spectrum_path.suffix == ".mgf" or add_index_cols:
        df = _add_index_cols_fn(df, spectrum_path)

    has_labels = has_ground_truth_sequence_labels(df)
    if "sequence" in df.columns and not has_labels:
        df = df.drop("sequence")

    return df, has_labels
