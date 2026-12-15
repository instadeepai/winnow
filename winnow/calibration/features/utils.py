"""Utility functions for input validation and spectrum match quality feature computation.

This module provides functions for evaluating how well theoretical peptide
fragmentation spectra match observed experimental spectra. These features
are used by the calibrator to distinguish high-quality PSMs from low-quality ones.
"""

from math import isnan
from typing import (
    Dict,
    List,
    NamedTuple,
    Optional,
    Any,
    Set,
    Tuple,
    Iterator,
    Union,
    Literal,
)
import bisect
import koinapy
import numpy as np
import pandas as pd

from winnow.datasets.calibration_dataset import CalibrationDataset
from winnow.calibration.features.constants import (
    CARBON_ISOTOPE_MASS_SHIFT,
    DEFAULT_KOINA_SERVER_URL,
    VALID_INTENSITY_MODEL_PROVIDERS,
    XCORR_BIN_SIZE,
    XCORR_BIN_OFFSET,
    XCORR_NUM_WINDOWS,
    XCORR_MAX_OFFSET,
    XCORR_WINDOW_NORM_VALUE,
)

########################################################
# Helper functions
########################################################


class IonMatchResult(NamedTuple):
    """Result of matching theoretical fragment ions to an observed spectrum."""

    match_rate: float
    match_intensity: float
    matched_ion_annotations: List[str]
    matched_ion_mz: List[float]
    matched_ion_intensities_incl_isotopic_env: List[float]
    aligned_m0_intensities: List[float]

    def __iter__(self):
        raise TypeError(
            "Positional unpacking of IonMatchResult is no longer compatible with "
            "this version of winnow. Upgrade to the latest API by accessing result "
            "fields by name, e.g. result.match_rate, result.match_intensity, "
            "result.matched_ion_annotations, result.matched_ion_mz, and "
            "result.matched_ion_intensities_incl_isotopic_env, and result.aligned_m0_intensities."
        )


class IonIdentificationResult(NamedTuple):
    """Per-spectrum ion identification feature columns."""

    ion_match_rate: Tuple[float, ...]
    ion_match_intensity: Tuple[float, ...]
    longest_b_series: Tuple[int, ...]
    longest_y_series: Tuple[int, ...]
    complementary_ion_count: Tuple[int, ...]
    max_ion_gap: Tuple[float, ...]
    b_y_intensity_ratio: Tuple[float, ...]
    spectral_angle: Tuple[float, ...]
    xcorr: Tuple[float, ...]

    def __iter__(self):
        raise TypeError(
            "Positional unpacking of IonIdentificationResult is no longer "
            "compatible with this version of winnow. Upgrade to the latest API "
            "by accessing result fields by name, e.g. result.ion_match_rate, "
            "result.ion_match_intensity, result.longest_b_series, "
            "result.longest_y_series, result.complementary_ion_count, "
            "result.max_ion_gap, result.b_y_intensity_ratio, "
            "result.spectral_angle, and result.xcorr."
        )


def build_koina_client(
    model_name: str,
    server_url: Optional[str] = None,
    ssl: bool = True,
) -> koinapy.Koina:
    """Build a Koina client for a model, defaulting to the public endpoint.

    Every Koina-backed feature goes through this, so where requests are sent and
    whether they are encrypted is decided in one place.

    Args:
        model_name: Name of the Koina model to query.
        server_url: A self-hosted Koina endpoint as `host:port`. None sends the
            requests to the public endpoint at `DEFAULT_KOINA_SERVER_URL`.
        ssl: Whether to use TLS. The public endpoint requires it; a self-hosted
            Triton usually serves gRPC without it, so the two settings travel
            together.

    Returns:
        A `koinapy.Koina` client bound to that server.
    """
    return koinapy.Koina(
        model_name,
        server_url=server_url or DEFAULT_KOINA_SERVER_URL,
        ssl=ssl,
    )


def validate_intensity_model_name(intensity_model_name: str) -> None:
    """Validate the intensity model name.

    Supported model providers are Prosit, MS2PIP and AlphaPeptDeep.

    Args:
        intensity_model_name: Name of the intensity model.
    """
    name_lower = intensity_model_name.lower()
    if not any(provider in name_lower for provider in VALID_INTENSITY_MODEL_PROVIDERS):
        raise ValueError(
            f"Invalid intensity model name: {intensity_model_name}. Supported model providers are {VALID_INTENSITY_MODEL_PROVIDERS}."
        )


def require_beam_predictions(dataset: CalibrationDataset, feature_name: str) -> None:
    """Raise a ValueError if the dataset has no beam predictions.

    Args:
        dataset: The calibration dataset to check.
        feature_name: Name of the feature requiring beams (for error message).

    Raises:
        ValueError: If dataset.predictions is None.
    """
    if dataset.predictions is None:
        raise ValueError(
            f"{feature_name} requires beam predictions, but dataset.predictions is None. "
            "This dataset was loaded without beam predictions. "
            "To use this feature, ensure your data loader is configured to load beams: "
            "for InstaNovo, set beam_columns in instanovo.yaml; "
            "for MZTab, set load_beams: true in mztab.yaml."
        )


def validate_model_input_params(
    model_input_constants: Optional[Dict[str, Any]],
    model_input_columns: Optional[Dict[str, str]],
) -> None:
    """Raise ValueError if the same key appears in both model_input_constants and model_input_columns.

    Args:
        model_input_constants: Mapping of Koina input name to a constant value tiled across all rows.
        model_input_columns: Mapping of Koina input name to a metadata column name providing per-row values.

    Raises:
        ValueError: If any key is present in both dicts, since this is an unresolvable conflict.
    """
    if model_input_constants is None or model_input_columns is None:
        return
    conflicts = set(model_input_constants) & set(model_input_columns)
    if conflicts:
        raise ValueError(
            f"The following Koina model input(s) are specified in both model_input_constants "
            f"and model_input_columns, which is ambiguous: {sorted(conflicts)}. "
            f"Specify each input in exactly one of model_input_constants or model_input_columns."
        )


def predict_in_single_batches(model: Any, inputs: pd.DataFrame) -> pd.DataFrame:
    """Ask a Koina model for predictions one server batch at a time.

    ``koinapy`` already slices a request into batches of ``model.batchsize``,
    but it merges the results with ``np.concatenate`` on the raw output arrays.
    Models whose output width varies with the peptide -- AlphaPeptDeep returns
    one column per possible fragment of the longest peptide in the batch, where
    Prosit returns a fixed grid -- produce batches of different widths, and the
    merge fails with a dimension mismatch before any of it reaches Winnow.

    Keeping each call to one batch leaves koinapy nothing to concatenate. The
    per-call frames are long, one row per fragment ion, so they append cleanly
    whatever width each batch had. The requests are the same ones koinapy would
    have made, so this costs no extra round trips.

    Args:
        model: A ``koinapy.Koina`` instance.
        inputs: One row per peptide, indexed as the caller needs the output
            indexed.

    Returns:
        The concatenated predictions, with the input index preserved.
    """
    batch_size = getattr(model, "batchsize", None)
    # A model that does not report a usable batch size is asked in one request,
    # which is what koinapy would have done anyway.
    if not isinstance(batch_size, int) or batch_size < 1 or len(inputs) <= batch_size:
        return model.predict(inputs)
    return pd.concat(
        [
            model.predict(inputs.iloc[start : start + batch_size])
            for start in range(0, len(inputs), batch_size)
        ],
        ignore_index=False,
    )


def resolve_model_inputs(
    inputs: pd.DataFrame,
    metadata: pd.DataFrame,
    required_model_inputs: List[str],
    auto_populated: Set[str],
    constants: Optional[Dict[str, Any]],
    columns: Optional[Dict[str, str]],
    model_name: str,
) -> pd.DataFrame:
    """Populate additional Koina model inputs beyond those that are auto-populated.

    Determines which model inputs remain after accounting for auto-populated columns,
    validates that all of them are covered by either a constant value or a metadata column
    mapping, and fills in the inputs DataFrame accordingly.

    Args:
        inputs: DataFrame already containing auto-populated columns (e.g. peptide_sequences,
            precursor_charges). This DataFrame is modified in-place and returned.
        metadata: The full metadata DataFrame for the valid subset being predicted, used to
            resolve per-row column values.
        required_model_inputs: Full list of input names required by the Koina model
            (i.e. model.model_inputs).
        auto_populated: Set of input names already present in inputs and therefore excluded
            from the remaining check (e.g. {"peptide_sequences", "precursor_charges"}).
        constants: Mapping of Koina input name to a scalar value that will be tiled across
            all rows. May be None or empty.
        columns: Mapping of Koina input name to a metadata column name that provides
            per-row values. May be None or empty.
        model_name: Name of the Koina model, used in error messages.

    Returns:
        The inputs DataFrame with all required model inputs populated.

    Raises:
        ValueError: If any required model input (beyond auto-populated ones) is not covered
            by constants or columns.
        KeyError: If a column specified in columns does not exist in metadata.
    """
    constants = constants or {}
    columns = columns or {}

    remaining = [col for col in required_model_inputs if col not in auto_populated]
    missing = [col for col in remaining if col not in constants and col not in columns]
    if missing:
        raise ValueError(
            f"Koina model '{model_name}' requires the following input(s) that have not been "
            f"provided: {missing}. Supply them via:\n"
            f"  model_input_constants: {{{', '.join(f'{m}: <value>' for m in missing)}}}\n"
            f"  or model_input_columns: {{{', '.join(f'{m}: <metadata_column>' for m in missing)}}}"
        )

    n_rows = len(inputs)
    for col in remaining:
        if col in constants:
            inputs[col] = np.array([constants[col]] * n_rows)
        else:
            inputs[col] = metadata[columns[col]].to_numpy()

    return inputs


def format_intensity_prediction_outputs(predictions: pd.DataFrame) -> pd.DataFrame:
    """Format intensity prediction outputs to one row per peptide, ordered by m/z to match experimental data.

    Args:
        predictions: DataFrame containing intensity prediction outputs.

    Returns:
        DataFrame with one row per peptide, containing the peptide sequences, precursor charges, collision energies, intensities, m/z values and annotations ordered by m/z.
    """
    # Group predictions by spectrum_id to get one row per peptide
    # We make a temporary column spectrum_id_col to enable grouping by spectrum_id,
    # and we name this spectrum_id_col to avoid naming conflicts with the index
    predictions["spectrum_id_col"] = predictions.index
    grouped_predictions = predictions.groupby(
        by="spectrum_id_col"
    ).agg(
        {
            "peptide_sequences": "first",  # this is the same for all rows in the group, so we can use the first row
            "precursor_charges": "first",
            "collision_energies": "first",
            "intensities": list,  # form a list of intensities for each peptide
            "mz": list,  # form a list of m/z values for each peptide
            "annotation": list,  # form a list of annotations for each peptide
        }
    )

    # Sort intensities by m/z to match experimental data
    grouped_predictions["intensities"] = grouped_predictions.apply(
        lambda row: np.array(row["intensities"])[np.argsort(row["mz"])].tolist(),
        axis=1,
    )
    # Sort annotations by m/z to match experimental data
    grouped_predictions["annotation"] = grouped_predictions.apply(
        lambda row: np.array(row["annotation"])[np.argsort(row["mz"])].tolist(),
        axis=1,
    )
    # Sort m/z values to match experimental data
    grouped_predictions["mz"] = grouped_predictions["mz"].apply(np.sort)

    return grouped_predictions


########################################################
# Peak Matching
########################################################


def _iter_candidates_by_distance(
    target_mz: List[float], query_mz: float, insertion_point: int
) -> Iterator[Tuple[int, float]]:
    """Yield (index, distance) pairs outward from insertion point, closest first."""
    left = insertion_point - 1
    right = insertion_point
    n = len(target_mz)

    while left >= 0 or right < n:
        left_dist = abs(target_mz[left] - query_mz) if left >= 0 else float("inf")
        right_dist = abs(target_mz[right] - query_mz) if right < n else float("inf")

        if left_dist <= right_dist:
            yield left, left_dist  # left neighbour is closer
            left -= 1
        else:
            yield right, right_dist  # right neighbour is closer
            right += 1


def parse_mz_tolerance_unit(unit: str) -> Literal["ppm", "da"]:
    """Normalize and validate an m/z tolerance unit string.

    Args:
        unit: Tolerance unit; must be ``"ppm"`` or ``"da"`` (case-insensitive).

    Returns:
        The normalized unit, either ``"ppm"`` or ``"da"``.

    Raises:
        ValueError: If ``unit`` is not a string or is not a recognised tolerance unit.
    """
    if not isinstance(unit, str):
        raise ValueError(
            f"mz_tolerance_unit must be a string, got {type(unit).__name__}. "
            "Use 'ppm' or 'da'."
        )
    normalized = unit.strip().lower()
    if normalized in {"ppm", "da"}:
        return normalized  # type: ignore[return-value]
    raise ValueError(
        f"Invalid mz_tolerance_unit {unit!r}. Must be 'ppm' or 'da' (case-insensitive)."
    )


def _validate_mz_tolerance_value(mz_tolerance: float) -> float:
    """Raise ValueError unless ``mz_tolerance`` is a numeric value."""
    if isinstance(mz_tolerance, bool) or not isinstance(mz_tolerance, (int, float)):
        raise ValueError(
            f"mz_tolerance must be a number, got {type(mz_tolerance).__name__}."
        )
    return float(mz_tolerance)


def _validate_mz_tolerance(
    mz_tolerance: float,
    mz_tolerance_unit: str,
) -> Literal["ppm", "da"]:
    """Validate m/z tolerance configuration.

    Args:
        mz_tolerance: Tolerance magnitude.
        mz_tolerance_unit: Unit for ``mz_tolerance``; ``"ppm"`` or ``"da"``.

    Returns:
        The normalized tolerance unit.

    Raises:
        ValueError: If ``mz_tolerance`` is not numeric or ``mz_tolerance_unit`` is invalid.
    """
    _validate_mz_tolerance_value(mz_tolerance)
    return parse_mz_tolerance_unit(mz_tolerance_unit)


def _ratio(numerator: float, denominator: float) -> float:
    """Return a ratio, scoring an empty denominator as zero.

    A prediction with no theoretical fragments matches nothing and a spectrum
    whose peaks carry no intensity has nothing to match against, so the
    fraction is zero there rather than undefined.

    Args:
        numerator: The matched quantity.
        denominator: The total the match is measured against.

    Returns:
        ``numerator / denominator``, or 0.0 when the denominator is not positive.
    """
    return numerator / denominator if denominator > 0 else 0.0


def _resolve_tolerance(
    query_mz: float,
    mz_tolerance: float,
    mz_tolerance_unit: Literal["ppm", "da"],
) -> float:
    """Return the absolute Da tolerance for a given query m/z.

    Args:
        query_mz: The m/z value of the query ion.
        mz_tolerance: Tolerance magnitude.
        mz_tolerance_unit: Unit for ``mz_tolerance``; ``"ppm"`` or ``"da"``.

    Returns:
        Absolute tolerance in Daltons.
    """
    if mz_tolerance_unit == "da":
        return mz_tolerance
    return query_mz * mz_tolerance / 1e6


def _find_peak_index(
    target_mz: List[float],
    query_mz: float,
    mz_tolerance: float,
    excluded_indices: set[int] | None = None,
) -> int | None:
    """Find index of nearest unmatched peak in sorted target_mz within tolerance.

    Searches outward from the binary search insertion point to find the closest
    peak within tolerance that is not in the excluded set.

    Args:
        target_mz: Sorted list of m/z values.
        query_mz: The m/z value to search for.
        mz_tolerance: Tolerance for matching (Daltons).
        excluded_indices: Set of indices to skip (already matched peaks).

    Returns:
        Index of matching peak, or None if no match found.
    """
    if excluded_indices is None:
        excluded_indices = set()

    insertion_point = bisect.bisect_left(target_mz, query_mz)

    # Search outward from insertion point, checking candidates by distance
    for idx, dist in _iter_candidates_by_distance(target_mz, query_mz, insertion_point):
        if dist >= mz_tolerance:
            return None  # out of tolerance and next candidates are further
        if idx not in excluded_indices:
            return idx  # valid match (within tolerance and not already matched)

    return None  # no valid match found


def find_matching_ions(
    source_mz: List[float],
    target_mz: List[float],
    target_intensities: List[float],
    source_annotations: Union[List[bytes], List[str]],
    *,
    mz_tolerance: float,
    mz_tolerance_unit: str,
) -> IonMatchResult:
    """Finds the matching ions between source and target spectra based on m/z.

    Computes:
      1. The number of matched ions over the total number of source (theoretical) ions.
         Only monoisotopic peaks (M0) are counted to avoid inflating matches from noise.
      2. The sum of observed intensities from matched ions, including their isotopic envelope
         (M0 through M+4), over the sum of all observed intensities.
         Isotopic peaks are searched at spacing of 1.00335/charge Da.
      3. The list of matched theoretical ion annotations.
      4. The list of matched theoretical ion m/z values.
      5. The list of matched ion intensities (M0 + isotopic envelope per ion).
      6. The list of aligned M0 intensities (same length as source_mz, 0.0 for unmatched).

    Each observed peak can only be matched once. Once an observed peak is assigned to a
    theoretical ion (either as M0 or as part of its isotopic envelope), it is excluded
    from matching subsequent theoretical ions.

    Args:
        source_mz: List of m/z values from the source (theoretical) spectrum.
        target_mz: List of m/z values from the target (observed) spectrum.
        target_intensities: List of intensities corresponding to target m/z values.
        source_annotations: List of ion annotations from Koina (e.g., "b1+3", "y2+2").
        mz_tolerance: Tolerance magnitude.
        mz_tolerance_unit: Unit for ``mz_tolerance``; ``"ppm"`` or ``"da"`` (case-insensitive).

    Returns:
        :class:`IonMatchResult` with match statistics and per-ion match details.
        Access fields by name; positional unpacking is no longer supported.

    Raises:
        ValueError: If ``mz_tolerance`` is not numeric or ``mz_tolerance_unit`` is invalid.
    """
    normalized_unit = _validate_mz_tolerance(mz_tolerance, mz_tolerance_unit)

    if isinstance(source_mz, float) and isnan(source_mz):
        return IonMatchResult(0.0, 0.0, [], [], [], [])

    num_matches, matched_target_intensity = 0, 0.0
    matched_ion_annotations = []
    matched_ion_mz = []
    matched_ion_intensities_incl_isotopic_env = []
    aligned_m0_intensities: List[float] = []
    total_target_intensity = sum(target_intensities)

    # Track matched observed peak indices
    matched_indices: set[int] = set()

    # Decode the ion annotations to strings if they are bytes
    source_annotations = [
        ion_annotation.decode() if isinstance(ion_annotation, bytes) else ion_annotation
        for ion_annotation in source_annotations
    ]

    for ion_mz, ion_annotation in zip(source_mz, source_annotations):
        # Find monoisotopic peak (M0), excluding already-matched peaks
        source_ion_charge = extract_fragment_ion_charge(ion_annotation)
        isotope_spacing = CARBON_ISOTOPE_MASS_SHIFT / source_ion_charge

        tol = _resolve_tolerance(ion_mz, mz_tolerance, normalized_unit)
        m0_idx = _find_peak_index(target_mz, ion_mz, tol, matched_indices)

        if m0_idx is not None:
            # Count match only for M0 (avoids noise inflation)
            num_matches += 1
            matched_indices.add(m0_idx)

            # Add the ion annotation to the list of matched ion annotations
            matched_ion_annotations.append(ion_annotation)
            # Add the ion m/z to the list of matched ion m/z values
            matched_ion_mz.append(ion_mz)

            # Record M0 intensity for aligned list (used for normalised spectral angle)
            m0_intensity = target_intensities[m0_idx]
            aligned_m0_intensities.append(m0_intensity)

            # Sum M0 intensity for total match intensity calculation
            ion_intensity = m0_intensity
            matched_target_intensity += ion_intensity

            # Sum isotopic envelope intensities (M+1, M+2, M+3, M+4)
            for i in range(1, 5):
                isotope_mz = ion_mz + i * isotope_spacing
                isotope_tol = _resolve_tolerance(
                    isotope_mz, mz_tolerance, normalized_unit
                )
                iso_idx = _find_peak_index(
                    target_mz, isotope_mz, isotope_tol, matched_indices
                )
                if iso_idx is not None:
                    matched_indices.add(iso_idx)
                    ion_intensity += target_intensities[iso_idx]
                    matched_target_intensity += target_intensities[iso_idx]

            # Record total intensity for this ion (M0 + isotopes)
            matched_ion_intensities_incl_isotopic_env.append(ion_intensity)
        else:
            # No match - record 0.0 for aligned list
            aligned_m0_intensities.append(0.0)

    return IonMatchResult(
        _ratio(num_matches, len(source_mz)),
        _ratio(matched_target_intensity, total_target_intensity),
        matched_ion_annotations,
        matched_ion_mz,
        matched_ion_intensities_incl_isotopic_env,
        aligned_m0_intensities,
    )


def compute_ion_identifications(
    dataset: pd.DataFrame,
    source_mz_column: str,
    source_annotation_column: str,
    source_intensity_column: str,
    *,
    mz_tolerance: float,
    mz_tolerance_unit: str,
    predictions: Optional[List[str]] = None,
) -> IonIdentificationResult:
    """Computes the ion match rate, match intensity, longest b series, longest y series, complementary ion count, max ion gap, b/y intensity ratio, normalised spectral angle and fast cross-correlation score for each spectrum in the dataset.

    Args:
        dataset: DataFrame containing the mass spectrum data.
        source_mz_column: Column name containing the theoretical m/z values.
        source_annotation_column: Column name containing the ion annotations.
        source_intensity_column: Column name containing the theoretical intensities.
        mz_tolerance: Tolerance magnitude.
        mz_tolerance_unit: Unit for ``mz_tolerance``; ``"ppm"`` or ``"da"`` (case-insensitive).
        predictions: Optional list of tokenised predictions for each spectrum. If not provided, the peptide length will be inferred from the column "predictions" in the metadata.

    Returns:
        :class:`IonIdentificationResult` with one tuple per feature column.
        Access fields by name; positional unpacking is no longer supported.

    Raises:
        ValueError: If ``mz_tolerance`` is not numeric or ``mz_tolerance_unit`` is invalid.
    """
    _validate_mz_tolerance(mz_tolerance, mz_tolerance_unit)

    per_row_match_results: List[
        Tuple[float, float, int, int, int, float, float, float, float]
    ] = []

    for row_idx, (_, row) in enumerate(dataset.iterrows()):
        match = find_matching_ions(
            source_mz=row[source_mz_column],
            target_mz=row["mz_array"],
            target_intensities=row["intensity_array"],
            source_annotations=row[source_annotation_column],
            mz_tolerance=mz_tolerance,
            mz_tolerance_unit=mz_tolerance_unit,
        )

        # Compute the longest consecutive run of matched fragment ions
        longest_b_series = compute_longest_ion_series(
            match.matched_ion_annotations, "b"
        )
        longest_y_series = compute_longest_ion_series(
            match.matched_ion_annotations, "y"
        )
        # Compute the number of bond positions where both b and y ions are matched
        peptide_length = (
            len(predictions[row_idx])
            if predictions is not None
            else len(row["prediction"])
        )
        complementary_ion_count = compute_complementary_ion_count(
            match.matched_ion_annotations,
            peptide_length,
        )
        # Compute the largest gap between consecutive matched fragment ions
        max_ion_gap = compute_max_ion_gap(match.matched_ion_mz)
        # Compute the ratio of b-ion to y-ion intensities
        b_y_intensity_ratio = compute_b_y_intensity_ratio(
            match.matched_ion_annotations,
            match.matched_ion_intensities_incl_isotopic_env,
        )
        # Compute the normalised spectral angle between theoretical and aligned matched observed intensities
        spectral_angle = compute_spectral_angle(
            row[source_intensity_column], match.aligned_m0_intensities
        )
        # Compute the fast xcorr score
        xcorr = compute_xcorr(
            observed_mz=row["mz_array"],
            observed_intensities=row["intensity_array"],
            theoretical_mz=row[source_mz_column],
        )

        per_row_match_results.append(
            (
                match.match_rate,
                match.match_intensity,
                longest_b_series,
                longest_y_series,
                complementary_ion_count,
                max_ion_gap,
                b_y_intensity_ratio,
                spectral_angle,
                xcorr,
            )
        )

    if not per_row_match_results:
        return IonIdentificationResult((), (), (), (), (), (), (), (), ())

    return IonIdentificationResult(*zip(*per_row_match_results))


def extract_fragment_ion_charge(annotation: Union[bytes, str]) -> int:
    """Extract the charge states from ion annotations.

    Args:
        annotation: Ion annotation from Koina (e.g., "b1+2", "y2+1", "b3+3").

    Returns:
        Charge of the fragment ion. (e.g. 1, 2, 3)
    """
    label = annotation.decode() if isinstance(annotation, bytes) else str(annotation)
    charge = label.split("+")[1]  # e.g. "1"
    return int(charge)


########################################################
# Ion Coverage Features
########################################################


def compute_longest_ion_series(
    matched_ion_annotations: List[str], ion_type: str
) -> int:
    """Find the longest consecutive run of matched fragment ions.

    Counts the maximum number of consecutive fragment ions of the specified type
    (e.g., b1, b2, b3 = 3 consecutive) among the matched peaks only.

    Args:
        matched_ion_annotations: Ion annotations for matched peaks only (E.g. "b1+1", "y2+2").
        ion_type: The ion type to count, either "b" or "y".

    Returns:
        Length of the longest consecutive run. Returns 0 if no ions matched.
    """
    indices = []
    for anno in matched_ion_annotations:
        # Handle annotations like "b2+2", "y3+3"
        # Extract the base ion type and index
        if anno.startswith(ion_type):
            # Remove charge suffix if present (e.g., "b2+2" -> "b2")
            base = anno.split("+")[0]
            if base[1:].isdigit():
                indices.append(int(base[1:]))

    if not indices:
        return 0

    indices = sorted(set(indices))

    max_run = current_run = 1
    for i in range(1, len(indices)):
        if indices[i] == indices[i - 1] + 1:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1

    return max_run


def compute_complementary_ion_count(
    matched_ion_annotations: List[str], peptide_length: int
) -> int:
    """Count bond positions where both b and y ions are matched.

    For a peptide of length n, bond position i produces b_i and y_(n-1-i).
    Finding both ions for the same bond provides stronger evidence.

    Args:
        matched_ion_annotations: Ion annotations for matched peaks only (E.g. "b1+1", "y2+2").
        peptide_length: Number of amino acid residues in the peptide.

    Returns:
        Number of bond positions where both complementary b and y ions matched.
    """
    b_indices = set()
    y_indices = set()

    for ann in matched_ion_annotations:
        # Handle charge states: "b1", "b2+2", "y3+3"
        base = ann.split("+")[0]
        if base.startswith("b") and base[1:].isdigit():
            b_indices.add(int(base[1:]))
        elif base.startswith("y") and base[1:].isdigit():
            y_indices.add(int(base[1:]))

    # For peptide of length n: bond i produces b_i and y_(n-i)
    # e.g., ACDK (length 4): b1 pairs with y3, b2 pairs with y2, b3 pairs with y1
    return sum(1 for i in b_indices if (peptide_length - i) in y_indices)


def compute_max_ion_gap(matched_mz: List[float]) -> float:
    """Compute the largest gap between consecutive matched fragment ions.

    Uses the m/z values of the matched theoretical fragment ions, without accounting for the isotopic envelope.

    Args:
        matched_mz: List of m/z values for matched fragment ions.

    Returns:
        Maximum gap in Daltons. Returns 0.0 if fewer than 2 ions matched.
    """
    if len(matched_mz) < 2:
        return 0.0

    sorted_mz = sorted(matched_mz)
    return max(sorted_mz[i + 1] - sorted_mz[i] for i in range(len(sorted_mz) - 1))


########################################################
# Intensity-based Features
########################################################


def compute_b_y_intensity_ratio(
    matched_ion_annotations: List[str],
    matched_ion_intensities_incl_isotopic_env: List[float],
    epsilon: float = 1e-8,
) -> float:
    """Compute the ratio of b-ion to y-ion intensities.

    Sums intensities for all b-ions and y-ions separately (including their isotopic
    envelopes), then returns b_total / (y_total + epsilon). The epsilon ensures
    numerical stability when no y-ions are matched, while still producing a high
    ratio that indicates the absence of y-ions.

    Args:
        matched_ion_annotations: Ion annotations for matched peaks (e.g. "b1+1", "y2+2").
        matched_ion_intensities_incl_isotopic_env: Intensity for each matched ion (including isotopic envelope).
        epsilon: Small value added to y-ion intensity for numerical stability.
            Defaults to 1e-8.

    Returns:
        Ratio of b-ion to y-ion intensities. Returns 0.0 if no ions are matched.
    """
    if not matched_ion_annotations:
        return 0.0

    b_intensity = 0.0
    y_intensity = 0.0

    for annotation, intensity in zip(
        matched_ion_annotations, matched_ion_intensities_incl_isotopic_env
    ):
        if annotation.startswith("b"):
            b_intensity += intensity
        elif annotation.startswith("y"):
            y_intensity += intensity

    return b_intensity / (y_intensity + epsilon)


def compute_spectral_angle(
    theoretical_ion_intensities: Union[List[float], float],
    aligned_observed_ion_intensities: List[float],
) -> float:
    """Compute the normalised spectral angle similarity score between the theoretical and aligned observed spectra.

    The intensity lists must align by m/z values (same length, with zeros for unmatched
    observed ions).

    Args:
        theoretical_ion_intensities: Intensity for each theoretical ion. May be NaN/float
            for missing data rows.
        aligned_observed_ion_intensities: Aligned observed intensities (same length as
            theoretical, with 0.0 for unmatched ions).

    Returns:
        Normalised spectral angle similarity score. 1.0 indicates perfect correlation, 0.0 indicates perfect anti-correlation.
        Returns 0.0 for missing data or no matches.
    """
    # Handle missing data (NaN theoretical intensities)
    if isinstance(theoretical_ion_intensities, float) and isnan(
        theoretical_ion_intensities
    ):
        return 0.0

    # Handle edge cases: empty lists or all zeros in observed
    if not theoretical_ion_intensities or not aligned_observed_ion_intensities:
        return 0.0

    theoretical_arr = np.array(theoretical_ion_intensities)
    observed_arr = np.array(aligned_observed_ion_intensities)

    if len(theoretical_arr) != len(observed_arr):
        raise ValueError(
            "The intensity lists must align by m/z values.\n"
            "This means every theoretical ion must have an observed intensity "
            "or a zero intensity in the aligned observed intensity list."
        )

    # Compute L2 norms
    theoretical_norm = np.linalg.norm(theoretical_arr)
    observed_norm = np.linalg.norm(observed_arr)

    # Handle edge case: no observed matches (all zeros) or zero theoretical intensities
    if theoretical_norm == 0.0 or observed_norm == 0.0:
        return 0.0

    # Compute normalized dot product
    dot_product = np.dot(theoretical_arr, observed_arr) / (
        theoretical_norm * observed_norm
    )

    # Clamp to [-1, 1] to handle floating point errors
    dot_product = np.clip(dot_product, -1.0, 1.0)

    return 1 - (2 * np.arccos(dot_product) / np.pi)


########################################################
# Cross-correlation Score (xcorr)
########################################################


def _bin_observed_spectrum(
    observed_mz: List[float],
    observed_intensities: List[float],
    num_bins: int,
    bin_size: float,
    bin_offset: float,
) -> np.ndarray:
    """Bin an observed spectrum with sqrt intensity compression.

    Places each peak into a near-unit-dalton bin, taking the square root of
    its intensity. When multiple peaks land in the same bin, the maximum
    sqrt-intensity is kept.

    Args:
        observed_mz: m/z values of the observed spectrum.
        observed_intensities: Intensities corresponding to observed_mz.
        num_bins: Total number of bins in the output array.
        bin_size: Width of each m/z bin in Daltons.
        bin_offset: Fractional offset for bin assignment.

    Returns:
        Array of length num_bins with sqrt-compressed, max-per-bin intensities.
    """
    binned = np.zeros(num_bins)
    for mz, intensity in zip(observed_mz, observed_intensities):
        bin_idx = int(mz / bin_size + bin_offset)
        if 0 <= bin_idx < num_bins:
            sqrt_intensity = np.sqrt(max(intensity, 0.0))
            if sqrt_intensity > binned[bin_idx]:
                binned[bin_idx] = sqrt_intensity
    return binned


def _normalize_windows(
    spectrum: np.ndarray,
    num_windows: int,
) -> None:
    """Normalize maximum intensity within equal m/z windows (in-place).

    Divides the spectrum into num_windows equal regions and scales each so
    that its maximum intensity equals XCORR_WINDOW_NORM_VALUE.

    Args:
        spectrum: Binned spectrum array, modified in-place.
        num_windows: Number of equal-width windows.
    """
    num_bins = len(spectrum)
    window_size = max(num_bins // num_windows, 1)
    for w in range(num_windows):
        start = w * window_size
        end = min(start + window_size, num_bins) if w < num_windows - 1 else num_bins
        window = spectrum[start:end]
        max_val = window.max()
        if max_val > 0:
            spectrum[start:end] = window * (XCORR_WINDOW_NORM_VALUE / max_val)


def _subtract_background(
    spectrum: np.ndarray,
    max_xcorr_offset: int,
) -> np.ndarray:
    """Subtract local background using the fast xcorr preprocessing.

    For each bin i, computes:
        y'[i] = y[i] - (sum of y[i-offset..i+offset] excluding y[i]) / (2 * offset)

    Uses a cumulative sum for O(n) efficiency.

    Args:
        spectrum: Window-normalized binned spectrum.
        max_xcorr_offset: Number of bins in each direction for background.

    Returns:
        Background-subtracted spectrum.
    """
    num_bins = len(spectrum)
    cumsum = np.concatenate(([0.0], np.cumsum(spectrum)))
    lo = np.maximum(0, np.arange(num_bins) - max_xcorr_offset)
    hi = np.minimum(num_bins, np.arange(num_bins) + max_xcorr_offset + 1)
    window_sums = cumsum[hi] - cumsum[lo]
    divisor = 2 * max_xcorr_offset
    return spectrum - (window_sums - spectrum) / divisor


def compute_xcorr(
    observed_mz: List[float],
    observed_intensities: List[float],
    theoretical_mz: Union[List[float], float],
    bin_size: float = XCORR_BIN_SIZE,
    bin_offset: float = XCORR_BIN_OFFSET,
    num_windows: int = XCORR_NUM_WINDOWS,
    max_xcorr_offset: int = XCORR_MAX_OFFSET,
) -> float:
    """Compute the SEQUEST fast xcorr score between observed and theoretical spectra.

    Implements the fast cross-correlation score from Eng et al. (2008). The observed
    spectrum is preprocessed by binning into near-unit-dalton bins with sqrt intensity
    compression, normalizing peak intensities within equal m/z windows, and subtracting
    the local background (mean of ±max_xcorr_offset shifted spectra). The xcorr score
    is the dot product of the preprocessed observed spectrum with a binary theoretical
    spectrum that has 1.0 at each predicted fragment ion bin.

    Reference:
        Eng JK, Fischer B, Grossmann J, Maccoss MJ. A fast SEQUEST cross correlation
        algorithm. J Proteome Res. 2008 Oct;7(10):4598-602.

    Args:
        observed_mz: m/z values of the observed (acquired) spectrum.
        observed_intensities: Intensities corresponding to observed_mz.
        theoretical_mz: m/z values of theoretical fragment ions from intensity
            prediction. May be NaN (float) for missing predictions.
        bin_size: Width of each m/z bin in Daltons. Defaults to 1.0005079.
        bin_offset: Fractional offset for bin assignment. Defaults to 0.4.
        num_windows: Number of equal-width m/z windows for intensity normalization.
            Defaults to 10.
        max_xcorr_offset: Number of bins in each direction for background estimation.
            The background is divided by 2 * max_xcorr_offset. Defaults to 75.

    Returns:
        The xcorr score. Returns 0.0 for missing/empty inputs.
    """
    if isinstance(theoretical_mz, float):
        return 0.0
    if len(observed_mz) == 0 or len(theoretical_mz) == 0:
        return 0.0

    max_mz = max(observed_mz)
    num_bins = int(max_mz / bin_size + bin_offset) + 1

    observed_binned = _bin_observed_spectrum(
        observed_mz, observed_intensities, num_bins, bin_size, bin_offset
    )
    _normalize_windows(observed_binned, num_windows)
    processed = _subtract_background(observed_binned, max_xcorr_offset)

    theoretical_binned = np.zeros(num_bins)
    for mz in theoretical_mz:
        bin_idx = int(mz / bin_size + bin_offset)
        if 0 <= bin_idx < num_bins:
            theoretical_binned[bin_idx] = 1.0

    return float(np.dot(theoretical_binned, processed))
