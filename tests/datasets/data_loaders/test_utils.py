"""Tests for shared dataset loader utilities."""

import numpy as np
import pandas as pd
import polars as pl
import pytest

from instanovo.utils.metrics import Metrics
from instanovo.utils.residues import ResidueSet

from winnow.datasets.data_loaders import utils as data_utils

RESIDUE_MASSES = {
    "A": 71.037114,
    "G": 57.021464,
    "P": 97.052764,
    "E": 129.042593,
    "L": 113.084064,
    "I": 113.084064,
}
REMAPPING = {"M[Oxidation]": "M[UniMod:35]"}


def test_prediction_aliases_warn_once_for_all_conflicts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    aliases = data_utils.prediction_column_aliases(
        ["prediction", "raw_prediction", "confidence", "token_scores"],
        ["prediction", "confidence", "token_scores"],
        ["raw_prediction", "token_scores"],
        "test",
        [],
    )
    assert aliases == {"confidence": "confidence_test", "prediction": "prediction_test"}
    assert len(caplog.records) == 1
    assert all(alias in caplog.text for alias in aliases.values())


@pytest.mark.parametrize("in_spectra", [False, True])
def test_prediction_aliases_reject_an_existing_suffixed_name(in_spectra: bool) -> None:
    columns = ["confidence", "score"]
    spectra: list[str] = []
    (spectra if in_spectra else columns).append("confidence_test")
    with pytest.raises(ValueError, match="confidence_test"):
        data_utils.prediction_column_aliases(
            columns, ["confidence"], ["score"], "test", spectra
        )


@pytest.fixture()
def metrics() -> Metrics:
    return Metrics(
        residue_set=ResidueSet(
            residue_masses=RESIDUE_MASSES,
            residue_remapping=REMAPPING,
        )
    )


class TestHasGroundTruthSequenceLabels:
    """Tests for ground-truth sequence detection at load time."""

    def test_true_when_sequence_has_content(self):
        df = pl.DataFrame({"sequence": ["PEPTIDE"], "charge": [2]})
        assert data_utils.has_ground_truth_sequence_labels(df) is True

    def test_true_when_sequence_has_at_least_one_non_empty_value(self):
        df = pl.DataFrame({"sequence": ["PEPTIDE", "", None], "charge": [2, 3, 4]})
        assert data_utils.has_ground_truth_sequence_labels(df) is True
        assert len(df) == 3

    def test_false_when_sequence_column_missing(self):
        df = pl.DataFrame({"charge": [2]})
        assert data_utils.has_ground_truth_sequence_labels(df) is False

    def test_false_when_sequence_column_all_empty(self):
        df = pl.DataFrame({"sequence": ["", "   ", None], "charge": [2, 3, 4]})
        assert data_utils.has_ground_truth_sequence_labels(df) is False

    def test_load_spectrum_data_drops_empty_sequence_column(self, tmp_path):
        df = pl.DataFrame({"sequence": ["", None], "charge": [2, 3]})
        path = tmp_path / "empty_labels.parquet"
        df.write_parquet(path)

        loaded, has_labels = data_utils.load_spectrum_data(path)

        assert has_labels is False
        assert "sequence" not in loaded.columns


class TestIsValidPeptideTokens:
    """Validity checks apply identically to sequence and prediction cells."""

    @pytest.mark.parametrize(
        "value",
        [
            ["A", "G"],
            ("A", "G"),
            np.array(["A", "G"], dtype=object),
            pl.Series(["A", "G"]),
        ],
    )
    def test_valid_non_empty_containers(self, value: object) -> None:
        assert data_utils.is_valid_peptide_tokens(value) is True

    @pytest.mark.parametrize(
        "value",
        [
            None,
            [],
            np.array([]),
            pl.Series([]),
            "",
            "PEPTIDE",
            float("nan"),
            pd.NA,
        ],
    )
    def test_invalid_values(self, value: object) -> None:
        assert data_utils.is_valid_peptide_tokens(value) is False

    def test_as_token_list_matches_validity(self):
        assert data_utils.is_valid_peptide_tokens(["A", "G"]) == (
            data_utils.as_token_list(["A", "G"]) is not None
        )


class TestNormalizePeptideCell:
    def test_string_splits_and_remaps(self, metrics: Metrics) -> None:
        tokens = data_utils.normalize_peptide_cell(
            "AG",
            metrics,
            residue_remapping=REMAPPING,
        )
        assert tokens == ["A", "G"]

    def test_leucine_preserved_by_default(self, metrics: Metrics) -> None:
        tokens = data_utils.normalize_peptide_cell(
            ["A", "L"],
            metrics,
            residue_remapping=REMAPPING,
        )
        assert tokens == ["A", "L"]

    def test_leucine_mapped_when_legacy_flag_true(self, metrics: Metrics) -> None:
        tokens = data_utils.normalize_peptide_cell(
            ["A", "L"],
            metrics,
            residue_remapping=REMAPPING,
            output_leucine_as_isoleucine=True,
        )
        assert tokens == ["A", "I"]

    def test_string_leucine_legacy_without_corrupting_mod_names(
        self, metrics: Metrics
    ) -> None:
        """Uppercase L inside a modification name must not be rewritten before split."""
        remapping = {"C[Labelled]": "C[UniMod:999]"}
        tokens = data_utils.normalize_peptide_cell(
            "AC[Labelled]L",
            metrics,
            residue_remapping=remapping,
            output_leucine_as_isoleucine=True,
        )
        assert tokens == ["A", "C[UniMod:999]", "I"]

    def test_modification_remapping_on_list_input(self, metrics: Metrics) -> None:
        tokens = data_utils.normalize_peptide_cell(
            ["M[Oxidation]", "A"],
            metrics,
            residue_remapping=REMAPPING,
        )
        assert tokens == ["M[UniMod:35]", "A"]

    def test_require_label_false_for_absent(self, metrics: Metrics) -> None:
        assert (
            data_utils.normalize_peptide_cell(
                None,
                metrics,
                residue_remapping=REMAPPING,
                require_label=True,
            )
            is None
        )

    @pytest.mark.parametrize(
        "value",
        [
            np.array(["P", "E"], dtype=object),
            pl.Series(["P", "E"]),
        ],
    )
    def test_accepts_ndarray_and_polars_series(
        self, metrics: Metrics, value: object
    ) -> None:
        tokens = data_utils.normalize_peptide_cell(
            value,
            metrics,
            residue_remapping=REMAPPING,
        )
        assert tokens == ["P", "E"]


class TestCoerceBoolLabels:
    def test_bool_series_passes(self):
        series = pd.Series([True, False, True])
        result = data_utils.coerce_bool_labels(series, "correct")
        assert result.dtype == bool
        assert result.tolist() == [True, False, True]

    def test_numeric_zero_one_passes(self):
        series = pd.Series([1, 0, 1.0])
        result = data_utils.coerce_bool_labels(series, "proteome_hit")
        assert result.tolist() == [True, False, True]

    def test_object_bool_cells_pass(self):
        series = pd.Series([True, False], dtype=object)
        result = data_utils.coerce_bool_labels(series, "proteome_hit")
        assert result.tolist() == [True, False]

    def test_nullable_boolean_with_na_raises(self):
        series = pd.Series([True, pd.NA, False], dtype="boolean")
        with pytest.raises(ValueError, match="contains missing values"):
            data_utils.coerce_bool_labels(series, "proteome_hit")

    def test_none_in_object_series_raises(self):
        series = pd.Series([True, None, False])
        with pytest.raises(ValueError, match="contains missing values"):
            data_utils.coerce_bool_labels(series, "proteome_hit")

    def test_string_labels_raise(self):
        series = pd.Series(["true", "false"])
        with pytest.raises(ValueError, match="must be a boolean or numeric series"):
            data_utils.coerce_bool_labels(series, "proteome_hit")

    def test_empty_series_passes(self):
        series = pd.Series([], dtype=bool)
        result = data_utils.coerce_bool_labels(series, "correct")
        assert result.tolist() == []


class TestLabelledTrainingMask:
    def test_requires_valid_sequence_when_sequence_present(self):
        metadata = pd.DataFrame(
            {
                "sequence": [["A"], None, ["B"]],
                "correct": [True, False, False],
            }
        )
        with pytest.raises(ValueError, match="'valid_sequence' column"):
            data_utils.labelled_training_mask(metadata)

    def test_requires_correct_when_sequence_present(self):
        metadata = pd.DataFrame(
            {
                "sequence": [["A"], None, ["B"]],
                "valid_sequence": [True, False, True],
            }
        )
        with pytest.raises(ValueError, match="'correct' column"):
            data_utils.labelled_training_mask(metadata)

    def test_uses_existing_valid_sequence_column(self):
        metadata = pd.DataFrame(
            {
                "valid_sequence": [True, False, True],
                "sequence": [["A"], None, ["B"]],
                "correct": [True, False, False],
            }
        )
        assert data_utils.labelled_training_mask(metadata).tolist() == [
            True,
            False,
            True,
        ]
        assert "valid_sequence" in metadata.columns

    def test_all_rows_eligible_without_sequence_column(self):
        metadata = pd.DataFrame({"confidence": [0.9, 0.8]})
        assert data_utils.labelled_training_mask(metadata).tolist() == [True, True]

    def test_require_labelled_rows_raises_when_empty(self):
        metadata = pd.DataFrame(
            {
                "sequence": [None],
                "valid_sequence": [False],
                "correct": [False],
            }
        )
        with pytest.raises(ValueError, match="valid_sequence=True"):
            data_utils.require_labelled_rows(metadata, context="Test context")

    def test_require_labelled_rows_returns_mask_when_eligible(self):
        metadata = pd.DataFrame(
            {
                "sequence": [["A"], None],
                "valid_sequence": [True, False],
                "correct": [True, False],
            }
        )
        mask = data_utils.require_labelled_rows(metadata, context="Test context")
        assert mask.tolist() == [True, False]


class TestRowEvaluation:
    def test_row_num_matches_and_correct(self, metrics: Metrics) -> None:
        assert (
            data_utils.row_num_matches(
                ["A", "G"],
                ["A", "G"],
                metrics,
                sequence_valid=True,
                prediction_valid=True,
            )
            == 2
        )
        assert (
            data_utils.row_num_matches(
                ["A", "G"],
                ["A", "G"],
                metrics,
                sequence_valid=False,
                prediction_valid=True,
            )
            == 0
        )
        assert data_utils.row_is_correct(
            2, ["A", "G"], ["A", "G"], sequence_valid=True, prediction_valid=True
        )
        assert not data_utils.row_is_correct(
            1, ["A", "G"], ["A", "G"], sequence_valid=True, prediction_valid=True
        )

    def test_row_num_matches_treats_l_and_i_as_equivalent(
        self, metrics: Metrics
    ) -> None:
        sequence = ["A", "L", "G"]
        prediction = ["A", "I", "G"]
        assert data_utils.row_num_matches(
            sequence,
            prediction,
            metrics,
            sequence_valid=True,
            prediction_valid=True,
        ) == len(sequence)
        assert data_utils.row_is_correct(
            len(sequence),
            sequence,
            prediction,
            sequence_valid=True,
            prediction_valid=True,
        )


class TestFinalizePeptideMetadata:
    @pytest.fixture()
    def labelled_fixture(self) -> dict[str, list]:
        return {
            "sequence": [["P", "E"], None],
            "prediction": [["P", "E"], ["P", "E"]],
        }

    def test_pandas_frame(self, metrics: Metrics, labelled_fixture: dict) -> None:
        metadata = pd.DataFrame(labelled_fixture)
        data_utils.finalize_peptide_metadata(
            metadata,
            metrics,
            has_labels=True,
            residue_remapping=REMAPPING,
        )
        assert metadata["valid_sequence"].tolist() == [True, False]
        assert metadata["valid_prediction"].tolist() == [True, True]
        assert metadata["correct"].tolist() == [True, False]
        assert metadata["num_matches"].tolist() == [2, 0]
        assert all(isinstance(v, list) for v in metadata["prediction"])

    def test_polars_frame(self, metrics: Metrics, labelled_fixture: dict) -> None:
        metadata = pl.DataFrame(labelled_fixture)
        result = data_utils.finalize_peptide_metadata(
            metadata,
            metrics,
            has_labels=True,
            residue_remapping=REMAPPING,
        )
        assert isinstance(result, pl.DataFrame)
        assert result["valid_sequence"].to_list() == [True, False]
        assert result["valid_prediction"].to_list() == [True, True]
        assert result["correct"].to_list() == [True, False]
        assert result["num_matches"].to_list() == [2, 0]

    def test_pandas_with_ndarray_cells(self, metrics: Metrics) -> None:
        metadata = pd.DataFrame(
            {
                "sequence": [np.array(["P", "E"], dtype=object)],
                "prediction": [np.array(["P", "E"], dtype=object)],
            }
        )
        data_utils.finalize_peptide_metadata(
            metadata,
            metrics,
            has_labels=True,
            residue_remapping=REMAPPING,
        )
        assert metadata["correct"].iloc[0]
        assert isinstance(metadata["prediction"].iloc[0], list)

    def test_empty_prediction_invalid(self, metrics: Metrics) -> None:
        metadata = pd.DataFrame(
            {
                "sequence": [["P", "E", "P"]],
                "prediction": [[]],
            }
        )
        data_utils.finalize_peptide_metadata(
            metadata,
            metrics,
            has_labels=True,
            residue_remapping=REMAPPING,
        )
        assert not metadata["valid_prediction"].iloc[0]
        assert metadata["num_matches"].iloc[0] == 0

    def test_unlabelled_sets_valid_prediction_only(self, metrics: Metrics) -> None:
        metadata = pd.DataFrame({"prediction": [["A", "G"]]})
        data_utils.finalize_peptide_metadata(
            metadata,
            metrics,
            has_labels=False,
            residue_remapping=REMAPPING,
        )
        assert metadata["valid_prediction"].iloc[0]
        assert "valid_sequence" not in metadata.columns

    def test_none_or_nan_score_marks_prediction_invalid(self, metrics: Metrics) -> None:
        metadata = pd.DataFrame(
            {
                "sequence": [["P", "E"], ["P", "E"], ["P", "E"]],
                "prediction": [["P", "E"], ["P", "E"], ["P", "E"]],
                "confidence": [0.9, None, float("nan")],
            }
        )
        data_utils.finalize_peptide_metadata(
            metadata,
            metrics,
            has_labels=True,
            residue_remapping=REMAPPING,
        )
        assert metadata["valid_prediction"].tolist() == [True, False, False]
        assert metadata["correct"].tolist() == [True, False, False]
        assert metadata["num_matches"].tolist() == [2, 0, 0]

    def test_polars_none_or_nan_score_marks_prediction_invalid(
        self, metrics: Metrics
    ) -> None:
        metadata = pl.DataFrame(
            {
                "sequence": [["P", "E"], ["P", "E"], ["P", "E"]],
                "prediction": [["P", "E"], ["P", "E"], ["P", "E"]],
                "confidence": [0.9, None, float("nan")],
            }
        )
        result = data_utils.finalize_peptide_metadata(
            metadata,
            metrics,
            has_labels=True,
            residue_remapping=REMAPPING,
        )
        assert result["valid_prediction"].to_list() == [True, False, False]
        assert result["correct"].to_list() == [True, False, False]
        assert result["num_matches"].to_list() == [2, 0, 0]

    def test_missing_score_column_skips_score_check(self, metrics: Metrics) -> None:
        metadata = pd.DataFrame(
            {
                "sequence": [["P", "E"]],
                "prediction": [["P", "E"]],
            }
        )
        data_utils.finalize_peptide_metadata(
            metadata,
            metrics,
            has_labels=True,
            residue_remapping=REMAPPING,
        )
        assert metadata["valid_prediction"].iloc[0]
