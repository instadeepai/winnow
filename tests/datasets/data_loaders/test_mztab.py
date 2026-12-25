"""Tests for MZTabDatasetLoader."""

import numpy as np
import polars as pl
import pytest

from winnow.datasets.data_loaders import MZTabDatasetLoader
from winnow.datasets.data_loaders import utils as data_utils


EXPERIMENT_NAME = "test"


def _finalize(loader, metadata, *, has_labels: bool = True):
    """Run shared peptide finalization with loader metrics/remapping."""
    return data_utils.finalize_peptide_metadata(
        metadata,
        loader.metrics,
        has_labels=has_labels,
        residue_remapping=loader.metrics.residue_set.residue_remapping,
        output_leucine_as_isoleucine=loader.output_leucine_as_isoleucine,
    )


def _normalize_peptide(
    loader, value: object, *, output_leucine_as_isoleucine: bool | None = None
) -> list[str] | None:
    """Normalize a peptide cell using loader metrics (string or token list)."""
    if output_leucine_as_isoleucine is None:
        output_leucine_as_isoleucine = loader.output_leucine_as_isoleucine
    return data_utils.normalize_peptide_cell(
        value,
        loader.metrics,
        residue_remapping=loader.metrics.residue_set.residue_remapping,
        output_leucine_as_isoleucine=output_leucine_as_isoleucine,
    )


class TestMZTabDatasetLoader:
    """Unit tests for MZTabDatasetLoader."""

    # ------------------------------------------------------------------
    # Fixtures
    # ------------------------------------------------------------------

    @pytest.fixture()
    def residue_masses(self):
        """Minimal residue masses used by the notation-remapping tests."""
        return {
            "G": 57.021464,
            "A": 71.037114,
            "S": 87.032028,
            "P": 97.052764,
            "M": 131.040485,
            "C": 103.009185,
            "N": 114.042927,
            "Q": 128.058578,
            # Modifications
            "M[UNIMOD:35]": 147.035400,
            "C[UNIMOD:4]": 160.030649,
            "N[UNIMOD:7]": 115.026943,
            "Q[UNIMOD:7]": 129.042594,
            # Terminal modifications
            "[UNIMOD:1]": 42.010565,
            "[UNIMOD:5]": 43.005814,
            "[UNIMOD:385]": -17.026549,
        }

    @pytest.fixture()
    def residue_remapping(self):
        """Residue remapping for Casanovo-specific notations to UNIMOD tokens.

        Note: N-terminal modifications don't need hyphens because remapping
        happens at the token level after tokenization (which strips hyphens).
        """
        return {
            "M+15.995": "M[UNIMOD:35]",  # Oxidation
            "Q+0.984": "Q[UNIMOD:7]",  # Deamidation
            "N+0.984": "N[UNIMOD:7]",  # Deamidation
            "+42.011": "[UNIMOD:1]",  # Acetylation
            "+43.006": "[UNIMOD:5]",  # Carbamylation
            "-17.027": "[UNIMOD:385]",  # Ammonia loss
            "C+57.021": "C[UNIMOD:4]",  # Carbamidomethylation
            "C[Carbamidomethyl]": "C[UNIMOD:4]",  # Carbamidomethylation
            "M[Oxidation]": "M[UNIMOD:35]",  # Oxidation
            "N[Deamidated]": "N[UNIMOD:7]",  # Deamidation
            "Q[Deamidated]": "Q[UNIMOD:7]",  # Deamidation
            # N-terminal modifications (no hyphens - handled at token level)
            "[Acetyl]": "[UNIMOD:1]",  # Acetylation
            "[Carbamyl]": "[UNIMOD:5]",  # Carbamylation
            "[Ammonia-loss]": "[UNIMOD:385]",  # Ammonia loss
        }

    @pytest.fixture()
    def mztab_loader(self, residue_masses, residue_remapping):
        """MZTabDatasetLoader with Casanovo-style remapping for notation tests."""
        return MZTabDatasetLoader(
            residue_masses=residue_masses,
            residue_remapping=residue_remapping,
        )

    @pytest.fixture()
    def loader(self, full_residue_masses, standard_remapping):
        """MZTabDatasetLoader with full residues for internal-method tests."""
        return MZTabDatasetLoader(
            residue_masses=full_residue_masses,
            residue_remapping=standard_remapping,
        )

    @pytest.fixture()
    def db_loader(self, full_residue_masses, standard_remapping):
        """Loader mapped to traditional database-search mzTab columns."""
        return MZTabDatasetLoader(
            residue_masses=full_residue_masses,
            residue_remapping=standard_remapping,
            load_beams=False,
            column_mapping={
                "predictions": "sequence",
                "confidence": "search_engine_score[1]",
                "token_scores": None,
            },
        )

    @pytest.fixture()
    def unsupported_residues_unimod_only(self):
        """List of invalid residues using only UNIMOD notation."""
        return [
            "N[UNIMOD:7]",  # Deamidated asparagine
            "Q[UNIMOD:7]",  # Deamidated glutamine
            "[UNIMOD:1]",  # N-terminal acetylation
            "[UNIMOD:5]",  # N-terminal carbamylation
            "[UNIMOD:385]",  # N-terminal ammonia loss
        ]

    # ------------------------------------------------------------------
    # Token remapping via data_utils.normalize_peptide_cell
    # ------------------------------------------------------------------

    def test_remap_tokens_residue_modifications(self, mztab_loader):
        """Test token-level remapping of residue modifications."""
        tokens = ["M+15.995", "P", "E", "P", "T", "I", "D", "E"]
        expected = ["M[UNIMOD:35]", "P", "E", "P", "T", "I", "D", "E"]
        assert _normalize_peptide(mztab_loader, tokens) == expected

        tokens = ["M[Oxidation]", "P", "E", "P", "T", "I", "D", "E"]
        assert _normalize_peptide(mztab_loader, tokens) == expected

    def test_remap_tokens_terminal_modifications(self, mztab_loader):
        """Test token-level remapping of N-terminal modifications."""
        tokens = ["+42.011", "P", "E", "P", "T", "I", "D", "E"]
        expected = ["[UNIMOD:1]", "P", "E", "P", "T", "I", "D", "E"]
        assert _normalize_peptide(mztab_loader, tokens) == expected

        tokens = ["[Acetyl]", "P", "E", "P", "T", "I", "D", "E"]
        assert _normalize_peptide(mztab_loader, tokens) == expected

    def test_remap_tokens_no_modifications(self, mztab_loader):
        """Test that unmodified tokens pass through unchanged."""
        tokens = ["P", "E", "P", "T", "I", "D", "E"]
        assert _normalize_peptide(mztab_loader, tokens) == tokens

    def test_remap_tokens_already_unimod(self, mztab_loader):
        """Test that tokens already in Proforma format are unchanged."""
        tokens = ["M[UNIMOD:35]", "P", "E", "P", "T", "I", "D", "E"]
        assert _normalize_peptide(mztab_loader, tokens) == tokens

    # ------------------------------------------------------------------
    # Token remapping integration – Casanovo ↔ invalid residue detection
    # ------------------------------------------------------------------

    def test_casanovo_tokens_map_to_invalid_unimod(
        self, residue_masses, unsupported_residues_unimod_only
    ):
        """Test that Casanovo tokens are detected as invalid after tokenization and remapping."""
        residue_remapping = {
            "Q+0.984": "Q[UNIMOD:7]",
            "N+0.984": "N[UNIMOD:7]",
            "+42.011": "[UNIMOD:1]",
            "+43.006": "[UNIMOD:5]",
            "-17.027": "[UNIMOD:385]",
            # No hyphens needed - tokenizer strips them
            "[Acetyl]": "[UNIMOD:1]",
            "[Carbamyl]": "[UNIMOD:5]",
            "[Ammonia-loss]": "[UNIMOD:385]",
            "N[Deamidated]": "N[UNIMOD:7]",
            "Q[Deamidated]": "Q[UNIMOD:7]",
        }

        loader = MZTabDatasetLoader(
            residue_masses=residue_masses,
            residue_remapping=residue_remapping,
        )

        # Test sequences with Casanovo notation that should be remapped
        casanovo_sequences = [
            ("PEPTIDEQ+0.984", "Q[UNIMOD:7]"),  # Deamidation
            ("N+0.984PEPTIDE", "N[UNIMOD:7]"),  # Deamidation
            ("+42.011PEPTIDE", "[UNIMOD:1]"),  # Acetylation
            ("+43.006PEPTIDE", "[UNIMOD:5]"),  # Carbamylation
            ("-17.027PEPTIDE", "[UNIMOD:385]"),  # Ammonia loss
            ("[Acetyl]-PEPTIDE", "[UNIMOD:1]"),  # Acetylation (named, with hyphen)
            ("[Carbamyl]-PEPTIDE", "[UNIMOD:5]"),  # Carbamylation (named, with hyphen)
            (
                "[Ammonia-loss]-PEPTIDE",
                "[UNIMOD:385]",
            ),  # Ammonia loss (named, with hyphen)
            ("PEPTIN[Deamidated]E", "N[UNIMOD:7]"),  # Deamidation (named)
            ("Q[Deamidated]PEPTIDE", "Q[UNIMOD:7]"),  # Deamidation (named)
        ]

        for casanovo_seq, expected_token in casanovo_sequences:
            # Tokenize first (regex strips hyphens from N-terminal mods)
            tokens = loader.metrics._split_peptide(casanovo_seq)
            remapped_tokens = _normalize_peptide(loader, tokens)

            # Verify that the remapped tokens contain the expected invalid token
            assert expected_token in remapped_tokens, (
                f"Expected token {expected_token} not found in {remapped_tokens} "
                f"(from {casanovo_seq} -> tokens {tokens})"
            )

            # Verify that the token is in the invalid list
            assert expected_token in unsupported_residues_unimod_only, (
                f"Residue {expected_token} should be in unsupported_residues list"
            )

    # ------------------------------------------------------------------
    # _load_spectrum_data
    # ------------------------------------------------------------------

    def test_load_spectrum_data_raises_for_unsupported_extension(
        self, loader, tmp_path
    ):
        path = tmp_path / "data.tsv"
        path.touch()
        with pytest.raises(ValueError, match="Unsupported file format"):
            loader._load_spectrum_data(path)

    def test_load_spectrum_data_reads_parquet(self, loader, tmp_path):
        df = pl.DataFrame({"charge": [2], "mz_array": [[100.0]]})
        path = tmp_path / "data.parquet"
        df.write_parquet(path)

        result_df, _ = loader._load_spectrum_data(path)
        assert "charge" in result_df.columns

    def test_load_spectrum_data_reads_ipc(self, loader, tmp_path):
        df = pl.DataFrame({"charge": [2], "mz_array": [[100.0]]})
        path = tmp_path / "data.ipc"
        df.write_ipc(path)

        result_df, _ = loader._load_spectrum_data(path)
        assert "charge" in result_df.columns

    def test_load_spectrum_data_detects_labels_when_sequence_present(
        self, loader, tmp_path
    ):
        df = pl.DataFrame({"sequence": ["PEPTIDE"], "charge": [2]})
        path = tmp_path / "data.parquet"
        df.write_parquet(path)

        _, has_labels = loader._load_spectrum_data(path)
        assert has_labels is True

    def test_load_spectrum_data_no_labels_when_sequence_absent(self, loader, tmp_path):
        df = pl.DataFrame({"charge": [2]})
        path = tmp_path / "data.parquet"
        df.write_parquet(path)

        _, has_labels = loader._load_spectrum_data(path)
        assert has_labels is False

    def test_load_spectrum_data_reads_mgf(self, loader, tmp_path):
        mgf_path = tmp_path / "spectra.mgf"
        mgf_path.write_text(
            "BEGIN IONS\n"
            "PEPMASS=500.0\n"
            "CHARGE=2+\n"
            "RTINSECONDS=100.0\n"
            "100.0 1.0\n"
            "END IONS\n",
            encoding="utf-8",
        )
        result_df, has_labels = loader._load_spectrum_data(mgf_path)
        assert "mz_array" in result_df.columns
        assert "intensity_array" in result_df.columns
        assert "precursor_mz" in result_df.columns
        assert "precursor_charge" in result_df.columns
        assert has_labels is False

    def test_load_spectrum_data_mgf_adds_row_order_spectrum_ids(self, loader, tmp_path):
        """MGF inputs always get experiment_name and row-order spectrum_id."""
        mgf_path = tmp_path / "spectra.mgf"
        mgf_path.write_text(
            "BEGIN IONS\nPEPMASS=500.0\nCHARGE=2+\n100.0 1.0\nEND IONS\n",
            encoding="utf-8",
        )
        result_df, _ = loader._load_spectrum_data(mgf_path)
        assert "experiment_name" in result_df.columns
        assert "spectrum_id" in result_df.columns
        assert result_df["experiment_name"][0] == "spectra"
        assert result_df["spectrum_id"][0] == "spectra:0"

    def test_load_spectrum_data_mgf_has_labels(self, loader, tmp_path):
        mgf_path = tmp_path / "labeled.mgf"
        mgf_path.write_text(
            "BEGIN IONS\nPEPMASS=500.0\nCHARGE=2+\nSEQ=PEPTIDE\n100.0 1.0\nEND IONS\n",
            encoding="utf-8",
        )
        _, has_labels = loader._load_spectrum_data(mgf_path)
        assert has_labels is True

    def test_load_spectrum_data_mgf_no_labels(self, loader, tmp_path):
        mgf_path = tmp_path / "unlabeled.mgf"
        mgf_path.write_text(
            "BEGIN IONS\nPEPMASS=500.0\nCHARGE=2+\n100.0 1.0\nEND IONS\n",
            encoding="utf-8",
        )
        _, has_labels = loader._load_spectrum_data(mgf_path)
        assert has_labels is False

    def test_load_spectrum_data_parquet_adds_row_order_spectrum_ids(
        self, loader, tmp_path
    ):
        df = pl.DataFrame({"charge": [2], "mz_array": [[100.0]]})
        path = tmp_path / "spec.parquet"
        df.write_parquet(path)
        result_df, _ = loader._load_spectrum_data(path)
        assert "experiment_name" in result_df.columns
        assert "spectrum_id" in result_df.columns
        assert result_df["experiment_name"][0] == "spec"
        assert result_df["spectrum_id"][0] == "spec:0"

    def test_load_spectrum_data_ipc_adds_row_order_spectrum_ids(self, loader, tmp_path):
        df = pl.DataFrame({"charge": [2], "mz_array": [[100.0]]})
        path = tmp_path / "spec.ipc"
        df.write_ipc(path)
        result_df, _ = loader._load_spectrum_data(path)
        assert "experiment_name" in result_df.columns
        assert "spectrum_id" in result_df.columns
        assert result_df["spectrum_id"][0] == "spec:0"

    def test_load_spectrum_data_uses_row_order_not_scan_number(self, loader, tmp_path):
        df = pl.DataFrame(
            {
                "charge": [2, 2],
                "scan_number": [100, 200],
                "mz_array": [[100.0], [200.0]],
            }
        )
        path = tmp_path / "spec.parquet"
        df.write_parquet(path)
        result_df, _ = loader._load_spectrum_data(path)
        assert result_df["spectrum_id"].to_list() == ["spec:0", "spec:1"]

    # ------------------------------------------------------------------
    # add_row_order_spectrum_ids / _parse_spectra_ref
    # ------------------------------------------------------------------

    def test_add_row_order_spectrum_ids_assigns_sequential_ids(self):
        df = pl.DataFrame({"charge": [2, 2]})
        result = data_utils.add_row_order_spectrum_ids(df, "spec")
        assert result["experiment_name"].to_list() == ["spec", "spec"]
        assert result["spectrum_id"].to_list() == ["spec:0", "spec:1"]

    def test_parse_spectra_ref_builds_namespaced_spectrum_id(
        self, minimal_predictions_df
    ):
        result = MZTabDatasetLoader._parse_spectra_ref(minimal_predictions_df, "run")
        # Preserves input row order; sorting by index is done in _process_predictions.
        assert result["index"].to_list() == [7, 42]
        assert result["spectrum_id"].to_list() == ["run:7", "run:42"]

    # ------------------------------------------------------------------
    # _load_dataset
    # ------------------------------------------------------------------

    def test_load_dataset_raises_for_non_mztab_extension(self, tmp_path):
        path = tmp_path / "preds.csv"
        path.touch()
        with pytest.raises(ValueError, match="Unsupported file format"):
            MZTabDatasetLoader._load_dataset(path)

    # ------------------------------------------------------------------
    # _process_predictions
    # ------------------------------------------------------------------

    @pytest.fixture()
    def minimal_predictions_df(self):
        """Minimal predictions DataFrame without aa_scores."""
        return pl.DataFrame(
            {
                "spectra_ref": ["ms_run[1]:index=7", "ms_run[1]:index=42"],
                "sequence": ["PEPTIDE", "ACGM"],
                "search_engine_score[1]": [0.9, 0.7],
            }
        )

    @pytest.fixture()
    def predictions_df_with_aa_scores(self):
        """Predictions DataFrame including Casanovo-style aa_scores."""
        return pl.DataFrame(
            {
                "spectra_ref": ["ms_run[1]:index=0"],
                "opt_ms_run[1]_proforma": ["PEP"],
                "search_engine_score[1]": [0.95],
                "opt_ms_run[1]_aa_scores": ["0.9,0.8,0.7"],
            }
        )

    def test_process_predictions_extracts_index_from_spectra_ref(
        self, db_loader, minimal_predictions_df
    ):
        result = db_loader._process_predictions(
            minimal_predictions_df,
            ["index"],
            is_casanovo=False,
            experiment_name=EXPERIMENT_NAME,
        )
        assert result["index"].to_list() == [7, 42]  # sorted by index ASC

    def test_process_predictions_preserves_modification_names_in_untokenised(
        self, db_loader
    ):
        df = pl.DataFrame(
            {
                "spectra_ref": ["ms_run[1]:index=0"],
                "sequence": ["PEPTC[Carbamidomethyl]DE"],
                "search_engine_score[1]": [0.9],
            }
        )
        result = db_loader._process_predictions(
            df, ["index"], is_casanovo=False, experiment_name=EXPERIMENT_NAME
        )
        assert result["prediction_untokenised"][0] == "PEPTC[Carbamidomethyl]DE"

    def test_normalize_preserves_leucine_by_default(self, loader):
        tokens = _normalize_peptide(loader, "PEPTLDE")
        assert tokens is not None
        assert "L" in tokens

    def test_normalize_replaces_leucine_when_legacy_flag(self, loader):
        tokens = _normalize_peptide(
            loader, "PEPTLDE", output_leucine_as_isoleucine=True
        )
        assert tokens is not None
        assert "L" not in tokens
        assert "I" in tokens

    def test_process_predictions_without_aa_scores_creates_null_token_scores(
        self, db_loader, minimal_predictions_df
    ):
        """Traditional search engines lack aa_scores; token_scores should be null."""
        result = db_loader._process_predictions(
            minimal_predictions_df,
            ["index"],
            is_casanovo=False,
            experiment_name=EXPERIMENT_NAME,
        )
        assert "token_scores" in result.columns
        assert result["token_scores"][0] is None

    def test_process_predictions_parses_aa_scores_as_list_of_floats(
        self, loader, predictions_df_with_aa_scores
    ):
        result = loader._process_predictions(
            predictions_df_with_aa_scores,
            ["index"],
            is_casanovo=True,
            experiment_name=EXPERIMENT_NAME,
        )
        token_scores = result["token_scores"][0].to_list()
        assert token_scores == pytest.approx([0.9, 0.8, 0.7])

    def test_process_predictions_sorted_by_index_asc_confidence_desc(self, db_loader):
        df = pl.DataFrame(
            {
                "spectra_ref": [
                    "ms_run[1]:index=1",
                    "ms_run[1]:index=0",
                    "ms_run[1]:index=1",
                ],
                "sequence": ["AA", "GG", "MM"],
                "search_engine_score[1]": [0.6, 0.9, 0.8],
            }
        )
        result = db_loader._process_predictions(
            df, ["index"], is_casanovo=False, experiment_name=EXPERIMENT_NAME
        )
        indices = result["index"].to_list()
        assert indices == sorted(indices)  # index ascending
        # For index=1, confidence 0.8 should come before 0.6
        idx1_rows = result.filter(pl.col("index") == 1)
        assert idx1_rows["confidence"][0] > idx1_rows["confidence"][1]

    # ------------------------------------------------------------------
    # normalize_peptide_cell (string inputs)
    # ------------------------------------------------------------------

    def test_normalize_splits_simple_sequence(self, loader):
        tokens = _normalize_peptide(loader, "PEPTIDE")
        assert tokens == ["P", "E", "P", "T", "I", "D", "E"]

    def test_normalize_strips_hyphen_from_nterm_modification(self, loader):
        tokens = _normalize_peptide(loader, "[Acetyl]-PEPTIDE")
        assert tokens is not None
        assert "[UNIMOD:1]" in tokens
        assert "-" not in tokens

    def test_normalize_remaps_modification_tokens(self, loader):
        tokens = _normalize_peptide(loader, "M[Oxidation]PEPTIDE")
        assert tokens is not None
        assert "M[UNIMOD:35]" in tokens
        assert "M[Oxidation]" not in tokens

    def test_normalize_remaps_carbamidomethyl_without_corrupting_name(self, loader):
        tokens = _normalize_peptide(loader, "GEEHC[Carbamidomethyl]GHLLQAHK")
        assert tokens is not None
        assert "C[UNIMOD:4]" in tokens
        assert tokens.count("L") == 2

    def test_normalize_unmodified_sequence_passes_through(self, loader):
        assert _normalize_peptide(loader, "ACGM") == ["A", "C", "G", "M"]

    # ------------------------------------------------------------------
    # _get_top_predictions
    # ------------------------------------------------------------------

    def test_get_top_predictions_returns_one_row_per_index(self, loader):
        # Pre-sorted: index ASC, confidence DESC within group
        df = pl.DataFrame(
            {
                "index": [0, 0, 1, 1],
                "confidence": [0.9, 0.5, 0.7, 0.3],
                "prediction_untokenised": ["A", "B", "C", "D"],
            }
        )
        result = loader._get_top_predictions(df, is_casanovo=False)
        assert len(result) == 2

    def test_get_top_predictions_keeps_highest_confidence(self, loader):
        df = pl.DataFrame(
            {
                "index": [0, 0, 1],
                "confidence": [0.9, 0.5, 0.7],
                "prediction_untokenised": ["A", "B", "C"],
            }
        )
        result = loader._get_top_predictions(df, is_casanovo=False)
        row_idx0 = result.filter(pl.col("index") == 0)
        assert row_idx0["confidence"][0] == pytest.approx(0.9)

    def test_get_top_predictions_casanovo_recovers_probability(self, loader):
        df = pl.DataFrame(
            {
                "index": [0],
                "confidence": [-0.18],
                "prediction_untokenised": ["PEP"],
            }
        )
        result = loader._get_top_predictions(df, is_casanovo=True)
        assert result["confidence"][0] == pytest.approx(0.82)

    # ------------------------------------------------------------------
    # _create_casanovo_beam_predictions
    # ------------------------------------------------------------------

    @pytest.fixture()
    def beam_predictions_df(self):
        """DataFrame in the format expected by _create_casanovo_beam_predictions."""
        return pl.DataFrame(
            {
                "index": pl.Series([0, 1], dtype=pl.Int64),
                "confidence": [0.9, 0.7],
                "prediction": [["P", "E", "P"], ["A", "C"]],
                "token_scores": pl.Series(
                    [[0.9, 0.8, 0.7], None], dtype=pl.List(pl.Float64)
                ),
            }
        )

    def test_create_casanovo_beam_predictions_returns_scored_sequences(
        self, loader, beam_predictions_df
    ):
        result = loader._create_casanovo_beam_predictions(beam_predictions_df, [0, 1])
        assert len(result) == 2
        assert result[0] is not None
        assert hasattr(result[0][0], "sequence")
        assert hasattr(result[0][0], "sequence_log_probability")

    def test_create_casanovo_beam_predictions_returns_none_for_missing_index(
        self, loader, beam_predictions_df
    ):
        """A requested index with no predictions in the df should produce None."""
        result = loader._create_casanovo_beam_predictions(beam_predictions_df, [0, 99])
        assert result[1] is None

    def test_create_casanovo_beam_predictions_preserves_order_of_valid_spectra_indices(
        self, loader, beam_predictions_df
    ):
        """Output list order must follow valid_spectra_indices, not df row order."""
        result = loader._create_casanovo_beam_predictions(beam_predictions_df, [1, 0])
        assert result[0][0].sequence == ["A", "C"]
        assert result[1][0].sequence == ["P", "E", "P"]

    def test_create_casanovo_beam_predictions_highest_confidence_first(self, loader):
        """Beam order follows native-score sort (highest confidence first)."""
        df = pl.DataFrame(
            {
                "index": pl.Series([0, 0, 0], dtype=pl.Int64),
                "confidence": [0.82, 0.05, -0.18],
                "prediction": [["HIGH"], ["MID"], ["LOW"]],
                "token_scores": pl.Series(
                    [None, None, None], dtype=pl.List(pl.Float64)
                ),
            }
        )
        result = loader._create_casanovo_beam_predictions(df, [0])
        assert result[0][0].sequence == ["HIGH"]
        assert result[0][1].sequence == ["MID"]
        assert result[0][2].sequence == ["LOW"]
        assert result[0][0].sequence_log_probability == pytest.approx(
            MZTabDatasetLoader._casanovo_raw_score_to_log_probability(0.82)
        )
        assert result[0][2].sequence_log_probability == pytest.approx(
            MZTabDatasetLoader._casanovo_raw_score_to_log_probability(-0.18)
        )

    def test_create_casanovo_beam_predictions_token_log_probs(self, loader):
        df = pl.DataFrame(
            {
                "index": pl.Series([0, 0], dtype=pl.Int64),
                "confidence": [0.9, 0.5],
                "prediction": [["P"], ["A"]],
                "token_scores": pl.Series(
                    [[0.4, 0.5, 0.6], [0.1, 0.2, 0.3]], dtype=pl.List(pl.Float64)
                ),
            }
        )
        result = loader._create_casanovo_beam_predictions(df, [0])
        assert result[0][0].sequence_log_probability == pytest.approx(np.log(0.9))
        assert result[0][0].token_log_probabilities == pytest.approx(
            [np.log(0.4), np.log(0.5), np.log(0.6)]
        )

    @pytest.mark.parametrize(
        "falsy_prediction",
        [None, []],
        ids=["none", "empty_list"],
    )
    def test_create_casanovo_beam_predictions_skips_falsy_runner_up(
        self, loader, falsy_prediction
    ):
        """Blank/missing runner-ups are dropped from beams, not stored as None."""
        df = pl.DataFrame(
            {
                "index": pl.Series([0, 0], dtype=pl.Int64),
                "confidence": [0.9, 0.2],
                "prediction": pl.Series(
                    [["P", "E", "P"], falsy_prediction], dtype=pl.List(pl.Utf8)
                ),
                "token_scores": pl.Series(
                    [[0.9, 0.8, 0.7], None], dtype=pl.List(pl.Float64)
                ),
            }
        )
        result = loader._create_casanovo_beam_predictions(df, [0])
        assert result[0] is not None
        assert len(result[0]) == 1
        assert result[0][0].sequence == ["P", "E", "P"]

    def test_create_casanovo_beam_predictions_skips_falsy_and_compacts_beam(
        self, loader
    ):
        """A falsy middle rank is dropped so the next valid candidate becomes beam[1]."""
        df = pl.DataFrame(
            {
                "index": pl.Series([0, 0, 0], dtype=pl.Int64),
                "confidence": [0.9, 0.5, 0.2],
                "prediction": pl.Series(
                    [["P", "E", "P"], None, ["A", "C"]], dtype=pl.List(pl.Utf8)
                ),
                "token_scores": pl.Series(
                    [None, None, None], dtype=pl.List(pl.Float64)
                ),
            }
        )
        result = loader._create_casanovo_beam_predictions(df, [0])
        assert result[0] is not None
        assert len(result[0]) == 2
        assert result[0][0].sequence == ["P", "E", "P"]
        assert result[0][1].sequence == ["A", "C"]

    def test_create_casanovo_beam_predictions_all_falsy_returns_none(self, loader):
        df = pl.DataFrame(
            {
                "index": pl.Series([0, 0], dtype=pl.Int64),
                "confidence": [0.9, 0.2],
                "prediction": pl.Series([None, []], dtype=pl.List(pl.Utf8)),
                "token_scores": pl.Series([None, None], dtype=pl.List(pl.Float64)),
            }
        )
        result = loader._create_casanovo_beam_predictions(df, [0])
        assert result[0] is None

    # ------------------------------------------------------------------
    # load() – validation
    # ------------------------------------------------------------------

    def test_load_raises_when_predictions_path_is_none(self, loader, tmp_path):
        with pytest.raises(ValueError, match="predictions_path is required"):
            loader.load(data_path=tmp_path)

    # ------------------------------------------------------------------
    # Casanovo detection, score transforms, beams, merge
    # ------------------------------------------------------------------

    def test_is_casanovo_mztab_detection(self):
        casanovo_df = pl.DataFrame({"search_engine": ["[MS, MS:1003281, Casanovo, ]"]})
        db_df = pl.DataFrame({"search_engine": ["[MS, MS:1001153, Comet, ]"]})
        assert MZTabDatasetLoader._is_casanovo_mztab(casanovo_df) is True
        assert MZTabDatasetLoader._is_casanovo_mztab(db_df) is False

    def test_casanovo_score_helpers(self):
        assert MZTabDatasetLoader._casanovo_score_to_probability(
            -0.18
        ) == pytest.approx(0.82)
        assert MZTabDatasetLoader._casanovo_score_to_probability(0.82) == pytest.approx(
            0.82
        )
        assert MZTabDatasetLoader._casanovo_raw_score_to_log_probability(
            0.82
        ) == pytest.approx(np.log(0.82))

    def test_validate_casanovo_native_psm_score_rejects_out_of_range(self):
        MZTabDatasetLoader._validate_casanovo_native_psm_score(-0.18)
        MZTabDatasetLoader._validate_casanovo_native_psm_score(1.0)
        with pytest.raises(ValueError, match="\\[-1, 1\\]"):
            MZTabDatasetLoader._validate_casanovo_native_psm_score(1.5)
        with pytest.raises(ValueError, match="log-probability"):
            MZTabDatasetLoader._validate_casanovo_native_psm_score(-1.5)

    def test_validate_casanovo_token_probability_rejects_out_of_range(self):
        MZTabDatasetLoader._validate_casanovo_token_probability(0.0)
        MZTabDatasetLoader._validate_casanovo_token_probability(1.0)
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            MZTabDatasetLoader._validate_casanovo_token_probability(-0.1)
        with pytest.raises(ValueError, match="Log-probability"):
            MZTabDatasetLoader._validate_casanovo_token_probability(1.1)

    def test_process_predictions_rejects_casanovo_psm_score_out_of_range(self, loader):
        df = pl.DataFrame(
            {
                "spectra_ref": ["ms_run[1]:index=0"],
                "opt_ms_run[1]_proforma": ["PEP"],
                "search_engine_score[1]": [1.2],
            }
        )
        with pytest.raises(ValueError, match="\\[-1, 1\\]"):
            loader._process_predictions(
                df, [], is_casanovo=True, experiment_name=EXPERIMENT_NAME
            )

    def test_process_predictions_rejects_log_probability_token_scores(self, loader):
        df = pl.DataFrame(
            {
                "spectra_ref": ["ms_run[1]:index=0"],
                "opt_ms_run[1]_proforma": ["PEP"],
                "search_engine_score[1]": [0.9],
                "opt_ms_run[1]_aa_scores": ["0.9,-0.1,0.7"],
            }
        )
        with pytest.raises(ValueError, match="\\[0, 1\\]"):
            loader._process_predictions(
                df, [], is_casanovo=True, experiment_name=EXPERIMENT_NAME
            )

    def test_process_predictions_drops_psm_sequence_when_not_prediction_column(
        self, loader
    ):
        """Casanovo PSM sequence must not leak into metadata as a ground-truth label."""
        df = pl.DataFrame(
            {
                "spectra_ref": ["ms_run[1]:index=0"],
                "sequence": ["PEPTIDE"],
                "opt_ms_run[1]_proforma": ["PEPTIDE"],
                "search_engine_score[1]": [0.9],
                "opt_ms_run[1]_aa_scores": ["0.9,0.8,0.7,0.6,0.5,0.4,0.3"],
            }
        )

        result = loader._process_predictions(
            df,
            spectrum_data_columns=["mz_array", "precursor_charge"],
            is_casanovo=True,
            experiment_name=EXPERIMENT_NAME,
        )

        assert "prediction_untokenised" in result.columns
        assert "sequence" not in result.columns

    def test_validate_load_beams_supported_raises_for_db_search(self):
        with pytest.raises(ValueError, match="load_beams=True is only supported"):
            MZTabDatasetLoader._validate_load_beams_supported(
                is_casanovo=False, load_beams=True
            )

    def test_merge_data_picks_higher_scoring_psm(self, db_loader):
        raw = pl.DataFrame(
            {
                "spectra_ref": [
                    "ms_run[1]:index=1",
                    "ms_run[1]:index=1",
                ],
                "sequence": ["LOW", "HIGH"],
                "search_engine_score[1]": [0.3, 0.9],
            }
        )
        spectrum = data_utils.add_row_order_spectrum_ids(
            pl.DataFrame(
                {
                    "charge": [2, 2],
                    "mz_array": [[100.0], [200.0]],
                }
            ),
            EXPERIMENT_NAME,
        )
        processed = db_loader._process_predictions(
            raw, [], is_casanovo=False, experiment_name=EXPERIMENT_NAME
        )
        processed = processed.with_columns(
            pl.col("prediction_untokenised").alias("prediction")
        )
        processed = _finalize(db_loader, processed, has_labels=False)
        top = db_loader._get_top_predictions(processed, is_casanovo=False)
        merged = db_loader._merge_data(spectrum, top)

        assert len(merged) == 1
        assert merged["prediction_untokenised"][0] == "HIGH"
        assert merged["confidence"][0] == pytest.approx(0.9)

    def test_missing_mapped_column_lists_available_columns(self, loader):
        df = pl.DataFrame(
            {
                "spectra_ref": ["ms_run[1]:index=0"],
                "search_engine_score[1]": [0.9],
            }
        )
        with pytest.raises(ValueError, match="opt_ms_run\\[1\\]_proforma"):
            loader._process_predictions(
                df, [], is_casanovo=True, experiment_name=EXPERIMENT_NAME
            )

    def test_invalid_spectra_ref_raises(self, db_loader):
        df = pl.DataFrame(
            {
                "spectra_ref": ["not-a-valid-ref"],
                "sequence": ["PEP"],
                "search_engine_score[1]": [0.9],
            }
        )
        with pytest.raises(ValueError, match="spectra_ref"):
            db_loader._process_predictions(
                df, [], is_casanovo=False, experiment_name=EXPERIMENT_NAME
            )

    # ------------------------------------------------------------------
    # _validate_joined_precursor_mz / end-to-end misaligned MGF detection
    # ------------------------------------------------------------------

    def test_validate_joined_precursor_mz_accepts_values_within_tolerance(self):
        """Matching precursor m/z values within tolerance pass validation."""
        merged = pl.DataFrame(
            {
                "spectrum_id": ["run:0", "run:1"],
                "precursor_mz": [500.2500, 612.8000],
                "exp_mass_to_charge": [500.2504, 612.7995],
            }
        )
        MZTabDatasetLoader._validate_joined_precursor_mz(merged)

    def test_validate_joined_precursor_mz_raises_on_mismatch(self):
        """Precursor m/z disagreement beyond tolerance raises with mismatch details."""
        merged = pl.DataFrame(
            {
                "spectrum_id": ["run:0", "run:1"],
                "precursor_mz": [500.25, 612.80],
                "exp_mass_to_charge": [612.80, 500.25],
            }
        )
        with pytest.raises(ValueError, match=r"2/2 \(100\.00%\)"):
            MZTabDatasetLoader._validate_joined_precursor_mz(merged)

    @pytest.mark.parametrize(
        "merged",
        [
            pl.DataFrame({"spectrum_id": ["run:0"], "precursor_mz": [500.25]}),
            pl.DataFrame({"spectrum_id": ["run:0"], "exp_mass_to_charge": [500.25]}),
            pl.DataFrame(
                {
                    "spectrum_id": ["run:0", "run:1"],
                    "precursor_mz": [500.25, float("nan")],
                    "exp_mass_to_charge": [None, 612.80],
                }
            ),
        ],
        ids=["missing_exp_mz", "missing_precursor_mz", "no_finite_pairs"],
    )
    def test_validate_joined_precursor_mz_skips_when_not_comparable(self, merged):
        """Missing columns or non-finite pairs do not trigger false failures."""
        MZTabDatasetLoader._validate_joined_precursor_mz(merged)

    def test_validate_joined_precursor_mz_checks_non_null_rows_and_string_values(self):
        """String-encoded m/z and null entries still catch misaligned finite rows."""
        merged = pl.DataFrame(
            {
                "spectrum_id": ["run:0", "run:1"],
                "precursor_mz": [500.25, 612.80],
                "exp_mass_to_charge": ["null", "700.50"],
            }
        )
        with pytest.raises(ValueError, match=r"1/1 \(100\.00%\)"):
            MZTabDatasetLoader._validate_joined_precursor_mz(merged)

    def test_load_rejects_regenerated_mgf_with_misaligned_precursor_mz(
        self, loader, tmp_path
    ):
        """Regenerating an MGF in different row order fails instead of silently misjoining."""
        mztab_path = tmp_path / "casanovo.mztab"
        mztab_path.write_text(
            "MTD\tmzTab-version\t1.0.0\n"
            "MTD\tmzTab-mode\tSummary\n"
            "MTD\tmzTab-type\tIdentification\n"
            "MTD\tdescription\ttest\n"
            "MTD\tms_run[1]-location\tfile://spectra.mgf\n"
            "MTD\tpsm_search_engine_score[1]\t[MS, MS:1001143, search engine specific score for PSMs, ]\n"
            "PSH\tsequence\tPSM_ID\taccession\tunique\tdatabase\tdatabase_version\t"
            "search_engine\tsearch_engine_score[1]\tmodifications\tretention_time\t"
            "charge\texp_mass_to_charge\tcalc_mass_to_charge\tspectra_ref\tpre\tpost\t"
            "start\tend\topt_ms_run[1]_proforma\topt_ms_run[1]_aa_scores\n"
            "PSM\tPEP\t1\tnull\tnull\tnull\tnull\t[MS, MS:1003281, Casanovo, ]\t0.9\t"
            "null\tnull\t2\t500.2500\t500.2500\tms_run[1]:index=0\tnull\tnull\tnull\tnull\t"
            "PEP\t0.9,0.8,0.7\n"
            "PSM\tACG\t2\tnull\tnull\tnull\tnull\t[MS, MS:1003281, Casanovo, ]\t0.8\t"
            "null\tnull\t2\t612.8000\t612.8000\tms_run[1]:index=1\tnull\tnull\tnull\tnull\t"
            "ACG\t0.8,0.8,0.8\n",
            encoding="utf-8",
        )

        aligned_mgf = tmp_path / "aligned.mgf"
        aligned_mgf.write_text(
            "BEGIN IONS\nPEPMASS=500.2501\nCHARGE=2+\n100.0 10.0\nEND IONS\n"
            "BEGIN IONS\nPEPMASS=612.7999\nCHARGE=2+\n200.0 20.0\nEND IONS\n",
            encoding="utf-8",
        )
        dataset = loader.load(data_path=aligned_mgf, predictions_path=mztab_path)
        assert len(dataset.metadata) == 2

        misaligned_mgf = tmp_path / "misaligned.mgf"
        misaligned_mgf.write_text(
            "BEGIN IONS\nPEPMASS=612.7999\nCHARGE=2+\n200.0 20.0\nEND IONS\n"
            "BEGIN IONS\nPEPMASS=500.2501\nCHARGE=2+\n100.0 10.0\nEND IONS\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="disagree on precursor m/z"):
            loader.load(data_path=misaligned_mgf, predictions_path=mztab_path)


class TestMZTabEvaluatePredictions:
    """Tests for finalize_peptide_metadata on mzTab-style frames (parity with InstaNovo)."""

    @pytest.fixture()
    def loader(self, full_residue_masses, standard_remapping):
        return MZTabDatasetLoader(
            residue_masses=full_residue_masses,
            residue_remapping=standard_remapping,
        )

    def test_evaluate_valid_prediction_true_for_list(self, loader):
        metadata = pl.DataFrame({"prediction": [["A", "G"]]})
        result = _finalize(loader, metadata, has_labels=False)
        assert result["valid_prediction"][0]

    def test_evaluate_valid_prediction_false_for_empty(self, loader):
        metadata = pl.DataFrame({"prediction": [[]]})
        result = _finalize(loader, metadata, has_labels=False)
        assert not result["valid_prediction"][0]

    def test_evaluate_no_label_columns_when_no_labels(self, loader):
        metadata = pl.DataFrame({"prediction": [["A", "G"]]})
        result = _finalize(loader, metadata, has_labels=False)
        assert "correct" not in result.columns
        assert "valid_sequence" not in result.columns
        assert "num_matches" not in result.columns

    def test_evaluate_correct_flag_true_on_full_match(self, loader):
        seq = ["P", "E", "P"]
        metadata = pl.DataFrame({"sequence": [seq], "prediction": [seq]})
        result = _finalize(loader, metadata, has_labels=True)
        assert result["correct"][0]

    def test_evaluate_correct_flag_false_on_different_sequence(self, loader):
        metadata = pl.DataFrame(
            {"sequence": [["P", "E", "P"]], "prediction": [["A", "E", "P"]]}
        )
        result = _finalize(loader, metadata, has_labels=True)
        assert not result["correct"][0]

    def test_evaluate_correct_flag_true_on_l_vs_i_match(self, loader):
        metadata = pl.DataFrame(
            {
                "sequence": [["P", "E", "P", "T", "L", "D", "E"]],
                "prediction": [["P", "E", "P", "T", "I", "D", "E"]],
            }
        )
        result = _finalize(loader, metadata, has_labels=True)
        assert result["correct"][0]

    def test_evaluate_correct_flag_false_on_length_mismatch(self, loader):
        metadata = pl.DataFrame(
            {"sequence": [["P", "E", "P"]], "prediction": [["P", "E"]]}
        )
        result = _finalize(loader, metadata, has_labels=True)
        assert not result["correct"][0]

    def test_evaluate_num_matches_full_match(self, loader):
        seq = ["P", "E", "P"]
        metadata = pl.DataFrame({"sequence": [seq], "prediction": [seq]})
        result = _finalize(loader, metadata, has_labels=True)
        assert result["num_matches"][0] == len(seq)

    def test_evaluate_num_matches_zero_on_invalid_prediction(self, loader):
        metadata = pl.DataFrame({"sequence": [["P", "E", "P"]], "prediction": [None]})
        result = _finalize(loader, metadata, has_labels=True)
        assert result["num_matches"][0] == 0

    def test_evaluate_empty_sequence_list_sets_valid_sequence_false(self, loader):
        metadata = pl.DataFrame({"sequence": [[]], "prediction": [["P", "E", "P"]]})
        result = _finalize(loader, metadata, has_labels=True)
        assert not result["valid_sequence"][0]
        assert result["num_matches"][0] == 0
        assert not result["correct"][0]

    def test_evaluate_empty_prediction_list_sets_valid_prediction_false(self, loader):
        metadata = pl.DataFrame({"sequence": [["P", "E", "P"]], "prediction": [[]]})
        result = _finalize(loader, metadata, has_labels=True)
        assert not result["valid_prediction"][0]

    def test_evaluate_imputes_valid_sequence_and_correct_for_partial_labels(
        self, loader
    ):
        metadata = pl.DataFrame(
            {
                "sequence": [["P", "E", "P"], None, []],
                "prediction": [["P", "E", "P"], ["A", "G"], ["A", "G"]],
            }
        )
        result = _finalize(loader, metadata, has_labels=True)
        assert result["valid_sequence"].to_list() == [True, False, False]
        assert result["correct"].to_list() == [True, False, False]
        assert result["num_matches"].to_list() == [3, 0, 0]
