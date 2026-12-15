from typing import Dict, List, Optional, Set, Union
from sklearn.linear_model import LinearRegression
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
import pandas as pd
import numpy as np
import warnings

from winnow.calibration.features.base import CalibrationFeatures, FeatureDependency
from winnow.calibration.features.utils import (
    build_koina_client,
    predict_in_single_batches,
)
from winnow.datasets.calibration_dataset import CalibrationDataset
from winnow.utils.peptide import as_token_list, tokens_to_proforma


class RetentionTimeFeature(CalibrationFeatures):
    """Computes iRT features using per-experiment linear regression.

    Uses a Koina iRT model to predict indexed retention times (iRT) for high-confidence
    peptides and trains a per-experiment linear regressor to map observed retention times
    to predicted iRT values. The regressor is always re-fitted at both training and
    inference time using self-supervised data (no database labels needed).
    """

    def __init__(
        self,
        train_fraction: float = 0.1,
        min_train_points: int = 10,
        learn_from_missing: bool = True,
        seed: int = 42,
        irt_model_name: str = "Prosit_2019_irt",
        max_peptide_length: int = 30,
        unsupported_residues: Optional[List[str]] = None,
        koina_server_url: Optional[str] = None,
        koina_ssl: bool = True,
    ) -> None:
        """Initialize RetentionTimeFeature.

        Args:
            train_fraction (float): Top fraction of spectra (by confidence, descending) used
                as training data for the RT->iRT regressor.
            min_train_points (int): Minimum number of high-confidence spectra needed per
                experiment to fit a regressor. If fewer are available after applying
                ``train_fraction``, that experiment is skipped with a warning.
            learn_from_missing (bool): When True, invalid predictions are recorded in an
                ``is_missing_irt_error`` indicator column and imputed with zeros, allowing
                the calibrator to learn from missingness. When False, invalid entries are
                silently filtered out with a warning. Defaults to True.
            seed (int): Random seed for reproducibility. Defaults to 42.
            irt_model_name (str): The name of the Koina iRT model to use.
                Defaults to "Prosit_2019_irt".
            max_peptide_length (int): Maximum peptide length (residue token count) accepted
                by the Koina iRT model. Predictions exceeding this are treated as missing.
                Defaults to 30.
            unsupported_residues (List[str]): Residues unsupported by the configured Koina iRT
                model, in ProForma format. Predictions containing any of these residues are
                excluded from model input and treated as missing. Defaults to an empty list.
            koina_server_url (Optional[str]): A self-hosted Koina endpoint as
                ``host:port``. Defaults to None, which sends requests to the public
                endpoint. Runtime-only: it is not saved in the checkpoint.
            koina_ssl (bool): Whether to reach that endpoint over TLS. The public
                endpoint requires it; a self-hosted Triton usually serves gRPC
                without it. Defaults to True. Runtime-only, as above.
        """
        self.train_fraction = train_fraction
        self.min_train_points = min_train_points
        self.learn_from_missing = learn_from_missing
        self.seed = seed
        self.unsupported_residues = (
            unsupported_residues if unsupported_residues is not None else []
        )
        self.irt_model_name = irt_model_name
        self.max_peptide_length = max_peptide_length
        self.koina_server_url = koina_server_url
        self.koina_ssl = koina_ssl
        self.irt_predictors: Dict[str, LinearRegression] = {}
        self._loaded_experiment_names: Set[str] = set()
        self._skipped_experiments: List[str] = []

    @property
    def dependencies(self) -> List[FeatureDependency]:
        """Returns a list of dependencies required before computing the feature.

        Since this feature does not depend on other features, it returns an empty list.

        Returns:
            List[FeatureDependency]: An empty list.
        """
        return []

    @property
    def name(self) -> str:
        """Returns the name of the feature.

        This method provides the natural language identifier used as the key for the feature.

        Returns:
            str: The feature identifier.
        """
        return "iRT Feature"

    @property
    def columns(self) -> List[str]:
        """Defines the column names for the computed features.

        Returns:
            List[str]: A list containing "irt_error" and optionally "is_missing_irt_error"
                if learn_from_missing is True.
        """
        columns = ["irt_error"]
        if self.learn_from_missing:
            columns.append("is_missing_irt_error")
        return columns

    @staticmethod
    def _sequence_key(row: pd.Series) -> tuple:
        """Hashable key for a predicted peptide sequence."""
        tokens = as_token_list(row["prediction"])
        if tokens is not None:
            return tuple(tokens)
        if "prediction_untokenised" in row.index and pd.notna(
            row.get("prediction_untokenised")
        ):
            return (str(row["prediction_untokenised"]),)
        return (str(row["prediction"]),)

    def check_valid_irt_prediction(self, dataset: CalibrationDataset) -> pd.Series:
        """Check which predictions are valid for iRT prediction.

        A prediction is considered invalid if any of the following conditions hold:
        - The prediction is missing or not a non-empty token list (e.g. ``None``).
        - The predicted peptide sequence has more than ``max_peptide_length`` residue tokens.
        - The predicted peptide sequence contains a residue in ``unsupported_residues``.

        Args:
            dataset (CalibrationDataset): The dataset to check.

        Returns:
            pd.Series: A boolean Series aligned to dataset.metadata, where True indicates
                that the prediction satisfies all validity constraints and can be passed to
                the Koina iRT model.
        """
        filtered_dataset = (
            dataset.filter_entries(
                metadata_predicate=lambda row: as_token_list(row["prediction"]) is None
            )
            .filter_entries(
                metadata_predicate=lambda row: (
                    len(row["prediction"]) > self.max_peptide_length
                )
            )
            .filter_entries(
                metadata_predicate=lambda row: any(
                    token in row["prediction"] for token in self.unsupported_residues
                )
            )
        )

        # Obtain valid indices
        valid_spectrum_ids = filtered_dataset.metadata["spectrum_id"]

        # Create boolean series indicating whether the prediction is valid for iRT prediction
        is_valid_irt_prediction = pd.Series(
            dataset.metadata["spectrum_id"].isin(valid_spectrum_ids),
        )

        return is_valid_irt_prediction

    def save_regressors(self, path: Union[Path, str]) -> None:
        """Save fitted per-experiment regressors to a safetensors file.

        Each ``LinearRegression`` is stored as two tensors keyed by
        ``{experiment_name}/coef`` and ``{experiment_name}/intercept``.

        Args:
            path: File path for the output ``.safetensors`` file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, torch.Tensor] = {}
        for exp_name, reg in self.irt_predictors.items():
            tensors[f"{exp_name}/coef"] = torch.as_tensor(
                reg.coef_, dtype=torch.float64
            )
            tensors[f"{exp_name}/intercept"] = torch.as_tensor(
                np.atleast_1d(reg.intercept_), dtype=torch.float64
            )
        save_file(tensors, path)

    def load_regressors(self, path: Union[Path, str]) -> None:
        """Load per-experiment regressors from a safetensors file.

        Loaded regressors are merged into ``self.irt_predictors`` and pinned so that
        subsequent ``prepare()`` calls skip re-fitting for those experiments.

        Args:
            path: File path to the ``.safetensors`` file containing saved
                regressors.
        """
        tensors = load_file(Path(path))
        experiments: Dict[str, Dict[str, torch.Tensor]] = {}
        for key, tensor in tensors.items():
            exp_name, param = key.rsplit("/", 1)
            experiments.setdefault(exp_name, {})[param] = tensor

        for exp_name, params in experiments.items():
            reg = LinearRegression()
            reg.coef_ = params["coef"].numpy()
            reg.intercept_ = params["intercept"].numpy().item()
            self.irt_predictors[exp_name] = reg
        self._loaded_experiment_names.update(experiments.keys())

    def prepare(self, dataset: CalibrationDataset) -> None:
        """Fit per-experiment RT->iRT linear regressors.

        For each experiment in the dataset (identified by the ``experiment_name`` column),
        fits a ``LinearRegression`` on the top ``train_fraction`` of spectra by confidence.
        Only experiments in ``_loaded_experiment_names`` (from ``load_regressors``) are skipped;
        earlier ``prepare`` results are re-fitted. Without ``experiment_name``,
        fits a single global regressor (unless already loaded or present).

        Clears ``_skipped_experiments`` at the start of each call.

        Args:
            dataset: The dataset containing peptide sequences and retention times.

        Raises:
            ValueError: If ``retention_time`` column is missing from the dataset.

        Note:
            Experiments with fewer than ``min_train_points`` valid training spectra
            are skipped with a warning. Affected spectra are imputed as zero
            when ``learn_from_missing=True``, otherwise dropped.
        """
        if "retention_time" not in dataset.metadata.columns:
            raise ValueError(
                "retention_time column not found in dataset. "
                "This is required for iRT features computation."
            )

        # Reset per dataset so directory-mode reuse does not carry stale skips
        # from an earlier file into a later file with the same experiment_name.
        self._skipped_experiments = []

        experiments_to_fit = self._resolve_experiments_to_fit(dataset)
        if not experiments_to_fit:
            return

        per_exp_train = self._collect_training_data(experiments_to_fit)
        if not per_exp_train:
            return

        if "__global__" in per_exp_train:
            warnings.warn(
                "No 'experiment_name' column found. Fitting one global "
                "RT->iRT regressor shared by all spectra.\n"
                "For multi-experiment data, add an 'experiment_name' column or "
                "use MGF format (experiment name derived from the filename) so "
                "each run can have its own mapper.",
                stacklevel=2,
            )

        all_train = pd.concat(per_exp_train.values(), ignore_index=True)

        inputs = pd.DataFrame()
        inputs["peptide_sequences"] = np.array(
            [tokens_to_proforma(peptide) for peptide in all_train["prediction"]]
        )

        koina_model = build_koina_client(
            self.irt_model_name, self.koina_server_url, self.koina_ssl
        )
        irt_predictions = predict_in_single_batches(koina_model, inputs)
        all_irt = irt_predictions["irt"].values

        # Distribute iRT values back per experiment and fit regressors
        offset = 0
        for exp_name, train_data in per_exp_train.items():
            n = len(train_data)
            train_data = train_data.copy()
            train_data["iRT"] = all_irt[offset : offset + n]
            offset += n

            x = train_data["retention_time"].values.reshape(-1, 1)
            y = train_data["iRT"].values
            regressor = LinearRegression()
            regressor.fit(x, y)
            self.irt_predictors[exp_name] = regressor

    def compute(self, dataset: CalibrationDataset) -> None:
        """Compute the iRT error feature for each spectrum.

        Uses per-experiment regressors (fitted in ``prepare``) to predict iRT from
        observed retention time, calls the Koina iRT model for sequence-based iRT, and
        computes the absolute error between the two.

        Args:
            dataset: The dataset containing peptide sequences and retention times.
        """
        self._mark_missing_spectra(dataset)

        if dataset.metadata.empty:
            dataset.metadata["irt_error"] = pd.Series(dtype=float)
            return

        original_indices = dataset.metadata.index

        valid_irt_input = dataset.filter_entries(
            metadata_predicate=lambda row: row["is_missing_irt_error"]
        )

        if valid_irt_input.metadata.empty:
            dataset.metadata["iRT"] = np.nan
            dataset.metadata["predicted iRT"] = np.nan
            dataset.metadata["irt_error"] = 0.0
            return

        # Prepare input data
        inputs = pd.DataFrame()
        inputs["peptide_sequences"] = np.array(
            [
                tokens_to_proforma(peptide)
                for peptide in valid_irt_input.metadata["prediction"]
            ]
        )
        inputs.index = valid_irt_input.metadata["spectrum_id"]

        koina_model = build_koina_client(
            self.irt_model_name, self.koina_server_url, self.koina_ssl
        )
        predictions = predict_in_single_batches(koina_model, inputs)
        predictions["spectrum_id"] = predictions.index

        dataset.metadata.index = dataset.metadata["spectrum_id"]
        dataset.metadata["iRT"] = predictions["irt"].reindex(
            dataset.metadata["spectrum_id"], fill_value=np.nan
        )

        self._apply_regressors(dataset)

        # Revert to original indices
        dataset.metadata.index = original_indices

        # Compute iRT error
        # Set zeros for rows where "irt" is missing
        dataset.metadata["irt_error"] = np.abs(
            dataset.metadata["predicted iRT"] - dataset.metadata["iRT"]
        ).fillna(0.0)

    def _resolve_experiments_to_fit(
        self, dataset: CalibrationDataset
    ) -> Optional[Dict[str, pd.DataFrame]]:
        """Determine which experiments need a regressor fitted.

        Skips names in ``_loaded_experiment_names``. For global mode (no
        ``experiment_name``), also skips if ``__global__`` is already in
        ``irt_predictors``.

        Returns:
            A dict mapping experiment name to its metadata subset, or None if
            there is nothing to fit.
        """
        if "experiment_name" not in dataset.metadata.columns:
            if "__global__" in self._loaded_experiment_names:
                return None
            if "__global__" not in self.irt_predictors:
                return {"__global__": dataset.metadata}
            return None

        experiments_to_fit = {
            str(exp_name): group
            for exp_name, group in dataset.metadata.groupby("experiment_name")
            if str(exp_name) not in self._loaded_experiment_names
        }
        return experiments_to_fit or None

    def _collect_training_data(
        self, experiments_to_fit: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """Select training data per experiment, skipping those with insufficient data."""
        per_exp_train: Dict[str, pd.DataFrame] = {}
        for exp_name, group in experiments_to_fit.items():
            try:
                train_data = self._select_training_data(group, exp_name)
            except ValueError as e:
                outcome = (
                    "dropped" if not self.learn_from_missing else "imputed as zero"
                )
                if exp_name == "__global__":
                    header = "Skipping global RT->iRT regressor fit:"
                else:
                    header = (
                        f"Skipping RT->iRT regressor fit for experiment '{exp_name}':"
                    )
                warnings.warn(
                    f"{header}\n{e}\n"
                    f"Affected spectra will be {outcome} "
                    f"(learn_from_missing={self.learn_from_missing}).",
                    stacklevel=2,
                )
                self._skipped_experiments.append(exp_name)
                continue
            per_exp_train[exp_name] = train_data
        return per_exp_train

    def _mark_missing_spectra(self, dataset: CalibrationDataset) -> None:
        """Mark spectra that cannot produce iRT features as missing.

        Sets the ``is_missing_irt_error`` column on ``dataset.metadata``. When
        ``learn_from_missing`` is False, also drops those rows in place.
        """
        is_valid = self.check_valid_irt_prediction(dataset)
        dataset.metadata["is_missing_irt_error"] = ~is_valid

        if self._skipped_experiments:
            if "experiment_name" in dataset.metadata.columns:
                skipped_mask = (
                    dataset.metadata["experiment_name"]
                    .astype(str)
                    .isin(self._skipped_experiments)
                )
                dataset.metadata.loc[skipped_mask, "is_missing_irt_error"] = True
            elif "__global__" in self._skipped_experiments:
                dataset.metadata["is_missing_irt_error"] = True

        if not self.learn_from_missing:
            n_invalid = dataset.metadata["is_missing_irt_error"].sum()
            if n_invalid > 0:
                warnings.warn(
                    f"Filtered {n_invalid} spectra that do not satisfy the validity "
                    f"constraints for the Koina iRT model '{self.irt_model_name}' "
                    f"(learn_from_missing=False).\n"
                    "Set learn_from_missing=True to impute missing features instead.",
                    stacklevel=3,
                )
            _filtered = dataset.filter_entries(
                metadata_predicate=lambda row: row["is_missing_irt_error"]
            )
            dataset.metadata = _filtered.metadata
            dataset.predictions = _filtered.predictions

    def _apply_regressors(self, dataset: CalibrationDataset) -> None:
        """Apply per-experiment (or global) regressors to predict iRT from RT."""
        if "experiment_name" in dataset.metadata.columns:
            predicted_irt = pd.Series(np.nan, index=dataset.metadata.index)
            for exp_name, group in dataset.metadata.groupby("experiment_name"):
                regressor = self.irt_predictors.get(str(exp_name))
                if regressor is None:
                    continue
                predicted_irt.loc[group.index] = regressor.predict(
                    group["retention_time"].values.reshape(-1, 1)
                )
            dataset.metadata["predicted iRT"] = predicted_irt
        else:
            dataset.metadata["predicted iRT"] = self.irt_predictors[
                "__global__"
            ].predict(dataset.metadata["retention_time"].values.reshape(-1, 1))

    def _count_unique_sequences(self, metadata: pd.DataFrame) -> int:
        """Count distinct predicted sequences in a metadata subset."""
        return len({self._sequence_key(row) for _, row in metadata.iterrows()})

    def _select_training_data(
        self, metadata: pd.DataFrame, experiment_name: str
    ) -> pd.DataFrame:
        """Select the top high-confidence spectra for regressor training.

        Filters to valid iRT predictions, sorts by confidence descending, and
        takes the top ``train_fraction``. Raises early if there are too few points.

        Args:
            metadata: DataFrame subset for one experiment (or the full dataset for global).
            experiment_name: Identifier for this experiment, used in error messages.

        Returns:
            A DataFrame subset of high-confidence training rows.

        Raises:
            ValueError: If the number of training points after applying
                ``train_fraction`` is fewer than ``min_train_points``.
        """
        dataset_copy = CalibrationDataset(
            metadata=metadata.copy(deep=True),
            predictions=None,
        )

        is_valid = self.check_valid_irt_prediction(dataset_copy)
        dataset_copy.metadata["is_missing_irt_error"] = ~is_valid
        valid_input = dataset_copy.filter_entries(
            metadata_predicate=lambda row: row["is_missing_irt_error"]
        )

        train_data = valid_input.metadata.sort_values(by="confidence", ascending=False)
        n_train = max(1, int(self.train_fraction * len(train_data)))
        train_data = train_data.iloc[:n_train]

        n_unique_peptides = self._count_unique_sequences(train_data)
        if n_unique_peptides < 2:
            raise ValueError(
                f"Experiment '{experiment_name}': Cannot fit iRT calibration regressor.\n"
                f" Training pool has only {n_unique_peptides} unique peptide(s) after applying train_fraction={self.train_fraction}.\n"
                "  Koina iRT prediction models output one iRT per peptide sequence, so RT->iRT regression requires at least 2 distinct training peptides.\n"
                "  Increase calibrator.irt_calibration.train_fraction or provide more peptide diversity."
            )

        if train_data["retention_time"].nunique() < 2:
            raise ValueError(
                f"Experiment '{experiment_name}': Cannot fit iRT calibration regressor.\n"
                f"  training pool has only {train_data['retention_time'].nunique()} unique retention time value(s) after applying train_fraction={self.train_fraction}.\n"
                "  Increase calibrator.irt_calibration.train_fraction."
            )

        if len(train_data) < self.min_train_points:
            raise ValueError(
                f"Experiment '{experiment_name}': insufficient data for iRT "
                f"calibration. After applying train_fraction={self.train_fraction}, "
                f"only {len(train_data)} valid training points remain "
                f"(from {len(metadata)} total spectra), but "
                f"min_train_points={self.min_train_points} are required. "
                f"Adjust train_fraction, min_train_points, or provide more data."
            )

        if 2 <= n_unique_peptides < self.min_train_points:
            warnings.warn(
                f"Experiment '{experiment_name}': iRT calibration pool (top {self.train_fraction:.0%}, {len(train_data)} PSMs):\n"
                f"  Only {n_unique_peptides} unique peptide(s), below min_train_points={self.min_train_points}.\n"
                f"  The RT->iRT regressor fit may be unreliable.\n"
                f"  Consider increasing calibrator.irt_calibration.train_fraction or de-duplicating peptides.",
                stacklevel=2,
            )

        return train_data

    def __getstate__(self) -> dict:
        """Exclude transient regressor state from pickle serialisation."""
        state = self.__dict__.copy()
        state.pop("irt_predictors", None)
        state.pop("irt_predictor", None)
        state.pop("_loaded_experiment_names", None)
        state.pop("_skipped_experiments", None)
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore state and initialise empty regressor dict after unpickling."""
        self.__dict__.update(state)
        self.irt_predictors = {}
        self._loaded_experiment_names = set()
        self._skipped_experiments = []
        if "min_train_points" not in self.__dict__:
            self.min_train_points = 10
            warnings.warn("min_train_points not found in state, setting to 10")
        # A state pickled before Koina was configurable names no server, and the
        # public endpoint is what such a feature was scored against.
        self.__dict__.setdefault("koina_server_url", None)
        self.__dict__.setdefault("koina_ssl", True)
