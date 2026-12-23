"""Koina intensity-model runtime configuration for predict / train / compute-features.

Collision energy and fragmentation type resolution applies to intensity Koina models
(``FragmentMatchFeatures``, ``ChimericFeatures``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import typer

from winnow.calibration.features.constants import DEFAULT_KOINA_SERVER_URL
from winnow.utils.hydra_overrides import hydra_override_keys

KOINA_RUNTIME_CONFIG_KEYS = frozenset(
    {
        "model_input_constants",
        "model_input_columns",
        # Where Koina is reached is a property of the machine running winnow, not
        # of the model: a checkpoint trained against a self-hosted server must not
        # send a later user's peptides there, nor the reverse.
        "koina_server_url",
        "koina_ssl",
    }
)

KOINA_INPUT_KEYS = frozenset({"collision_energies", "fragmentation_types"})

UNSUPPORTED_RESIDUES_KEY = "koina.constraints.unsupported_residues"
INTENSITY_MODEL_KEY = "koina.intensity_model"
IRT_MODEL_KEY = "koina.irt_model"
MAX_PEPTIDE_LENGTH_KEY = "koina.constraints.max_peptide_length"
MAX_PRECURSOR_CHARGE_KEY = "koina.constraints.max_precursor_charge"
LEARN_FROM_MISSING_KEY = "calibrator.learn_from_missing"

CONSTRAINT_KEYS: Dict[str, str] = {
    MAX_PEPTIDE_LENGTH_KEY: "max_peptide_length",
    MAX_PRECURSOR_CHARGE_KEY: "max_precursor_charge",
}

DEFAULT_KOINA_INPUT_COLUMNS: Dict[str, str] = {
    "collision_energies": "collision_energy",
    "fragmentation_types": "frag_type",
}


def resolve_feature_model_inputs(
    model_input_constants: Optional[Dict[str, Any]],
    model_input_columns: Optional[Dict[str, str]],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, str]]]:
    """Resolve CE/frag sources for feature construction or checkpoint merge.

    Priority per key: non-null constant > non-null column > default column name.
    """
    active_constants = _active_non_null(model_input_constants)
    active_columns = _active_non_null(model_input_columns)
    for key in list(active_columns):
        if key in active_constants:
            del active_columns[key]
    for key, default_column in DEFAULT_KOINA_INPUT_COLUMNS.items():
        if key not in active_constants and key not in active_columns:
            active_columns[key] = default_column
    return (
        active_constants if active_constants else None,
        active_columns if active_columns else None,
    )


def strip_runtime_keys_from_feature_config(
    feature_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Return a copy of a saved feature config with runtime-only keys removed."""
    return {
        key: value
        for key, value in feature_config.items()
        if key not in KOINA_RUNTIME_CONFIG_KEYS
    }


def parse_koina_intensity_config(
    koina_cfg: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, str]]]:
    """Extract input_constants / input_columns dicts from a Hydra koina config block."""
    if koina_cfg is None:
        return None, None
    from omegaconf import DictConfig, ListConfig, OmegaConf

    constants_cfg = koina_cfg.get("input_constants")
    columns_cfg = koina_cfg.get("input_columns")

    def _to_plain_dict(value):
        if value is None:
            return None
        if isinstance(value, (DictConfig, ListConfig)):
            return OmegaConf.to_container(value, resolve=True)
        return value

    constants = _to_plain_dict(constants_cfg)
    columns = _to_plain_dict(columns_cfg)
    return constants, columns


def parse_unsupported_residues(koina_cfg: Any) -> Optional[List[str]]:
    """Extract ``koina.constraints.unsupported_residues`` as a plain list."""
    if koina_cfg is None:
        return None
    constraints = koina_cfg.get("constraints")
    if constraints is None:
        return None
    residues = constraints.get("unsupported_residues")
    if residues is None:
        return None
    from omegaconf import ListConfig, OmegaConf

    if isinstance(residues, ListConfig):
        residues = OmegaConf.to_container(residues, resolve=True)
    return list(residues)


def parse_koina_model_names(
    koina_cfg: Any,
    override_keys: Set[str],
) -> Tuple[Optional[str], Optional[str]]:
    """Extract the Koina model names that were explicitly overridden.

    A name that is only the shipped default comes back as ``None``: a saved
    calibrator's model is the one its weights were fitted against, so it is
    changed only when asked for.
    """
    if koina_cfg is None:
        return None, None
    intensity = (
        koina_cfg.get("intensity_model")
        if INTENSITY_MODEL_KEY in override_keys
        else None
    )
    irt = koina_cfg.get("irt_model") if IRT_MODEL_KEY in override_keys else None
    return intensity, irt


def parse_koina_constraints(
    koina_cfg: Any,
    override_keys: Set[str],
) -> Dict[str, int]:
    """Extract the numeric Koina constraints that were explicitly overridden.

    A constraint that is only the shipped default is left out: a saved
    calibrator carries the limits its features were fitted under, and the
    shipped defaults must not silently replace them.
    """
    if koina_cfg is None:
        return {}
    constraints = koina_cfg.get("constraints")
    if constraints is None:
        return {}
    return {
        attribute: int(constraints.get(attribute))
        for key, attribute in CONSTRAINT_KEYS.items()
        if key in override_keys and constraints.get(attribute) is not None
    }


def parse_learn_from_missing(cfg: Any, override_keys: Set[str]) -> Optional[bool]:
    """Extract ``calibrator.learn_from_missing`` when it was explicitly set.

    ``None`` leaves each feature's saved setting alone, which is what a run
    that never mentions the key gets.
    """
    if cfg is None or LEARN_FROM_MISSING_KEY not in override_keys:
        return None
    calibrator_cfg = cfg.get("calibrator")
    if calibrator_cfg is None:
        return None
    value = calibrator_cfg.get("learn_from_missing")
    return None if value is None else bool(value)


def _active_non_null(d: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not d:
        return {}
    return {k: v for k, v in d.items() if v is not None}


def user_specified_constant(
    input_constants: Optional[Dict[str, Any]], key: str
) -> bool:
    """True when ``input_constants[key]`` is explicitly non-null."""
    return _active_non_null(input_constants).get(key) is not None


def user_specified_column(
    input_columns: Optional[Dict[str, str]],
    key: str,
    override_keys: Set[str],
) -> bool:
    """True when the user intentionally set a column mapping for ``key``."""
    columns = _active_non_null(input_columns)
    value = columns.get(key)
    if value is None:
        return False
    if f"koina.input_columns.{key}" in override_keys:
        return True
    return value != DEFAULT_KOINA_INPUT_COLUMNS.get(key)


def validate_koina_intensity_config(
    koina_cfg: Any,
    hydra_overrides: Optional[List[str]] = None,
) -> None:
    """Exit with a pretty error if CE/frag are set as both constant and column.

    Shipped default columns with null constants are not treated as a dual specification.
    """
    constants, columns = parse_koina_intensity_config(koina_cfg)
    override_keys = hydra_override_keys(hydra_overrides)
    conflicts = [
        key
        for key in sorted(KOINA_INPUT_KEYS)
        if user_specified_constant(constants, key)
        and user_specified_column(columns, key, override_keys)
    ]
    if not conflicts:
        return

    from winnow.utils.rich_console import STDERR_CONSOLE

    lines = [
        "[bold red]Error:[/bold red] Koina model input(s) cannot be set in both "
        "koina.input_constants and koina.input_columns:",
        "",
    ]
    for key in conflicts:
        lines.append(f"  • {key}")
    lines.extend(
        [
            "",
            "Use exactly one source per key, for example:",
            "  [dim]koina.input_constants.collision_energies=27[/dim]",
            "  [dim]koina.input_columns.collision_energies=collision_energy[/dim]",
        ]
    )
    STDERR_CONSOLE.print("\n".join(lines))
    raise typer.Exit(code=1)


def format_resolved_koina_setting(
    key: str,
    constants: Optional[Dict[str, Any]],
    columns: Optional[Dict[str, str]],
) -> str:
    """``key=value`` fragment for resolved Koina inputs (matches iRT settings log style)."""
    active_constants = _active_non_null(constants)
    active_columns = _active_non_null(columns)
    if key in active_constants:
        value = active_constants[key]
        if isinstance(value, str):
            return f"{key}={value!r}"
        return f"{key}={value}"
    if key in active_columns:
        return f"{key}={active_columns[key]!r}"
    default_col = DEFAULT_KOINA_INPUT_COLUMNS.get(key)
    if default_col is not None:
        return f"{key}={default_col!r}"
    return f"{key}=unset"


def format_resolved_koina_server_setting(key: str, value: Any) -> str:
    """``key=value`` fragment for a resolved Koina server setting."""
    if value is None:
        return f"{key}=unset"
    if isinstance(value, str):
        return f"{key}={value!r}"
    return f"{key}={value}"


def log_resolved_koina_server_config(calibrator: Any, logger: Any) -> None:
    """Log where Koina requests are sent, once, for the first feature that calls it."""
    for feature in calibrator.feature_dict.values():
        if not (hasattr(feature, "koina_server_url") and hasattr(feature, "koina_ssl")):
            continue
        settings = ", ".join(
            [
                format_resolved_koina_server_setting(
                    "server_url", feature.koina_server_url or DEFAULT_KOINA_SERVER_URL
                ),
                format_resolved_koina_server_setting("ssl", feature.koina_ssl),
            ]
        )
        logger.info("Koina server settings: %s", settings)
        return


def log_resolved_koina_intensity_config(calibrator: Any, logger: Any) -> None:
    """Log how CE/frag inputs are resolved on intensity-based features."""
    for feature in calibrator.feature_dict.values():
        if not (
            hasattr(feature, "model_input_constants")
            and hasattr(feature, "model_input_columns")
        ):
            continue
        settings = ", ".join(
            format_resolved_koina_setting(
                key, feature.model_input_constants, feature.model_input_columns
            )
            for key in sorted(KOINA_INPUT_KEYS)
        )
        if not settings:
            continue
        logger.info("Koina input settings: %s", settings)
        return


def apply_koina_intensity_config(
    calibrator: Any,
    koina_cfg: Any,
    logger: Any,
    hydra_overrides: Optional[List[str]] = None,
) -> None:
    """Apply the runtime Koina settings from a command's config to a calibrator.

    Applied unconditionally, both runtime-only and so absent from the checkpoint:
    where Koina is reached (`server_url`, `ssl`) and how intensity models are fed
    (collision energy and fragmentation type, as constants or as columns). Each is
    applied to the features restored from the checkpoint and then logged as resolved.

    Applied only when named in `hydra_overrides`: the Koina model names and the
    unsupported-residue exclusion list. A saved calibrator carries the model and the
    exclusion list it was fitted with, so replacing either from the shipped default
    would silently change results for anyone who trained against something else.

    Args:
        calibrator: The calibrator whose restored features are retargeted.
        koina_cfg: The command's `koina` config block, or None to apply nothing.
        logger: Where the resolved settings are reported.
        hydra_overrides: The command line's overrides, used to tell an explicitly
            requested model name or exclusion list from a config default.
    """
    if koina_cfg is None:
        return

    calibrator.apply_koina_server_overrides(
        server_url=koina_cfg.get("server_url"),
        ssl=koina_cfg.get("ssl"),
    )
    log_resolved_koina_server_config(calibrator, logger)

    constants, columns = parse_koina_intensity_config(koina_cfg)
    calibrator.apply_koina_model_input_overrides(
        model_input_constants=constants,
        model_input_columns=columns,
    )
    log_resolved_koina_intensity_config(calibrator, logger)

    override_keys = hydra_override_keys(hydra_overrides)

    # Both of the following only when asked for. A saved calibrator carries the
    # model and the exclusion list it was fitted with, and silently replacing
    # either with the shipped default would change results for everyone who
    # trained against something else.
    intensity_model, irt_model = parse_koina_model_names(koina_cfg, override_keys)
    renamed = calibrator.apply_koina_model_name_overrides(
        intensity_model=intensity_model,
        irt_model=irt_model,
    )
    if renamed:
        logger.warning(
            "Asking %s for predictions from %s instead of the model this "
            "calibrator was fitted against. Its probabilities are calibrated "
            "for the fitted model, so refit it before trusting the FDR.",
            ", ".join(sorted(renamed)),
            ", ".join(name for name in (intensity_model, irt_model) if name),
        )

    constraints = parse_koina_constraints(koina_cfg, override_keys)
    constrained = calibrator.apply_koina_constraint_overrides(**constraints)
    if constrained:
        logger.info(
            "Applying %s to %s.",
            ", ".join(f"{name}={value}" for name, value in sorted(constraints.items())),
            ", ".join(sorted(constrained)),
        )

    if UNSUPPORTED_RESIDUES_KEY not in override_keys:
        return
    residues = parse_unsupported_residues(koina_cfg)
    updated = calibrator.apply_unsupported_residues_override(residues)
    if updated:
        logger.info(
            "Excluding %d residue(s) from Koina requests on %s.",
            len(residues or []),
            ", ".join(sorted(updated)),
        )


def apply_learn_from_missing_config(
    calibrator: Any,
    cfg: Any,
    logger: Any,
    hydra_overrides: Optional[List[str]] = None,
) -> None:
    """Apply ``calibrator.learn_from_missing`` to a loaded calibrator."""
    value = parse_learn_from_missing(cfg, hydra_override_keys(hydra_overrides))
    if value is None:
        return

    updated = calibrator.apply_learn_from_missing_override(value)
    if not updated:
        return

    if value:
        logger.warning(
            "Keeping rows that fail a Koina validity check on %s and imputing "
            "their features as zero. The calibrator was fitted without such "
            "rows, so their probabilities -- and the FDR computed from them -- "
            "are not calibrated until it is refitted the same way.",
            ", ".join(sorted(updated)),
        )
    else:
        logger.info(
            "Dropping rows that fail a Koina validity check on %s.",
            ", ".join(sorted(updated)),
        )
