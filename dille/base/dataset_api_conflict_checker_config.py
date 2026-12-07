import importlib.util
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from dille.exceptions.dille_exception import DilleException
from dille.util.dille_file_names import dille_file_name

logger = logging.getLogger(__name__)

_APP_ROOT = Path(__file__).absolute().resolve().parent.parent
_PROJECT_ROOT = _APP_ROOT.parent

# The default paths are formatted as Dille's own files; paths that are specified in the configuration are used as is.
_DEFAULT_GLOBAL_PRECOMPUTED_FILE_NAME = dille_file_name("precomputed_global.pickle")
_DEFAULT_LOCAL_PRECOMPUTED_FILE_NAME_FORMAT = dille_file_name("precomputed_{file_name}.pickle", hidden=True)
_DEFAULT_INVOCATION_COUNTS_FILE_NAME = dille_file_name("invocation_counts.json")


@dataclass(frozen=True, eq=True)
class DatasetApiConflictCheckerConfig:
    data_backend: Literal["precomputed", "complete_dataset", "sampled_dataset"] = "complete_dataset"

    # Sampling-based backend configs.
    sample_size: int = 400
    p_value: float = 0.05

    # Data storage
    create_precomputed_files_on_close: bool | str = False
    # TODO: Merge `global_precomputed_output_file_path` with `global_precomputed_input_file_path`.
    # They're redundant and using them is confusing as they're too easy to mix up.
    global_precomputed_output_file_path: Path | None = _PROJECT_ROOT.joinpath("data").joinpath(
        _DEFAULT_GLOBAL_PRECOMPUTED_FILE_NAME
    )

    # Precompute config
    precompute_loader_type: Literal["pickle", "json"] = "pickle"
    precompute_writer_type: Literal["pickle", "json"] = "pickle"

    # Resources.
    global_precomputed_input_file_path: Path | None = None
    local_precomputed_properties_file_name_format: str = _DEFAULT_LOCAL_PRECOMPUTED_FILE_NAME_FORMAT

    rule_definition_packages: tuple[str, ...] = ("dille.rules.definitions",)
    guarantee_definition_packages: tuple[str, ...] = ("dille.guarantees.definitions",)

    # Rule and guarantee selection. Empty include lists load all matching entries.
    rule_include_prefixes: tuple[str, ...] = field(default_factory=tuple)
    rule_include_tags: tuple[str, ...] = field(default_factory=tuple)
    rule_exclude_tags: tuple[str, ...] = field(default_factory=lambda: ("not implemented",))
    guarantee_include_prefixes: tuple[str, ...] = field(default_factory=tuple)
    guarantee_include_tags: tuple[str, ...] = field(default_factory=tuple)
    guarantee_exclude_tags: tuple[str, ...] = field(default_factory=lambda: ("not implemented",))

    # Invocation counting. When enabled, the number of (erroneous) rule and guarantee invocations
    # is written to `invocation_counts_output_file_path` as JSON when the checker closes.
    write_invocation_counts_on_close: bool = False
    invocation_counts_output_file_path: Path = Path(_DEFAULT_INVOCATION_COUNTS_FILE_NAME)

    # Error logging. When enabled, the stack traces of exceptions caught by `@safe`-decorated methods are
    # written to a temporary `dille_v<version>_error_log_*.log` file. Disabled by default to avoid the IO overhead.
    write_safe_error_logs: bool = False

    def __post_init__(self):
        # Paths loaded from a config file are strings; the dataclass is frozen, so we bypass `__setattr__`.
        object.__setattr__(self, "invocation_counts_output_file_path", Path(self.invocation_counts_output_file_path))
        for path_field in ("global_precomputed_output_file_path", "global_precomputed_input_file_path"):
            path = getattr(self, path_field)
            if path is not None:
                object.__setattr__(self, path_field, Path(path))
        if self.data_backend not in {"precomputed", "complete_dataset", "sampled_dataset"}:
            raise DilleException(f"Invalid data_backend: {self.data_backend}")
        if self.data_backend == "precomputed" and self.local_precomputed_properties_file_name_format is None:
            raise DilleException("precomputed_properties_file_format must be set when data_backend is 'precomputed'")
        if self.sample_size is not None and self.sample_size <= 0:
            raise DilleException("If sample size is set, it must be > 0")
        if self.p_value < 0 or self.p_value > 1:
            raise DilleException("P-value must be in [0, 1]")
        valid_precompute_types = {"json", "pickle"}
        if self.precompute_loader_type not in valid_precompute_types:
            raise DilleException(f"{self.precompute_loader_type=} is not supported. Pick from {valid_precompute_types}")
        if self.precompute_writer_type not in valid_precompute_types:
            raise DilleException(f"{self.precompute_writer_type=} is not supported. Pick from {valid_precompute_types}")
        for package in self.rule_definition_packages:
            if not _module_exists(package):
                raise ValueError(f"Package for rules '{package}' does not exist.")
        for package in self.guarantee_definition_packages:
            if not _module_exists(package):
                raise ValueError(f"Package for guarantees '{package}' does not exist.")

        logger.info(self)

    @classmethod
    def from_dict(cls, dictionary: dict[str, Any]) -> "DatasetApiConflictCheckerConfig":
        """
        Factory method that allows you to build a DatasetApiConflictCheckerConfig
        with pre-specified config parameters
        """
        new_config = cls(**dictionary)
        return new_config

    def to_dict(self) -> dict[str, Any]:
        dict_ = asdict(self)
        paths = [
            "global_precomputed_output_file_path",
            "global_precomputed_input_file_path",
            "invocation_counts_output_file_path",
        ]
        for p in paths:
            dict_[p] = str(dict_[p]) if dict_[p] is not None else None
        return dict_


def _module_exists(module_name: str) -> bool:
    spec = importlib.util.find_spec(module_name)
    exists = spec is not None
    return exists
