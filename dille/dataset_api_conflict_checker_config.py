from dataclasses import dataclass, asdict
from pathlib import Path
import logging
from typing import Any

from dille.exceptions.dille_exception import DilleException


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetApiConflictCheckerConfig:
    data_backend: str = "complete_dataset"

    # random state that _can_ be used for random processes in this tool's subsystems.
    random_state: int | None = None

    # Sampling-based backend configs.
    sample_size: int = 400
    p_value: float = 0.05

    load_depricated_guarantees: bool = True
    load_depricated_rules: bool = True

    # Data storage
    # TODO: This is currently not implemented
    create_precomputed_files_on_close: bool | str = False
    global_precomputed_output_file_path: Path = (
        Path(__file__).parent.parent.joinpath("data").joinpath("global_precomputed_properties.json")
    )

    # Flag config
    fail_rules_on_dille_exception: bool = False

    # Resources.
    global_precomputed_input_file_path: Path | None = None
    local_precomputed_properties_file_name_format: str = ".dille_precomputed_{file_name}.json"
    rule_definition_path: Path = Path(__file__).parent.joinpath("rules").joinpath("definitions")
    guarantee_definition_path: Path = Path(__file__).parent.joinpath("guarantees").joinpath("definitions")

    def __post_init__(self):
        if self.data_backend not in {"rapid_csv", "precomputed", "complete_dataset", "sampled_dataset"}:
            raise DilleException(f"Invalid data_backend: {self.data_backend}")
        if self.data_backend == "precomputed" and self.local_precomputed_properties_file_name_format is None:
            raise DilleException("precomputed_properties_file_format must be set when data_backend is 'precomputed'")
        if self.sample_size is not None and self.sample_size <= 0:
            raise DilleException("If sample size is set, it must be > 0")
        if self.p_value < 0 or self.p_value > 1:
            raise DilleException("P-value must be in [0, 1]")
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
            "rule_definition_path",
            "guarantee_definition_path",
        ]
        for p in paths:
            dict_[p] = str(dict_[p]) if dict_[p] is not None else None
        return dict_
