from typing import Mapping

from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.extract_pipeline.pipeline_extracter import PipelineNode


class BaseFormatter:
    KEY = ""

    def __init__(self) -> None:
        if len(self.KEY) == 0:
            raise ValueError(f"KEY must be set to something.")

    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        raise DilleNotImplementedError()
