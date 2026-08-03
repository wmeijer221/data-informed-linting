from typing import Mapping

from dille.extract_pipeline.pipeline_extracter import PipelineNode
from dille.exceptions.dille_not_implemented import DilleNotImplementedError


class BaseFormatter:
    KEY = ""

    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        raise DilleNotImplementedError()
