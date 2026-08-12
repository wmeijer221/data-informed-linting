from typing import Mapping

import astor
from astroid import nodes

from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.extract_pipeline.formatters.base_formatter import BaseFormatter
from dille.extract_pipeline.pipeline_extracter import PipelineNode


class PythonFormatter(BaseFormatter):
    KEY = "python"

    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        # TODO: implement `PythonFormatter.export`
        raise DilleNotImplementedError()
        pycode = list()

        for value in pipelines.values():
            module = current = value.ast_node
            while not isinstance(module, nodes.Module):
                assert current is not None
                tmp = module
                module = current.parent
                current = tmp
            # print(current)
            pycode.append(current)
            # pycode.append(new_pycode)
        # NOTE: astor doesn't have a handler for nodes.List objects... So this doesn't work.
        pycode_str = astor.to_source(pycode)
        # pycode_str = "\n".join(pycode)

        return pycode_str
