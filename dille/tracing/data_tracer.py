from collections.abc import Mapping
from dataclasses import dataclass
import logging
from pathlib import Path

import astroid
import pandas as pd

from dille.data_loading.loader import get_supported_loaders, UnsupportedLoaderException
from dille.rules.properties.property_container import PropertyContainer
from dille.rules.properties.property_container_builder import PropertyContainerBuilder
from dille.util.astroid_utils import get_function_id_from_call
from dille.util.safe_dict import SafeDict


logger = logging.getLogger(__name__)

DataMapping = Mapping[str, Mapping[int, "Data"]]


@dataclass
class Data:
    """Data object to store datasets with their properties."""

    dataset: pd.DataFrame | None
    properties: PropertyContainer


class DataTracer:
    """
    Tracks and manages datasets defined in the code during AST analysis.
    It maintains an internal registry of datasets and provides functionality to add and manage them.
    """

    def __init__(self, data_backend: str, precomputed_path: Path):
        self._data: DataMapping = SafeDict(default_value=dict)
        self._supported_data_loading = get_supported_loaders(data_backend)
        self._property_container_builder = PropertyContainerBuilder(data_backend, precomputed_path)

    def add_dataset_from_assign(self, assign_node: astroid.Assign) -> bool:
        """
        Analyzes an assignment node to determine if it represents a dataset and adds it to the internal dataset tracker.

        This method inspects an `astroid.Assign` node to check whether it corresponds to a dataset. If the dataset is
        identified, it updates the relevant internal structures and returns `True`. Otherwise, it returns `False`.

        Args:
            assign_node (astroid.Assign):
                The assignment node from the Abstract Syntax Tree (AST) to be analyzed. This node represents an assignment
                operation in the code.

        Returns:
            bool:
                `True` if the assignment node is identified and successfully added as a dataset, `False` otherwise.
        """

        source_node = assign_node.value

        # NOTE: I assume the target is one element of type AssignName.
        dataset_name = assign_node.targets[0].name

        if isinstance(source_node, astroid.Call):
            data = self._get_dataset_from_call(dataset_name, source_node)
        elif isinstance(source_node, astroid.Subscript):
            data = self._get_dataset_from_subscript(dataset_name, source_node)
        else:
            return False

        if data is None:
            # NOTE: Even though the data can be None, we will always add an entry as it is possible to add
            # promised properties to the datasource later.
            data = Data(None, PropertyContainer())

        timestamp = self._get_timestamp_from_node(assign_node)
        self._data[dataset_name][timestamp] = data

        return True

    def get_properties(
        self, data_name: astroid.Name | astroid.AssignName | str, node: astroid.NodeNG | None = None
    ) -> Data | None:
        """
        Retrieve the properties associated with a given dataset name.
        """
        # TODO: This method's operands might be too restrictive for general use.
        # In any case, they're not very intuitive to use.

        if isinstance(data_name, (astroid.Name, astroid.AssignName)):
            node = data_name
            data_key = data_name.name
        elif isinstance(data_name, str):
            node = node
            data_key = data_name
        else:
            raise TypeError(f"Expected astroid.Name but received {type(data_name)}")

        timestamp = self._get_timestamp_from_node(node)
        data = self._get_data_at(data_key, timestamp)

        return data

    def _get_dataset_from_call(self, dataset_name: str, call_node: astroid.Call) -> Data:
        func_id = get_function_id_from_call(call_node)

        logger.info(f"Loading dataframe using '{func_id}'")

        try:
            load_dataset = self._supported_data_loading(key=func_id)
        except UnsupportedLoaderException:
            logger.warning(f"Unsupported function id for data loading '{func_id}'")
            return None

        dataset = load_dataset(call_node)
        properties = self._build_property_container(dataset_name, call_node)
        if properties is None:
            return None

        data = Data(dataset, properties)
        return data

    def _get_dataset_from_subscript(self, dataset_name: str, subscript_node: astroid.Subscript) -> Data:
        # TODO: This should be separated as much as possible from this class.
        # NOTE: I assume we subscript on a previously used dataset.
        # NOTE: This does not account for dataframe -> series transformations.
        source_name = subscript_node.value.name
        if source_name not in self._data:
            return None
        # other_dataset = self._data[source_name]
        # NOTE: This currently ignores iloc etc. assignments.
        # NOTE: This currently ignores indexing rows.
        columns = [ele.value for ele in subscript_node.slice.elts]
        old_data = self._get_data_at(source_name, subscript_node.lineno)
        # TODO: We might want to handle this a little better by encapsulating the dataset.
        dataset = None if old_data.dataset is None else old_data.dataset[columns]
        properties = self._build_property_container(dataset_name, subscript_node)
        if properties is None:
            return None
        data = Data(dataset, properties)
        return data

    def _build_property_container(self, dataset_name: str, node: astroid.NodeNG) -> PropertyContainer | None:
        timestamp = self._get_timestamp_from_node(node)
        properties = self._property_container_builder.build_property_container(dataset_name, timestamp)
        return properties

    def _get_data_at(self, data_key: str, timestamp: int) -> Data | None:
        """Returns a past dataset state that is the closest to the provided time."""
        if data_key not in self._data:
            return None
        last_t = None
        # NOTE: This assumes the data is stored as a queue.
        for t in self._data[data_key].keys():
            # NOTE: This assumption (>) is highly dependent on the granularity of time.
            if t > timestamp:
                break
            last_t = t
        if last_t is None:
            return None
        data = self._data[data_key][last_t]
        return data

    def _get_timestamp_from_node(self, node: astroid.NodeNG) -> int:
        # TODO: This is an incorrect assumption and will not work for custom methods, and nested statements.
        # We could replace it with the order in which pylint iterates through the AST
        # And just count the number of instances we end up processing and assign that to time.
        # If pylint follows execution order, our "timestamps" will always be accurate and we don't
        # have to implement anything ourselves. We can't use a regular counter for this, and this needs to
        # come from an inherent property of NodeNG as not doing so would make precomputed properties not
        # compatible across different Dille versions (as we will end up processing a different number of
        # nodes in different versions). We probably don't want to consider code updates at this point.
        t = node.lineno
        return t
