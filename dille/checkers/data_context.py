from dille.util.safe_dict import SafeDict
import astroid
import logging
import pandas as pd
from collections.abc import Mapping, Callable
from typing import Tuple
import numpy as np
import math
from dataclasses import dataclass

from dille.checkers.data_loaders.supported import get_supported_loaders
from dille.util.astroid_utils import get_function_id_from_call
from dille.checkers.properties.dataset_properties import DatasetProperties


logger = logging.getLogger(__name__)

DataMapping = Mapping[str, Mapping[int, 'Data']]


@dataclass
class Data:
    """Data object to store datasets with their properties."""
    dataset: pd.DataFrame
    properties: DatasetProperties


class DatasetTracker:
    """
    Tracks and manages datasets defined in the code during AST analysis.
    It maintains an internal registry of datasets and provides functionality to add and manage them.
    """

    def __init__(self):
        self._data: DataMapping = SafeDict(default_value=dict)
        self.__supported_data_loading = get_supported_loaders()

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
            data = self._get_dataset_from_call(source_node)
        elif isinstance(source_node, astroid.Subscript):
            data = self._get_dataset_from_subscript(
                source_node)
        else:
            return False

        if data is None:
            return False

        data.properties.set_name(dataset_name)

        timestamp = self._get_time(assign_node)
        self._data[dataset_name][timestamp] = data

        return True

    def _get_dataset_from_call(self, call_node: astroid.Call) -> Data:
        func_id = get_function_id_from_call(call_node)

        if func_id not in self.__supported_data_loading:
            logger.warning(
                f"Unsupported function id for data loading '{func_id}'")
            return None

        logger.info(f"Loading dataframe using '{func_id}'")

        load_dataset = self.__supported_data_loading[func_id]
        dataset = load_dataset(call_node)
        properties = DatasetProperties(dataset)

        data = Data(dataset, properties)
        return data

    def _get_dataset_from_subscript(self, subscript_node: astroid.Subscript) -> Data:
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
        old_data = self._get_dataset_at(
            source_name, subscript_node.lineno)
        dataset = old_data.dataset[columns]
        properties = DatasetProperties(dataset)
        properties.inherit_from(columns, old_data.properties)
        data = Data(dataset, properties)
        return data

    def _get_dataset_at(self, name: str, time: int) -> Data | None:
        """Returns a past dataset state that is the closest to the provided time."""
        if name not in self._data:
            return None
        last_t = None
        # NOTE: This assumes the data is stored as a queue.
        for t in self._data[name].keys():
            # NOTE: This assumption (>=) is highly dependent on the granularity of time.
            if t >= time:
                break
            last_t = t
        if last_t is None:
            return None
        data = self._data[name][last_t]
        return data

    # TODO: These operands might be too restrictive for general use.
    # In any case, it isn't very intuitive to use.

    def get_properties_of(self, dataset: astroid.Name) -> Data | None:
        """
        Retrieve the properties associated with a given dataset name.

        Args:
            dataset_name (astroid.Name | str): The name of the dataset for which
                properties are to be fetched. This can be either an `astroid.Name`
                object or a string representing the dataset name.

        Returns:
            PropertySet|None: A `PropertySet` object containing the dataset's
                properties if found, or `None` if the dataset does not exist
                or has no associated properties.

        Raises:
            TypeError: If `dataset_name` is neither an `astroid.Name` nor a `str`.
        """
        if not isinstance(dataset, astroid.Name):
            raise TypeError(
                "Provided dataset_name is not of type str or astroid.Name.")

        time = self._get_time(dataset)

        if isinstance(dataset, astroid.Name):
            dataset = dataset.name

        data = self._get_dataset_at(dataset, time)

        return data

    def _get_time(self, node: astroid.NodeNG) -> int:
        # TODO: This is an incorrect assumption and will not work for custom methods, and nested statements.
        t = node.lineno
        return t
