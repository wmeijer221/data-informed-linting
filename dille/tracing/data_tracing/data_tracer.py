from collections.abc import Mapping, Generator
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Tuple, Any

import astroid
import pandas as pd

from dille.data_loading.loader import get_supported_loaders, UnsupportedLoaderException
from dille.tracing.data_tracing.properties.property_container import PropertyContainer
from dille.tracing.data_tracing.properties.property_container_builder import PropertyContainerBuilder
from dille.util.astroid_utils import get_function_id_from_call
from dille.util.safe_dict import SafeDict
from dille.util.command_helper.astroid_command_helper import AstroidCommandHelper


logger = logging.getLogger(__name__)

DataMapping = Mapping[Tuple[str], Mapping[int, "Data"]]


@dataclass
class Data:
    """Data object to store datasets with their properties."""

    # TODO: Replace `dataset` with an `ObjectProxy` object instead of a DataFrame.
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
        self._property_container_builder = PropertyContainerBuilder(
            data_backend, precomputed_path)
        self._get_ds_from = AstroidCommandHelper(
            self, command_prefix="_get_dataset_from_")
        self._add_ds_from = AstroidCommandHelper(
            self, command_prefix="_add_dataset_from_")

    def add_dataset_from(self, node: astroid.NodeNG, **kwargs) -> bool:
        is_supported, success = self._add_ds_from.safe_call(node, **kwargs)
        success = is_supported and success
        if not success:
            logger.warning(f"Could not resolve add_dataset_from for `{node}`")
        return success

    def get_properties(
        self,
        data_name: astroid.Name | astroid.AssignName | str,
        node: astroid.NodeNG | None = None,
        use_geq: bool = False,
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
            raise TypeError(
                f"Expected astroid.Name but received {type(data_name)}")

        timestamp = self._get_timestamp_from_node(node)
        # HACK: This is a workaround that most likely won't work when we redefine time.
        if use_geq:
            timestamp += 1
        data = self._get_data_at(data_key, timestamp)

        return data

    def _get_dataset_from(self, node: astroid.NodeNG, **kwargs) -> Tuple[bool, Data]:
        success, res = self._get_ds_from.safe_call(node, **kwargs)
        if not success:
            logger.warning(f"Could not resolve _get_dataset_from for `{node}`")
        return success, res

    def _get_data_from(self, node: astroid.NodeNG, dataset_name: str, **kwargs) -> None | Generator[PropertyContainer]:
        success, dataset = self._get_dataset_from(node, **kwargs)
        if not success:
            return None

        properties = self._build_property_container(dataset_name, node)
        if properties is None:
            return None

        data = Data(dataset, properties)
        yield dataset_name, data

        # TODO: Separate this to support other representations.
        if isinstance(dataset, pd.DataFrame):
            for col in dataset.columns:
                col_series = dataset[col]
                key_tup = (dataset_name, col)
                # NOTE: The only reason `key` is a string is for serialization reasons.
                # This assumption should probably be dealt with somewhere else.
                key = "-".join(key_tup)
                col_props = self._build_property_container(key, node)
                col_data = Data(col_series, col_props)
                yield key_tup, col_data

        # return data

    def _add_dataset_from_assign(self, node: astroid.Assign) -> bool:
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

        # NOTE: astroid.Assign.target is only length > 1 when you're doing a changed assignment; i.e., a = b = c = 1
        for targets in node.targets:
            targets = targets.elts if isinstance(
                targets, astroid.Tuple) else [targets]

            for target in targets:
                if isinstance(target, astroid.Subscript):
                    # NOTE: I assume the target is one element of type AssignName.
                    assert isinstance(target.value, astroid.Name)
                    assert isinstance(target.slice, astroid.Const)
                    data_key = (target.value.name, target.slice.value)
                # NOTE: I assume the target is one element of type AssignName.
                elif isinstance(target, (astroid.Name, astroid.AssignName)):
                    data_key = target.name

                source_node = node.value
                data = self._get_data_from(source_node, dataset_name=data_key)
                if data is None:
                    # NOTE: Even though the data can be None, we will always add an entry as it is possible to add
                    # promised properties to the datasource later.
                    [data] = Data(None, PropertyContainer())

                timestamp = self._get_timestamp_from_node(node)
                # TODO: We need to account for data being written to the same name.
                # When they're overwritten, it's fine, but sometimes, they cease to exist (e.g., when dropping cols).
                for key, ele in data:
                    self._data[key][timestamp] = ele

        return True

    def _get_dataset_from_call(self, node: astroid.Call) -> Data:
        func_id = get_function_id_from_call(node)

        logger.info(f"Loading dataframe using '{func_id}'")

        try:
            load_dataset = self._supported_data_loading(key=func_id)
        except UnsupportedLoaderException:
            logger.warning(
                f"Unsupported function id for data loading '{func_id}'")
            return None

        dataset = load_dataset(node)
        return dataset

    def _get_dataset_from_subscript(self, node: astroid.Subscript) -> Any:
        source = node.value
        _, dataset = self._get_dataset_from(source)
        if dataset is None:
            return None

        # TODO: 1) I'm not sure if these are the only ones, and 2) we probably need some recursive solution to deal with lists?
        match type(node.slice):
            case astroid.List:
                columns = [ele.value for ele in node.slice.elts]
                dataset = dataset[columns]
            case astroid.Const:
                dataset = dataset[node.slice.value]
            case astroid.Compare:
                # TODO: This dataset WILL have specific properties.
                # TODO: Figure out how to implemen this.
                dataset = None
        return dataset

    def _get_dataset_from_attribute(self, node: astroid.Attribute) -> Any:
        source = node.expr
        _, source_data = self._get_dataset_from(source)
        # TODO: We make a STRONG assumption about OUR dataset class being the same as the class that's used in the script.
        if hasattr(source_data, node.attrname):
            value = getattr(source_data, node.attrname)
            return value
        return source_data

    def _get_dataset_from_name(self, node: astroid.Name) -> Any:
        name = node.name
        timestamp = self._get_timestamp_from_node(node)
        data = self._get_data_at(name, timestamp)
        if data is None:
            return None
        return data.dataset

    def _build_property_container(self, dataset_name: str, node: astroid.NodeNG) -> PropertyContainer | None:
        timestamp = self._get_timestamp_from_node(node)
        properties = self._property_container_builder.build_property_container(
            dataset_name, timestamp)
        return properties

    def _get_data_at(self, data_key: str, timestamp: int) -> Data | None:
        """Returns a past dataset state that is the closest to the provided time."""
        if data_key not in self._data:
            return None
        last_t = None
        # NOTE: This assumes the data is stored as a queue.
        for t in self._data[data_key].keys():
            # NOTE: This assumption (>) is highly dependent on the granularity of time.
            if t >= timestamp:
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
