import json
from pathlib import Path

from dille.tracing.data_tracing.properties.property_container import PropertyContainer
from dille.tracing.data_tracing.properties.property import DataProperty

DEFAULT_PRECOMPUTED_KEY = "precomputed{}{}"


class PropertyContainerBuilder:
    def __init__(
        self, data_backend: str, precomputed_path: Path | None, precomputed_key: str = DEFAULT_PRECOMPUTED_KEY
    ):
        assert data_backend != "precomputed" or (data_backend == "precomputed" and precomputed_path is not None)
        self._data_backend = data_backend
        self._precomputed_path = precomputed_path
        self._precomputed_key = precomputed_key

    def build_property_container(self, data_name: str, timestamp: int | str) -> PropertyContainer | None:
        match (self._data_backend):
            # TODO: extract backend options to a separate file.
            # Currently, we're tightly coupled with `data_loader.py`.
            # TODO: Optimally, precomputed properties and calculated properties are not mutually exclusive.
            # They should be complementary.
            case "precomputed":
                container = self._load_from_precomputed(data_name, timestamp)
            case _:
                # TODO: The proprty container specifies delimiters in the constructor.
                # We could probably load those here from some config file if we want.
                container = PropertyContainer()

        return container

    def _load_from_precomputed(self, data_name: str, timestamp: int | str) -> PropertyContainer | None:
        """
        Creates a `PropertyContainer` instance with properties
        corresponding to the provided timetstamp.
        """
        with open(self._precomputed_path, "r", encoding="utf-8") as precomputed_file:
            precomputed = json.load(precomputed_file)

        # TODO: We want to remove this option of data being None.
        # If there is no data, we shouldn't try to collect it's properties.
        if data_name not in precomputed:
            return None

        if isinstance(timestamp, int):
            timestamp = str(timestamp)
        properties = PropertyContainer()
        if timestamp in precomputed[data_name]:
            precomputed = precomputed[data_name][timestamp]
            for key, value in precomputed.items():
                # NOTE: I'm not sure if this is the right call. In principle guarantees should
                # be inferrable for the other proprties, so this shouldn't cause any issues.
                if key.startswith("guarantee;"):
                    continue
                real_key = self._precomputed_key.format(properties._compound_delimiter, key)
                prop = DataProperty(real_key, value)
                properties[real_key] = prop

        return properties
