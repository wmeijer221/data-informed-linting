import json
from pathlib import Path

from dille.config import get_setting, ConfigKeys
from dille.rules.properties.property_container import PropertyContainer
from dille.rules.properties.property import DataProperty

DEFAULT_PRECOMPUTED_KEY = "precomputed{}{}"


def build_property_container(data_name: str, timestamp: int | str) -> PropertyContainer | None:
    data_backend = get_setting(ConfigKeys.DataBackend)

    match (data_backend):
        # TODO: extract backend options to a separate file.
        # Currently, we're tightly coupled with `data_loader.py`.
        # TODO: Optimally, precomputed properties and calculated properties are not mutually exclusive.
        # They should be complementary.
        case "precomputed":
            container = load_from_precomputed(data_name, timestamp)
        case _:
            # TODO: The proprty container specifies delimiters in the constructor.
            # We could probably load those here from some config file if we want.
            container = PropertyContainer()

    return container


def load_from_precomputed(data_name: str, timestamp: int | str) -> PropertyContainer | None:
    """
    Creates a `PropertyContainer` instance with properties
    corresponding to the provided timetstamp.
    """
    precomputed_path = get_setting(ConfigKeys.PrecomputedPropertyPath)
    precomputed_path = Path(precomputed_path)
    with open(precomputed_path, "r", encoding="utf-8") as precomputed_file:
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
            real_key = DEFAULT_PRECOMPUTED_KEY.format(properties._compound_delimiter, key)
            prop = DataProperty(real_key, value)
            properties[real_key] = prop

    return properties
