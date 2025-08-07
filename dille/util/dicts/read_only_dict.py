def _readonly(self, *args, **kwargs):
    raise RuntimeError("Cannot modify ReadOnlyDict.")


class ReadOnlyDict(dict):
    __setitem__ = _readonly
    __delitem__ = _readonly
    pop = _readonly
    popitem = _readonly
    clear = _readonly
    update = _readonly
    setdefault = _readonly


def to_read_only_dict(original: dict) -> ReadOnlyDict:
    """
    Converts a mutable dictionary and all child dictionaries into a read-only dictionary.
    """
    copy = dict()
    for key in original.keys():
        value = original[key]
        if isinstance(value, dict):
            value = to_read_only_dict(value)
        copy[key] = value
    ro_dict = ReadOnlyDict(copy)
    return ro_dict
