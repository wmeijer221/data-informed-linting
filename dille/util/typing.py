def is_primitive(value: object) -> bool:
    return isinstance(value, (int, float, str, bool, type(None)))


def is_standard_object(value: object) -> bool:
    return is_primitive(value) or isinstance(value, (list, dict, tuple, set, frozenset))
