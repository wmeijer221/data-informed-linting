def to_non_none_composite_key(comp_key: tuple) -> tuple:
    # We replace `None` entries as they're automatically parsed by
    # json when they're used as keys. Parsing it ourselves gives us
    # control over the matter.
    new_key = tuple(ele if ele is not None else "None" for ele in comp_key)
    return new_key
