from dille.util.dicts.safe_dict import SafeDict


def _to_acr(word: str) -> str:
    word = word.replace("_", "").upper()
    return word


class DefintionIDBuilder:
    def __init__(self, id_class: str = ""):
        self._counters = SafeDict(default_value=1)
        self._id_class = id_class

    def build_definition_id(self, api: str) -> str:
        parts = api.split(".")
        module = _to_acr(parts[0])
        endpoint = _to_acr(parts[-1])
        if len(parts) > 2:
            cls = parts[-2]
            has_capital = any(c.isupper() for c in cls)
            if has_capital:
                cls = _to_acr(cls)
                endpoint = "".join((cls[0:2], endpoint[:2]))
        padding = "XXXXXXX"
        key = "".join((module[:3], endpoint[:4]))
        key_length = len(key)
        key = "".join((key, padding[key_length:]))
        counter = self._counters[key]
        self._counters[key] += 1
        key = f"DIL{self._id_class}{key}{counter:04d}"
        return key
