from typing import Any, Dict, Optional, Tuple


class CompositeDict:
    """
    A dictionary-like class that handles composite keys (tuples) by storing them
    as nested dictionaries.
    """

    def __init__(self, initial_dict: Optional[Dict[str, Any]] = None):
        if initial_dict is None:
            self._data = dict()
        else:
            self._data = initial_dict

    def __setitem__(self, key: Tuple | Any, value: Any) -> None:
        """
        Sets a value. If key is a tuple (a, b, c), it stores it as
        self._data[a][b][c] = value.
        """
        if isinstance(key, tuple):
            current_level = self._data
            for Part in key[:-1]:
                if Part not in current_level:
                    current_level[Part] = dict()
                current_level = current_level[Part]
                if not isinstance(current_level, dict):
                    # This scenario might happen if a key prefix was previously set as a leaf value.
                    # e.g. d[(a,b)] = 1, then d[(a,b,c)] = 2. 'b' points to 1, not a dict.
                    # For now, we validly overwrite/error depending on requirement.
                    # Implicitly here, we might need to overwrite or raise.
                    # Let's assume we overwrite leaf with new dict for simplicity or raise error?
                    # The prompt implies strictly nested structure.
                    # Let's enforce that intermediate nodes must be dicts.
                    # If we encounter a non-dict where we need one, we overwrite it.
                    current_level = dict()
                    # Wait, if current_level was assigned from current_level[Part],
                    # and it's not a dict, we need to fix the PARENT's reference.
                    # This logic is slightly flawed for the overwrite case.
                    pass

            # Correct logic for nested set:
            current = self._data
            for part in key[:-1]:
                if part not in current or not isinstance(current[part], dict):
                    current[part] = dict()
                current = current[part]
            current[key[-1]] = value
        else:
            self._data[key] = value

    def __getitem__(self, key: Tuple | Any) -> Any:
        """
        Gets a value. If key is a tuple (a, b, c), it retrieves
        self._data[a][b][c].
        """
        if isinstance(key, tuple):
            current = self._data
            for part in key:
                if isinstance(current, dict) and part in current:
                    current = current[part]
                else:
                    raise KeyError(f"Could not find entry for key '{key}'")
            return current
        else:
            return self._data[key]

    def to_dict(self) -> Dict[str, Any]:
        """Exports the inner dictionary."""
        return self._data

    def items(self, depth: int):
        """
        Yields (key_tuple, value) for keys at the specified depth.

        Args:
            depth: The depth of keys to retrieve.
                   depth=1 yields (k, val) for top-level keys.
                   depth=2 yields ((k1, k2), val) for second-level keys.
        """
        if depth < 1:
            raise ValueError("Depth must be at least 1")

        def _recursive_items(current_dict, current_path, current_depth):
            if current_depth == depth:
                # We reached the target depth.
                # If we are at depth 1, current_path is empty tuple initially.
                # However, we iterate over keys here.
                # The prompt says: "if the key is a tuple (a, b, c) and a value q... yields that composite key"
                # So if depth=3, we want to yield ((a,b,c), q).

                # Wait, the logic is: we need to yield *entries* that are *at* that depth.
                # Does "at depth" mean the leaf value is at that depth?
                # Or that we return the sub-dictionary at that depth?
                # "yields that composite key, and the underlyin value"
                # If we have d[a][b] = {c: 1}, and we ask for depth=2:
                # Should we yield ((a, b), {c: 1})? Yes, "underlying value".
                for k, v in current_dict.items():
                    full_key = current_path + (k,)
                    yield full_key, v
            else:
                # We need to go deeper
                for k, v in current_dict.items():
                    if isinstance(v, dict):
                        new_path = current_path + (k,)
                        yield from _recursive_items(v, new_path, current_depth + 1)

        yield from _recursive_items(self._data, (), 1)

    def load_dict(self, data: Dict[str, Any]) -> None:
        """Imports an external dictionary to use as the inner structure."""
        self._data = data

    def __repr__(self):
        return repr(self._data)
