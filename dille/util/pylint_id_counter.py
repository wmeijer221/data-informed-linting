_VALID_ID_TYPES = {"C", "R", "W", "E", "F", "I"}
_VALID_NUMBER_RANGE = (0, 9999)
_FILL_LENGTH = 4


class PylintIDCounter:
    def __init__(self, id_type: str, id_number: int = 0):
        assert id_type in _VALID_ID_TYPES, f"ID type '{id_type}' is invalid"
        assert (
            id_number >= _VALID_NUMBER_RANGE[0] and id_number <= _VALID_NUMBER_RANGE[1]
        ), f"ID starting number {id_number} is invalid"
        self._id_type = id_type
        self._id_number = id_number

    def get_next(self) -> str:
        self._id_number += 1
        code = str(self._id_number).zfill(_FILL_LENGTH)
        code = f"{self._id_type}{code}"
        return code
