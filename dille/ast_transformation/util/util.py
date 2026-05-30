
class NameGenerator:
    def __init__(self, *, format: str, counter_start: int = 0):
        self.__name_format = format
        self.__counter = counter_start
        assert self.__counter >= 0, 'counter cannot be negative'
        self._verify_format()

    def _verify_format(self):
        self.get_next_name()

    def get_next_name(self) -> str:
        next_name = self.__name_format.format(value=self.__counter)
        self.__counter += 1
        return next_name
