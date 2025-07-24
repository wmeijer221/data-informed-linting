MSG_PREFIX = "Not Implemented in Dille: "


class DilleNotImplementedError(NotImplementedError):
    def __init__(self, msg: str, *args):
        super().__init__(MSG_PREFIX, msg, *args)
