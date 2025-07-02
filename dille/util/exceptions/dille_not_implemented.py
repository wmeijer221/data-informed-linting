
MSG_PREFIX = "Not Implemented in Dille: "


class DilleNotImplementedError(NotImplementedError):
    def __init__(self, msg: str, *args):
        msg = MSG_PREFIX + msg
        super().__init__(msg, *args)
