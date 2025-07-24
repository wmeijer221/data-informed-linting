
class DilleException(Exception):
    """
    A base exception for custom Dille exceptions.
    Ensures that each exception that is parsed to a string
    has some amount of information in it (i.e., the exception type).

    This class is meant to be used by exceptions that are thrown while
    doing the AST analysis, as these exceptions are printed to the console
    instead of being raised.
    """

    def __init__(self, *args):
        super().__init__(*args)

    def __str__(self):
        # Now the string is 'DilleException(*args)' instead of '*args',
        # which is much better as with an empty args the latter would
        # be an empty string.
        return repr(self)
