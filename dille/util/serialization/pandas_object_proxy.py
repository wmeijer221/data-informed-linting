from dille.util.serialization.object_proxy import FilteredObjectProxy


class PandasDataFrameObjectProxy(FilteredObjectProxy):
    """
    Helper class for `pandas.DataFrame` filtering out some attributes
    that trigger infinite recursions.
    """

    def _setup(self):
        self._blacklist = {"T",  "at", 'iat', 'array', 'data', 'parents'}


class PandasSeriesObjectProxy(FilteredObjectProxy):
    """
    Helper class for `pandas.Series` filtering out some attributes
    that trigger infinite recursions.
    """

    def _setup(self):
        self._blacklist = {"T", "at", 'iat'}
