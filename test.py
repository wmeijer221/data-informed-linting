
from dille.util.astroid.call_interface import get_function_id_from_call
import astroid
source = """

numerical = ds.select_dtypes(include=[numpy.number]).columns.tolist()

columns = X_train.columns
"""

tree = astroid.parse(source)

call = tree.body[0].value


id = get_function_id_from_call(call)

print(id)



source = """

import pandas

ds = pandas.read_csv('some_path.csv')

q = [numpy.number]

r1 = ds.select_dtypes(include=q)
numerical = r1.columns.tolist()

columns = X_train.columns
"""



tree = astroid.parse(source)

call = tree.body[4].value


id = get_function_id_from_call(call)

print(id)



# from dille.util.astroid.internal_to_public_alias_mapping.internal_to_public_alias_mapping import map_to_public_alias

# print(map_to_public_alias('pandas.core.dtypes.missing.isna'))
