import pandas

df = pandas.read_csv(r"{data_path_0}")
df = df.dropna(inplace=False)
df.describe()
