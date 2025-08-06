import pandas

df = pandas.read_csv(r"{data_path_0}")
X = df['x1']
df_y = pandas.read_csv(r'{data_path_1}')
y = df_y['y']
X = X.dropna(inplace=False)
y = y.iloc[X.index]
X.describe()
y.describe()
