import sklearn.preprocessing
import pandas

df = pandas.read_csv(r"{data_path_0}")
X = df[["x1", "x2", "x97"]]

ss = sklearn.preprocessing.StandardScaler(with_mean=True, with_std=True)
ss.fit(X)
scaled = ss.transform(df)
