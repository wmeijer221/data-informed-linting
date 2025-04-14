from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import pandas

df = pandas.read_csv(r"{data_path_0}")
X = df[["x1", "x2", "x4"]]
df_labels = pandas.read_csv(r"{data_path_1}")
y = df_labels[["y"]]
rf = sklearn.ensemble.RandomForestClassifier()
rf.fit(X, y)
