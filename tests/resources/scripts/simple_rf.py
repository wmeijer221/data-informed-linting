import sklearn.ensemble
import pandas

df = pandas.read_csv(r"{data_path_0}")
X = df[["x1", "x2", "x97"]]
df_labels = pandas.read_csv(r"{data_path_1}")
y = df_labels["y"]
rf = sklearn.ensemble.RandomForestClassifier(random_state=42, max_samples=0.6)
res = rf.fit(X, y)
