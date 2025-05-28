import sklearn.svm
import pandas

df = pandas.read_csv(r"{data_path_0}")
X = df[["x1", "x2", "x97"]]
df_labels = pandas.read_csv(r"{data_path_1}")
y = df_labels[["y"]]
svc = sklearn.svm.SVC(break_ties=True, decision_function_shape="ovr")
svc.fit(X, y)
predictions = svc.predict(X)
