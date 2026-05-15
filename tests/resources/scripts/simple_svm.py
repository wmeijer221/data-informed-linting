import sklearn.svm
import pandas

df = pandas.read_csv(r"{data_path_0}")
X = df[["x1", "x2", "x97"]]
df_labels = pandas.read_csv(r"{data_path_1}")
y = df_labels["y"]
kernel = "rbf"
svc = sklearn.svm.SVC(kernel=kernel)
svc.fit(X, y)
