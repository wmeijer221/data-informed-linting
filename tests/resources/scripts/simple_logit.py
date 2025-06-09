import pandas
import sklearn.linear_model
import sklearn.model_selection
import sklearn.metrics

data = pandas.read_csv(r"{data_path_0}")
X =  data[["x0", "x1", "x3", "x4"]]
y = data["y"]
X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y, test_size=0.2, random_state=42)
model = sklearn.linear_model.LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = sklearn.metrics.accuracy_score(y_test, y_pred)
