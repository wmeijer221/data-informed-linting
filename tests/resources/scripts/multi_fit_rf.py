import sklearn.ensemble
import pandas
import sklearn.preprocessing
import sklearn.model_selection

df = pandas.read_csv(r"{data_path_0}")
X = df[["x1", "x2", "x97"]]
df_labels = pandas.read_csv(r"{data_path_1}")
y = df_labels["y"]
Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, train_size=0.8, random_state=42)
ss = sklearn.preprocessing.StandardScaler()
Xtrain = ss.fit_transform(Xtrain)
Xtest = ss.transform(Xtest)
rf1 = sklearn.ensemble.RandomForestClassifier(random_state=55, max_samples=0.65)
rf1.fit(Xtrain, ytrain)
rf2 = sklearn.ensemble.RandomForestClassifier(random_state=42, max_samples=0.6)
rf2.fit(Xtrain, ytrain)
predictions = rf2.predict(Xtest)
