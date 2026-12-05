import pandas
import sklearn.ensemble
import sklearn.model_selection

X = pandas.read_csv(r"{data_path_0}")
label_data = pandas.read_csv(r"{data_path_1}")
y = label_data["y"]

rf1 = sklearn.ensemble.RandomForestClassifier(random_state=42, max_samples=0.6)
# Fitted and predicted on the same data: missing validation (RFC-0207), which RFC-0203 leaves alone.
rf1.fit(X, y)
predictions = rf1.predict(X)

Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(X, y, train_size=0.8, random_state=42)

rf2 = sklearn.ensemble.RandomForestClassifier(random_state=42, max_samples=0.6)
rf2.fit(Xtrain, ytrain)
predictions = rf2.predict(Xtest)

rf3 = sklearn.ensemble.RandomForestClassifier(random_state=42, max_samples=0.6)
rf3.fit(Xtrain, ytrain)
predictions = rf3.predict(Xtrain)
