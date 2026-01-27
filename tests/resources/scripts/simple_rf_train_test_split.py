import sklearn.ensemble
import pandas
import sklearn.model_selection

X = pandas.read_csv(r"{data_path_0}")
label_data = pandas.read_csv(r"{data_path_1}")
y = label_data['y']

rf1 = sklearn.ensemble.RandomForestClassifier()
rf1.fit(X, y)
predictions = rf1.predict(X)

Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(
    X, y, train_size=0.8)

rf2 = sklearn.ensemble.RandomForestClassifier()
rf2.fit(Xtrain, ytrain)
predictions = rf2.predict(Xtest)

rf3 = sklearn.ensemble.RandomForestClassifier()
rf3.fit(Xtrain, ytrain)
predictions = rf3.predict(Xtrain)
