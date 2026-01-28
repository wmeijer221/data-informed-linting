import sklearn.ensemble
import pandas
import sklearn.model_selection
import sklearn.preprocessing

df = pandas.read_csv(r"{data_path_0}")
X = df[["x1", "x2", "x97"]]
df_labels = pandas.read_csv(r"{data_path_1}")
y = df_labels["y"]

Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(
    X, y, train_size=0.8, random_state=42)

ss = sklearn.preprocessing.StandardScaler()
Xtrain = ss.fit_transform(Xtrain)
rf = sklearn.ensemble.RandomForestClassifier(random_state=42, max_samples=0.6)
rf.fit(Xtrain, ytrain)

Xtest = ss.transform(Xtest)
predictions = rf.predict(Xtest)
