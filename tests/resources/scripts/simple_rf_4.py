import sklearn.ensemble
import pandas
import sklearn.preprocessing
import sklearn.model_selection

df = pandas.read_csv(r"{data_path_0}")
df_labels = pandas.read_csv(r"{data_path_1}")


def create_model(X_data, y_data, x_labels, y_label):
    X = X_data[x_labels]
    y = y_data[y_label]
    Xtrain, Xtest, ytrain, ytest = sklearn.model_selection.train_test_split(
        X, y, train_size=0.8, random_state=42)
    ss = sklearn.preprocessing.StandardScaler()
    Xtrain = ss.fit_transform(Xtrain)
    rf = sklearn.ensemble.RandomForestClassifier(
        random_state=42, max_samples=0.6)
    rf.fit(Xtrain, ytrain)
    predictions = rf.predict(Xtest)
    return predictions


predictions = create_model(df, df_labels, ["x1", "x2", "x97"], "y")
