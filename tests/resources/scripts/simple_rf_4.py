import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv(r"{data_path_0}")
df_labels = pd.read_csv(r"{data_path_1}")


def create_model(X_data, y_data, x_labels, y_label):
    X = X_data[x_labels]
    y = y_data[y_label]
    Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, train_size=0.8, random_state=42)
    ss = StandardScaler()
    Xtrain = ss.fit_transform(Xtrain)
    rf = RandomForestClassifier(random_state=42, max_samples=0.6)
    rf.fit(Xtrain, ytrain)
    predictions = rf.predict(Xtest)
    return predictions


predictions = create_model(df, df_labels, ["x1", "x2", "x97"], "y")
