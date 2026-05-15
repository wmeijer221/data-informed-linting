import pandas as pd
import sklearn.ensemble as ensemble
from sklearn.model_selection import train_test_split as tts

df = pd.read_csv(r"{data_path_0}")
df_labels = pd.read_csv(r"{data_path_1}")

X = df[["x1", "x2"]]
y = df_labels["y"]

X_train, X_test, y_train, y_test = tts(X, y, test_size=0.2, random_state=42)

rf = ensemble.RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
print(rf.predict(X_test))
