import pandas
import sklearn.ensemble
import sklearn.model_selection

df = pandas.read_csv(r"{data_path_0}")
df_labels = pandas.read_csv(r"{data_path_1}")

X = df[["x1", "x2"]]
y = df_labels["y"]

# Test ChainSplitter and CallArgumentExtractor
# This has an attribute chain, a call, and nested calls.
predictions = sklearn.ensemble.RandomForestClassifier(random_state=42).fit(X, y).predict(X)

print(predictions)
