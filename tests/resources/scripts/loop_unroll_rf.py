import pandas
import sklearn.ensemble

df = pandas.read_csv(r"{data_path_0}")
df_labels = pandas.read_csv(r"{data_path_1}")

X = df[["x1", "x2"]]
y = df_labels["y"]

# Test WellDefinedLoopUnroller
configs = [
    {{"max_depth": 2}},
    {{"max_depth": 5}}
]

for config in configs:
    rf = sklearn.ensemble.RandomForestClassifier(random_state=42, **config)
    rf.fit(X, y)
    print(rf.predict(X))
