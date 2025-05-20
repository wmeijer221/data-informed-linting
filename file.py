from catboost import Pool
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split

import pandas
from jupyter_client.session import utcnow
trd = pandas.read_csv('./data/cs-training.csv')
tsd = pandas.read_csv('./data/cs-test.csv')


df = trd.drop(['Unnamed: 0'], axis=1)

df_numeric = df.select_dtypes(include='number')
dil_df_median = df_numeric.median()
df_numeric.fillna(dil_df_median, inplace=True)

df_object = df.select_dtypes(exclude='number')
df_numeric = df_numeric.drop(['SeriousDlqin2yrs'], axis=1)

X = df_numeric
y = df[['SeriousDlqin2yrs']]

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.3, random_state=42)

X_valid1, X_valid2, y_valid1, y_valid2 = train_test_split(
    X_valid, y_valid, test_size=0.5, random_state=42)

cat_features = ['NumberRealEstateLoansOrLines', 'NumberOfOpenCreditLinesAndLoans',
                'NumberOfTime30-59DaysPastDueNotWorse', 'age', 'NumberOfTime60-89DaysPastDueNotWorse']
eval_pool = Pool(X_valid1, y_valid1, cat_features)
cl = CatBoostClassifier(eval_metric='AUC', random_seed=42)
cl.fit(X_train, y_train, cat_features,
       eval_set=eval_pool,
       early_stopping_rounds=100,
       use_best_model=True,
       verbose=0)

p_valid2 = cl.predict_proba(X_valid2)
p_valid2 = p_valid2[:, 1]
dil_roc_auc_score = roc_auc_score(y_valid2, p_valid2)
print(dil_roc_auc_score)

dil_fi_data = cl.feature_importances_
dil_fi_index = df.drop('SeriousDlqin2yrs', axis=1)
dil_fi_index = dil_fi_index.columns
dil_fi_columns = ["Importance"]
feat_importances = pandas.DataFrame(
    dil_fi_data, index=dil_fi_index, columns=["Importance"])
feat_importances.sort_values(by='Importance', ascending=False, inplace=True)

test = trd.drop(['Unnamed: 0'], axis=1)

test_n = test.select_dtypes(include='number')
dil_test_n_median = test_n.median()
test_n.fillna(dil_test_n_median, inplace=True)

test_n = test_n.drop(['SeriousDlqin2yrs'], axis=1)
X_test_2 = test_n

dil_predictions = cl.predict_proba(X_test_2)
predictions = dil_predictions[:, 1]

submission = pandas.DataFrame({'Id': test.index+1, 'Probability': predictions})
submission.to_csv('./data/submission.csv', index=False)

out = pandas.read_csv("./data/sampleEntry.csv")
X_test = tsd.drop(["Unnamed: 0", "SeriousDlqin2yrs"], axis=1)
dil_X_test_median = X_test.dropna()
dil_X_test_median = dil_X_test_median.median()
X_test = X_test.fillna(dil_X_test_median)

out_probability = cl.predict_proba(X_test)
out["Probability"] = out_probability[:, 1]
out.to_csv("submission.csv", index=False)
