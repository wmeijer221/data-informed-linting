"""Class which test ChainIndexingPandasChecker."""

import pylint.testutils
import astroid

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker


IMBALANCE_RULE_ID = "dille-skrff004-target-classes-must-be-balanced"

script = """
#!/usr/bin/env python
# coding: utf-8

# In[1]:


# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy # linear algebra
import pandas # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session


# In[2]:


train_data=pandas.read_csv("./data/train.csv")
train_data.head()


# In[3]:


train_data.shape


# In[4]:


test_data=pandas.read_csv("./data/test.csv")
test_data.head()


# In[5]:


test_data.shape


# In[6]:


women=train_data.loc[train_data.Sex=='female']['Survived']
rate_women=sum(women)/len(women)
print("% of women survived",rate_women)


# In[7]:


men=train_data.loc[train_data.Sex=='male']['Survived']
rate_men=sum(men)/len(men)
print("% of women survived",rate_men)


# In[8]:


from sklearn.ensemble import RandomForestClassifier
y=train_data["Survived"]
features=["Pclass", "Sex","SibSp","Parch","Embarked"]
X=pandas.get_dummies(train_data[features])
X_test=pandas.get_dummies(test_data[features])

model=RandomForestClassifier(n_estimators=600, max_depth=7, random_state=1)
model.fit(X,y)
predictions=model.predict(X_test)
importances=model.feature_importances_


# In[9]:


# import matplotlib.pyplot
# indices=numpy.argsort(importances)
# fig, ax=matplotlib.pyplot.subplots()
# ax.barh(range(len(importances)),importances[indices])
# ax.set_yticks(range(len(importances)))
# _=ax.set_yticklabels(numpy.array(X.columns)[indices])


# In[10]:


from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

train_X, val_X, train_y, val_y = train_test_split(X, y, random_state = 0)
model.fit(train_X, train_y)
val_predictions = model.predict(val_X)
print(mean_absolute_error(val_y, val_predictions))



"""

class TestSklearnRandomForest(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_non_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        module = astroid.parse(script)
        self.walk(module)

        received_messages = self.checker.linter.release_messages()
        print(received_messages)
        
