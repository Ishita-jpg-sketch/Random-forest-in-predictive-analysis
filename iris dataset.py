#step 1
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn. model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
#step2 load
data=load_iris()
X=data.data
y=data.target
#step3 split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=RandomForestClassifier(n_estimators=100,
                             max_depth=5,
                             random_state=42)
model.fit(X_train,y_train)
#prediction
y_pred=model.predict(X_test)
print(y_pred)
#accuracy
accuracy=accuracy_score(y_test,y_pred)
print("accuracy",accuracy)
#feature importance
import pandas as pd
feature_importance=pd.Series(model.feature_importances_,index=data.feature_names)
print(feature_importance.sort_values(ascending=False))
#plot
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt
tree=model.estimators_[0]
plt.figure(figsize=(12,8))
plot_tree(tree,feature_names=data.feature_names,
          class_names=data.target_names,
          filled=True)
plt.show()
