# NEEDED LIBERIES
# =================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from  sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import classification_report,confusion_matrix,precision_score,recall_score,accuracy_score

# DATASET:
# ======================================================
wine_quality=pd.read_csv(r"C:\Users\sivan\Desktop\ML_DATASET\KNN-CLASSIFICATION\WINE-QUALITY.csv")

x=wine_quality.drop(columns=["quality"],axis=1)
# print(x.columns)
y=wine_quality["quality"]



# EDA
# =========================================================
print("HEAD\n",wine_quality.head())
print("describe\n",wine_quality.describe())
print("info\n",wine_quality.info())
print("shape\n",wine_quality.shape)
print("columns\n",wine_quality.columns)
print("dtypes\n",wine_quality.dtypes)
print("NULL\n",wine_quality.isnull().sum())

# OUTLIER CHECKING:
# ============================================================
numerical_feature=x.select_dtypes(include=np.number)
# print(numerical_feature.columns)

# STANDARD:
# ==============================================================
for feature in numerical_feature:
    sc=StandardScaler()
    x[feature]=sc.fit_transform(x[[feature]])

for  feature in numerical_feature:
    q1=x[feature].quantile(0.25)
    q2=x[feature].quantile(0.75)
    iqr=q2-q1
    lower_bound=q1-1.5*iqr
    upper_bound=q2+1.5*iqr
    print("feature-min/max_value\n",x[feature].min(),x[feature].max())
    x[feature]=x[feature].where((x[feature]>=lower_bound )& (x[feature]<=upper_bound))
    x[feature]=x[feature].fillna(x[feature].mean())
    # print("outliers_removed_feature",x[feature].min(),x[feature].max())

# TRAIN-TEST-SPLIT:
# =========================================================
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

knn=KNeighborsClassifier()

param_grid={"n_neighbors":list(range(5,20)),
            "weights":["uniform"],
            "metric":["euclidean","manhattan"]}


# MODEL_BUILDING:
# ======================================================
random_search=RandomizedSearchCV(estimator=knn,param_distributions=param_grid,scoring="accuracy",n_jobs=-1,cv=5,verbose=2,random_state=42)
random_search.fit(x_train,y_train)

# print(random_search.best_params_)
best_model=random_search.best_estimator_

# MODEL_PREDICATION:
# ==========================================================
y_pred=best_model.predict(x_test)

# OVERFITTING AND UNDERFITTING:
# ===========================================================
training_accuracy=accuracy_score(y_train,best_model.predict(x_train))
print("training_accuracy",training_accuracy)
testing_accuracy=accuracy_score(y_test,y_pred)
print("testing_accuracy",testing_accuracy)

# MODEL_SAVE:
# =============================================================
import  joblib

save_path = r"C:\Users\sivan\Desktop\ML_DATASET\KNN-CLASSIFICATION\KNN_CLASSIFICATION_SAVED_MODEL(WINE_QUALITY_CLASSIFICATION).pkl"

joblib.dump(best_model, save_path)
print("MODEL_HAS_SAVED")