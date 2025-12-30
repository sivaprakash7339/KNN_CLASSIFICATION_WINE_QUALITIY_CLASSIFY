import pandas as pd
import numpy as np
import joblib

save_path = r"C:\Users\sivan\Desktop\ML_DATASET\KNN-CLASSIFICATION\KNN_CLASSIFICATION_SAVED_MODEL(WINE_QUALITY_CLASSIFICATION).pkl"

model = joblib.load(save_path)

user_input = input("ENTER  ==>fixed acidity,volatile acidity,citric acid,residual sugar,chlorides,free sulfur dioxide,'total sulfur dioxide,density,pH,sulphate,alcohol\n")

# CONVERT_TO_STRING_TO_FLOAT:
# ====================================================
user_input = list(map(float, user_input.split(",")))

# CONVERT_TO_ARRAY:
# =====================================================
user_input = np.array(user_input)

# 1 DIA_TO_2DIA:
# =======================================================
user_input =np.array(user_input).reshape(1,-1)

prediction_out = model.predict(user_input)

print(f"WINE_QUALTIY_OUT_OF ==> {prediction_out[0]}/10")
