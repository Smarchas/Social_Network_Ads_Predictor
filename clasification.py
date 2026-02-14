import numpy as np
import pandas as pd
import pickle

from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression




# =====================
# Load Datasheet
# ====================

df=pd.read_csv("Social_Network_Ads.csv")


df.drop(columns=["User ID"],inplace=True) #drop column



# =====================
# Target and Features
# ====================
X=df.drop(columns=['Purchased'])
y=df['Purchased']

# =====================
# Column Split
# ====================
numerical_features=X.select_dtypes(include=np.number).columns
categorical_features=['Gender']

# =====================
# PreProcessing
# ====================
num_transform=Pipeline(
    steps=[
    ('Fixing_data',SimpleImputer(strategy='median')),
    ('Scale',StandardScaler())
])


cat_transform=Pipeline(
    steps=[
    ('Fixing_data',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore'))
])

preprocessor=ColumnTransformer(
    transformers=[
        ('num',num_transform,numerical_features),
        ('cat',cat_transform,categorical_features)
    ]
)

# =====================
# Train-Test Split
# ====================
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

# =====================
# Random Forest Clasification
# ====================
rf_model=RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
# =====================
# Full pipeline
# ====================
rf_pipeline=Pipeline(steps=[
    ('preprocessor',preprocessor),
    ("model",rf_model)

])
rf_pipeline.fit(X_train,y_train)
y_pred=rf_pipeline.predict(X_test)


# =====================
# Saving
# ====================
with open('Ads_rf_pipeline.pkl','wb') as f:
    pickle.dump(rf_pipeline,f)

print("✅ Random Forest pipeline saved as Ads_rf_pipeline.pkl")