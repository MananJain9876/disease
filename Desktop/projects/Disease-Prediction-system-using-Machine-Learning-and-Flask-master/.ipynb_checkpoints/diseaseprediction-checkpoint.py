import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder

# Load dataset
data = pd.read_csv(os.path.join("templates", "Training.csv"))
df = pd.DataFrame(data)

# Convert categorical variables to numerical
label_encoders = {}
for col in df.columns:
    if df[col].dtype == 'object':
        label_encoders[col] = LabelEncoder()
        df[col] = label_encoders[col].fit_transform(df[col])

features = df.columns[:-1]
X = df[features]
y = df['MetabolicSyndrome']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)

def predict_metabolic_syndrome(user_input):
    for col, encoder in label_encoders.items():
        if col in user_input and user_input[col] in encoder.classes_:
            user_input[col] = encoder.transform([user_input[col]])[0]
        elif col in user_input:
            user_input[col] = 0  # Default value for unseen category
    
    user_data = [user_input.get(f, 0) for f in features]
    user_data = np.array(user_data).reshape(1, -1)
    return dt.predict(user_data)[0]
