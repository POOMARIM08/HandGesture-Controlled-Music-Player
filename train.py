import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import pickle

data_path = "gesture_data"
all_data = []
labels = []

for file in os.listdir(data_path):
    if file.endswith(".csv"):
        df = pd.read_csv(os.path.join(data_path, file), header=None)  
        values = df.values
        all_data.extend(values[:, :-1])  
        labels.extend(values[:, -1])    

X = np.array(all_data)
y = np.array(labels)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Save model
with open("gesture_knn_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved as 'gesture_knn_model.pkl'")

