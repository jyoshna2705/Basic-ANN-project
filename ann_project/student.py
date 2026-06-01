import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load Dataset
data = pd.read_csv("student_performance.csv")

# Features
X = data[['StudyHours', 'Attendance', 'Assignments']]

# Target
y = data['Score']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ANN Model
model = Sequential()

model.add(Dense(16,
                activation='relu',
                input_shape=(3,)))

model.add(Dense(8,
                activation='relu'))

model.add(Dense(1,
                activation='linear'))

# Compile Model
model.compile(
    optimizer='adam',
    loss='mean_squared_error',
    metrics=['mae']
)

# Train Model
model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=2,
    verbose=1
)

# Evaluate Model
loss, mae = model.evaluate(X_test, y_test)

print("\nTest MAE:", mae)

# Prediction
new_student = np.array([[8, 90, 80]])

new_student = scaler.transform(new_student)

predicted_score = model.predict(new_student)

print("\nPredicted Score:", predicted_score[0][0])