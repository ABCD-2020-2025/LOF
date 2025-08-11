import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import LocalOutlierFactor
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("D:/MCA 2nd sem/Python LAB/internal/forestfires.csv")
print("Original Data:")
print(data.head())

# Encode month and day (categorical → numeric)
le = LabelEncoder()
data['month'] = le.fit_transform(data['month'])
data['day'] = le.fit_transform(data['day'])

# Select numeric features for LOF (exclude target 'area')
X = data.drop(columns=['area'])

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply LOF
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)  # 5% expected outliers
y_pred = lof.fit_predict(X_scaled)  # -1 = outlier, 1 = inlier

# Add LOF results to dataset
data['LOF_Label'] = y_pred

# Show outliers
print("\nDetected Outliers:")
print(data[data['LOF_Label'] == -1].head())

# Visualize Outliers (Temp vs Area)
plt.figure(figsize=(8, 5))
plt.scatter(data['temp'], data['area'], c=data['LOF_Label'], cmap='coolwarm', s=50)
plt.xlabel('Temperature')
plt.ylabel('Area Burned')
plt.title('Outlier Detection using LOF (Forest Fires)')
plt.show()
