# ==============================
# 🌸 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

sns.set_style("whitegrid")

# ==============================
# 🌼 2. LOAD DATASET
# ==============================
iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target

print("🌸 First 5 rows of dataset:")
print(df.head())

# ==============================
# 🌺 3. DATA INFO
# ==============================
print("\n📊 Dataset Info:")
print(df.info())

print("\n📊 Missing Values:")
print(df.isnull().sum())

# ==============================
# 🌈 4. DATA VISUALIZATION (EDA)
# ==============================

# 🌸 Pairplot
sns.pairplot(df, hue='species', palette='husl')
plt.suptitle("🌸 Iris Pairplot Visualization", y=1.02)
plt.show()

# 🌼 Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("🌺 Iris Feature Correlation Heatmap")
plt.show()

# 🌷 Scatter Plot
plt.figure(figsize=(8,5))
sns.scatterplot(x=df['sepal length (cm)'],
                y=df['petal length (cm)'],
                hue=df['species'],
                palette="deep")
plt.title("🌼 Sepal Length vs Petal Length")
plt.show()

# ==============================
# 🤖 5. MACHINE LEARNING MODEL
# ==============================

# Features & Target
X = df.drop('species', axis=1)
y = df['species']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# ==============================
# 🎯 6. ACCURACY CHECK
# ==============================
accuracy = accuracy_score(y_test, y_pred)

print("\n🌸 Model Accuracy:", accuracy)
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# ==============================
# 📊 7. CONFUSION MATRIX
# ==============================
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred),
            annot=True,
            fmt='d',
            cmap="Blues")

plt.title("🌼 Confusion Matrix - Iris Classification")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==============================
# 🌟 8. SAMPLE PREDICTION
# ==============================

sample = np.array([[5.1, 3.5, 1.4, 0.2]])
prediction = model.predict(sample)

print("\n🔮 Sample Prediction:", iris.target_names[prediction][0])

# ==============================
# 🎉 END
# ==============================
print("\n✅ Iris Classification Completed Successfully!")