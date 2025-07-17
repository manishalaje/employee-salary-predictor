import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os

df = pd.read_csv("adult 3.csv")
df = df.replace('?', pd.NA).dropna()

label_encoders = {}
for col in df.select_dtypes(include='object'):
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

X = df.drop("income", axis=1)
y = df["income"]

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

xtrain, xtest, ytrain, ytest = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

models = {
    'Logistic Regression': LogisticRegression(),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Neural Network (MLP)': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(xtrain, ytrain)
    predictions = model.predict(xtest)
    acc = accuracy_score(ytest, predictions)
    report = classification_report(ytest, predictions, output_dict=True)
    results[name] = {
        'model': model,
        'accuracy': acc,
        'report': report,
        'conf_matrix': confusion_matrix(ytest, predictions)
    }

model_names = list(results.keys())
accuracies = [results[m]['accuracy'] for m in model_names]

plt.figure(figsize=(10, 6))
sns.barplot(x=model_names, y=accuracies, palette="viridis")
plt.title("Employee Salary Predictor - Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0.7, 1.0)
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

print("\nClassification Reports for All Models:")
for name, res in results.items():
    print(f"\nModel: {name}")
    print(f"Accuracy: {res['accuracy']:.4f}")
    print(classification_report(ytest, res['model'].predict(xtest)))
