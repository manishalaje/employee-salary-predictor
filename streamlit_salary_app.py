# streamlit_salary_app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import time

# Page configuration
st.set_page_config(page_title="Employee Income Classification", page_icon="💼", layout="wide")

# Custom CSS styling
st.markdown("""
    <style>
        .main { background-color: #1f2937; color: white; padding: 20px; }
        .stButton > button { background-color: #10b981; color: white; font-weight: bold; }
        .stSidebar { background-color: #111827; color: white; }
        .css-1d391kg, .css-1v0mbdj, .css-ffhzg2 { color: white !important; }
    </style>
""", unsafe_allow_html=True)

# Title and intro
st.title("💼 Employee Income Classification")
st.markdown("""
    Welcome to the **Employee Income Classification** app! 🎯

    This tool classifies whether recorded annual income is **at or below $50K** or **above $50K**, using features such as age, education, and occupation.
""")

# Upload custom dataset
st.sidebar.title("📁 Upload Your Dataset")
uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Custom dataset loaded!")
else:
    df = pd.read_csv("adult 3.csv")
    st.info("ℹ️ Using default dataset: adult 3.csv")

# Preprocess dataset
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
feature_names = X.columns.tolist()

# Train-Test Split
xtrain, xtest, ytrain, ytest = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# Train Multiple Models
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Neural Network (MLP)": MLPClassifier(solver='adam', hidden_layer_sizes=(5, 2), random_state=2, max_iter=2000)
}

model_scores = {}
prediction_history = []

for name, model in models.items():
    model.fit(xtrain, ytrain)
    preds = model.predict(xtest)
    model_scores[name] = accuracy_score(ytest, preds)

# Sidebar for input
st.sidebar.title("🔍 Enter Employee Details")

def user_input():
    user_data = {}
    for col in feature_names:
        if col in label_encoders:
            options = list(label_encoders[col].classes_)
            user_data[col] = st.sidebar.selectbox(f"{col}", options)
        else:
            minimum = float(df[col].min())
            maximum = float(df[col].max())
            default = float(df[col].mean())
            user_data[col] = st.sidebar.slider(
                f"{col}", minimum, maximum, default
            )
    return pd.DataFrame([user_data])

input_df = user_input()

# Encode and scale user input
for col in input_df.columns:
    if col in label_encoders:
        le = label_encoders[col]
        known_classes = le.classes_
        input_df[col] = input_df[col].apply(lambda x: x if x in known_classes else known_classes[0])
        input_df[col] = le.transform(input_df[col])

input_scaled = scaler.transform(input_df)

# Prediction section
st.markdown("---")
st.subheader("🎯 Prediction Output")

selected_model_name = st.selectbox("Choose a model for prediction:", list(models.keys()))
selected_model = models[selected_model_name]

if st.button("🧠 Predict Salary Range"):
    with st.spinner('Running prediction model...'):
        time.sleep(1.5)
        prediction = selected_model.predict(input_scaled)[0]
        label = label_encoders["income"].inverse_transform([prediction])[0]
        st.success(f"✅ Predicted income class using **{selected_model_name}**: **{label}**")
        input_df['Prediction'] = label
        input_df['Model Used'] = selected_model_name
        prediction_history.append(input_df)

# Model Accuracy Comparison
with st.expander("📈 Compare Model Accuracies"):
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots()
        sns.barplot(x=list(model_scores.keys()), y=list(model_scores.values()), palette="Set2", ax=ax)
        ax.set_ylabel("Accuracy")
        ax.set_title("Model Accuracy Comparison")
        st.pyplot(fig)

    with col2:
        fig3, ax3 = plt.subplots()
        rf_model = models["Random Forest"]
        importances = rf_model.feature_importances_
        feat_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
        feat_df.sort_values(by="Importance", ascending=False, inplace=True)
        sns.barplot(data=feat_df.head(10), x="Importance", y="Feature", palette="magma", ax=ax3)
        ax3.set_title("🔍 Top 10 Feature Importances (RF)")
        st.pyplot(fig3)

# Show Prediction History
if prediction_history:
    with st.expander("📄 Prediction History"):
        st.dataframe(pd.concat(prediction_history, ignore_index=True))

# Optional: Show charts of salary distribution
with st.expander("📊 Employee Salary Distribution Charts"):
    col1, col2 = st.columns(2)
    with col1:
        fig1, ax1 = plt.subplots()
        sns.countplot(data=df, x="income", palette="viridis", ax=ax1)
        ax1.set_title("Income Distribution Count")
        ax1.set_xlabel("Salary Category")
        ax1.set_ylabel("Number of Employees")
        st.pyplot(fig1)

    with col2:
        pie_data = df['income'].value_counts()
        fig2, ax2 = plt.subplots()
        ax2.pie(pie_data, labels=[label_encoders["income"].inverse_transform([lbl])[0] for lbl in pie_data.index], autopct='%1.1f%%', colors=sns.color_palette("Set2"))
        ax2.set_title("Income Distribution Pie Chart")
        st.pyplot(fig2)

# Footer
st.markdown("---")
st.markdown("""
    Built with ❤️ using Streamlit, Scikit-learn, and your dataset.

    © 2025 Manish A M, Acharya Institute of Technology
""")
