from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]


def test_income_dataset_and_training_pipeline():
    data = pd.read_csv(ROOT / "adult 3.csv")
    assert {"age", "workclass", "education", "occupation", "hours-per-week", "income"} <= set(data.columns)

    clean = data.replace("?", pd.NA).dropna().sample(n=1200, random_state=42)
    assert set(clean["income"].unique()) == {"<=50K", ">50K"}

    encoded = clean.copy()
    encoders = {}
    for column in encoded.select_dtypes(include="object"):
        encoder = LabelEncoder()
        encoded[column] = encoder.fit_transform(encoded[column].astype(str))
        encoders[column] = encoder

    features = encoded.drop(columns=["income"])
    target = encoded["income"]
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)
    x_train, x_test, y_train, y_test = train_test_split(
        features_scaled, target, test_size=0.25, random_state=42, stratify=target
    )

    model = RandomForestClassifier(n_estimators=20, random_state=42)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    assert len(predictions) == len(y_test)
