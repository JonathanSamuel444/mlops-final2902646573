import json, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

FEATURES = ["air_temp_k","process_temp_k","rotational_speed_rpm","torque_nm","tool_wear_min"]
BEST_PARAMS = dict(n_estimators=50, max_depth=10, random_state=42)

def load_data():
    df = pd.read_csv("data/ai4i2020.csv").rename(columns={
        "Air temperature [K]":"air_temp_k",
        "Process temperature [K]":"process_temp_k",
        "Rotational speed [rpm]":"rotational_speed_rpm",
        "Torque [Nm]":"torque_nm",
        "Tool wear [min]":"tool_wear_min"})
    return df[FEATURES], df["Machine failure"]

def train_model(X_train, y_train):
    return RandomForestClassifier(**BEST_PARAMS).fit(X_train, y_train)

if __name__ == "__main__":
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = train_model(X_tr, y_tr)
    p = model.predict(X_te)
    joblib.dump(model, "model.joblib")
    with open("metrics.json", "w") as f:
        json.dump({"accuracy": accuracy_score(y_te, p), "f1": f1_score(y_te, p)}, f)