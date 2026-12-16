import pytest
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from train import load_data, train_model

@pytest.fixture(scope="module")
def split():

    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def test_shape():
    X, y = load_data()
    assert X.shape == (10000, 5)

def test_no_missing():
    X, y = load_data()
    assert X.isnull().sum().sum() == 0 and y.isnull().sum() == 0

def test_predictions(split):
    X_tr, X_te, y_tr, y_te = split
    p = train_model(X_tr, y_tr).predict(X_te)
    assert len(p) == len(X_te)
    assert set(p) <= {0, 1}

def test_f1(split):
    X_tr, X_te, y_tr, y_te = split
    p = train_model(X_tr, y_tr).predict(X_te)
    assert f1_score(y_te, p) >= 0.70