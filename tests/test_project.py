
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def test_preprocessing():
    data = pd.DataFrame({
        "contract": ["monthly", "yearly", "monthly"],
        "charges": [50, 80, 60]
    })

    processed = pd.get_dummies(data)

    assert processed.shape[0] == 3
    assert processed.select_dtypes(include="object").empty


def test_model_training():
    X = [[10, 50], [20, 60], [30, 70], [40, 80]]
    y = [0, 0, 1, 1]

    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == 4
    assert accuracy_score(y, predictions) >= 0.5
