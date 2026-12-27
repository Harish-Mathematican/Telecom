import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from churn import evaluate, load_data


def test_data_is_the_expected_set():
    data = load_data()
    assert len(data) == 7043
    assert round((data["Churn"] == "Yes").mean(), 3) == 0.265


def test_models_beat_guessing_but_are_not_perfect():
    scores = evaluate()["ROC AUC"].drop("Always say 'stays'")
    # A score near 1.0 would mean that the answer leaked into the inputs.
    assert scores.between(0.80, 0.90).all()
