import os
from src.train import train_model


def test_train_model():
    model, accuracy = train_model()

    # Check model exists
    assert model is not None

    # Check accuracy is a float
    assert isinstance(accuracy, float)

    # Check model file saved
    assert os.path.exists("outputs/model.pkl")