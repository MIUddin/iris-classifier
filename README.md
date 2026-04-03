# Iris Classifier — Decision Tree

A clean, reproducible machine learning project demonstrating a Decision Tree classifier on the Iris dataset.

## Overview

This project trains a Decision Tree classifier on the classic Iris dataset using scikit‑learn.
It includes:
- a Jupyter notebook (`notebooks/iris_model.ipynb`)
- a reproducible training script (src/train.py)
- a basic test (tests/test_train.py)
- saved model outputs (outputs/)
- a clean project structure suitable for GitHub Classroom

## Quick Start

```bash
git clone https://github.com/<username>/<repo>.git
cd AI_Project
python -m venv mvmv
mvmv\Scripts\activate.bat
pip install -r requirements.txt
python src/train.py
```

## Project Structure

```
AI_Project/
├── notebooks/
│   └── iris_model.ipynb
├── src/
│   └── train.py
├── tests/
│   └── test_train.py
├── outputs/
│   └── model.pkl (created after running train.py)
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Requirements

- Python 3.10+
- scikit-learn
- numpy
- pandas
- pytest

## Installation

Create and activate your virtual environment:

```bash
python -m venv mvmv
mvmv\Scripts\activate.bat
```

### Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Notebook

Launch Jupyter Notebook:
```bash
jupyter notebook
```
Open:
notebooks/iris_model.ipynb
Run all cells to train and evaluate the model.

## Running the Training Script

From the project root:

```bash
python src/train.py
```

This will:
- load the Iris dataset
- train a Decision Tree model
- save the trained model into outputs/model.pkl

## Outputs

The training script generates:
```bash
outputs/
└── model.pkl — the trained Decision Tree model
```

## Running Tests

Run pytest:
```bash
pytest
```
This executes tests/test_train.py.

## Results

The Decision Tree classifier achieves approximately 100% accuracy on the test set.
The confusion matrix shows strong performance across all three Iris species.

## License

This project is licensed under the MIT License.