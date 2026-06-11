# Hospital Readmission Prediction

Streamlit dashboard for estimating 30-day hospital readmission risk from saved
machine learning artifacts.

## Project Structure

- `app.py` - Streamlit user interface.
- `src/predictor.py` - artifact loading, validation, feature-frame creation, and prediction.
- `src/preprocessing.py` - encoding maps and default feature values.
- `src/utils.py` - small reusable helpers.
- `models/` - saved scaler, PCA, classifier, and label encoders.
- `data/` - source dataset.
- `notebooks/` - analysis and training notebooks.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run app.py
```

## Validation

The prediction code validates that:

- the scaler contains named training features,
- PCA expects the same number of features as the scaler,
- the classifier expects the number of PCA components,
- the classifier supports probability output.
