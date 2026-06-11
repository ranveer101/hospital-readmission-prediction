from pathlib import Path
import pickle

import pandas as pd

from src.preprocessing import FEATURE_DEFAULTS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


def load_artifacts(model_dir=DEFAULT_MODEL_DIR):
    model_dir = Path(model_dir)

    with open(model_dir / "scaler.pkl", "rb") as file:
        scaler = pickle.load(file)
    with open(model_dir / "pca_95.pkl", "rb") as file:
        pca = pickle.load(file)
    with open(model_dir / "hospital_readmission_model.pkl", "rb") as file:
        model = pickle.load(file)

    validate_artifacts(scaler, pca, model)
    return scaler, pca, model


def load_label_encoders(model_dir=DEFAULT_MODEL_DIR):
    model_dir = Path(model_dir)

    with open(model_dir / "label_encoders.pkl", "rb") as file:
        return pickle.load(file)


def validate_artifacts(scaler, pca, model):
    feature_columns = get_feature_columns(scaler)
    scaler_features = len(feature_columns)
    pca_input_features = getattr(pca, "n_features_in_", None)
    model_input_features = getattr(model, "n_features_in_", None)
    pca_components = getattr(pca, "n_components_", None)

    if pca_input_features != scaler_features:
        raise ValueError(
            f"PCA expects {pca_input_features} features, but scaler has {scaler_features}."
        )

    if model_input_features != pca_components:
        raise ValueError(
            f"Model expects {model_input_features} features, but PCA outputs {pca_components}."
        )

    if not hasattr(model, "predict_proba"):
        raise ValueError("Model must support predict_proba for probability output.")


def get_feature_columns(scaler):
    feature_columns = getattr(scaler, "feature_names_in_", None)
    if feature_columns is None:
        raise ValueError("Scaler does not contain feature_names_in_.")
    return list(feature_columns)


def build_feature_frame(values, feature_columns):
    row = {column: FEATURE_DEFAULTS.get(column, 0) for column in feature_columns}
    unknown_columns = sorted(set(values) - set(feature_columns))

    if unknown_columns:
        raise ValueError(f"Unknown feature columns: {', '.join(unknown_columns)}")

    row.update(values)
    return pd.DataFrame([row], columns=feature_columns)


def encode_with_label_encoder(value, encoder, fallback):
    text_value = str(value).strip()
    if text_value in encoder.classes_:
        return int(encoder.transform([text_value])[0])
    return fallback


def predict_readmission(input_data, scaler, pca, model):
    feature_columns = get_feature_columns(scaler)

    if isinstance(input_data, pd.DataFrame):
        input_df = input_data.reindex(columns=feature_columns)
    elif isinstance(input_data, dict):
        input_df = build_feature_frame(input_data, feature_columns)
    else:
        values = list(input_data)
        if len(values) != len(feature_columns):
            raise ValueError(
                f"Expected {len(feature_columns)} feature values, received {len(values)}."
            )
        input_df = pd.DataFrame([values], columns=feature_columns)

    if input_df.isna().any().any():
        missing = input_df.columns[input_df.isna().any()].tolist()
        raise ValueError(f"Missing feature values for: {', '.join(missing)}")

    scaled = scaler.transform(input_df)
    pca_features = pca.transform(scaled)
    probability = float(model.predict_proba(pca_features)[0, 1])
    prediction = int(probability >= 0.5)
    return prediction, probability
