
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from .data_preprocessing import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    BINARY_FEATURES
)


def build_model():
    """Build the Fisher LDA classification pipeline."""

    # Fit scaling and category encoding on training data so held-out rows cannot affect either step.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            ),
            (
                "binary",
                "passthrough",
                BINARY_FEATURES
            )
        ],
        remainder="drop"
    )

    # Fisher Linear Discriminant Analysis
    lda = LinearDiscriminantAnalysis(
        solver="svd"
    )

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("lda", lda)
    ])

    return model


def train_model(model, X_train, y_train):
    """Fit preprocessing and LDA on the training set only."""

    print("\nTraining Fisher LDA model...")

    model.fit(X_train, y_train)

    lda = model.named_steps["lda"]

    print("Model training completed.")
    print(f"Classes: {lda.classes_}")
    print(f"Class priors: {lda.priors_}")

    return model


def predict_model(model, X):
    """Generate predicted labels and congestion probabilities."""

    predictions = model.predict(X)

    lda = model.named_steps["lda"]

    positive_index = list(
        lda.classes_
    ).index(1)

    probabilities = model.predict_proba(
        X
    )[:, positive_index]

    return predictions, probabilities


def get_lda_projection(model, X):
    """Project observations onto the Fisher discriminant axis."""

    transformed_features = model.named_steps[
        "preprocessing"
    ].transform(X)

    projection = model.named_steps[
        "lda"
    ].transform(transformed_features)

    return projection.ravel()


def save_model(model, results_dir):
    """Save the complete fitted pipeline."""

    model_path = results_dir / "fisher_lda_model.joblib"

    joblib.dump(model, model_path)

    print(f"Model saved: {model_path}")


def export_coefficients(model, results_dir):
    """Export the coefficients of the LDA decision function."""

    preprocessor = model.named_steps["preprocessing"]
    lda = model.named_steps["lda"]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    coefficients = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": lda.coef_[0]
    })

    coefficients["Absolute Coefficient"] = (
        coefficients["Coefficient"].abs()
    )

    coefficients = coefficients.sort_values(
        "Absolute Coefficient",
        ascending=False
    )

    coefficients.to_csv(
        results_dir / "lda_coefficients.csv",
        index=False
    )

    parameters = pd.DataFrame({
        "Class": lda.classes_,
        "Prior Probability": lda.priors_
    })

    parameters.to_csv(
        results_dir / "lda_class_priors.csv",
        index=False
    )

    pd.DataFrame({
        "Intercept": lda.intercept_
    }).to_csv(
        results_dir / "lda_intercept.csv",
        index=False
    )

    return coefficients
