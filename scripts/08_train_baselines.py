from pathlib import Path
import ast
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.multioutput import MultiOutputClassifier

from sklearn.metrics import (
    accuracy_score,
    hamming_loss,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(
    r"C:\Users\VANDANA\OneDrive\Desktop\Files 2027\paper\biocode"
)

FEATURE_DIR = (
    BASE_DIR
    / "processed_data"
    / "features"
)

SCORE_DIR = (
    BASE_DIR
    / "processed_data"
    / "functional_scores"
)

RESULT_DIR = (
    BASE_DIR
    / "results"
    / "baselines"
)

MODEL_DIR = (
    BASE_DIR
    / "models"
    / "baselines"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. SETTINGS
# ============================================================

SEED = 42

THERAPY_CLASSES = [
    "Auditory Rehabilitation",
    "Behavioral Therapy",
    "Cognitive Stimulation Therapy",
    "Daily Living Skills Training",
    "Neurological Rehabilitation",
    "Physiotherapy",
    "Sensory Integration Therapy",
    "Speech Therapy",
    "Visual Rehabilitation",
]

NUM_CLASSES = len(
    THERAPY_CLASSES
)


# ============================================================
# 3. LOAD 771-D FEATURES
# ============================================================

print("=" * 70)
print("LOADING 771-D FEATURES")
print("=" * 70)


X_train = np.load(
    FEATURE_DIR
    / "train_features_771.npy"
).astype(np.float32)


X_val = np.load(
    FEATURE_DIR
    / "validation_features_771.npy"
).astype(np.float32)


X_test = np.load(
    FEATURE_DIR
    / "test_features_771.npy"
).astype(np.float32)


print(
    "Train:",
    X_train.shape
)

print(
    "Validation:",
    X_val.shape
)

print(
    "Test:",
    X_test.shape
)


# ============================================================
# 4. LOAD LABEL DATA
# ============================================================

train_df = pd.read_csv(
    SCORE_DIR
    / "train_functional_scores.csv"
)

val_df = pd.read_csv(
    SCORE_DIR
    / "validation_functional_scores.csv"
)

test_df = pd.read_csv(
    SCORE_DIR
    / "test_functional_scores.csv"
)


# ============================================================
# 5. PARSE MULTI-LABEL TARGET
# ============================================================

def parse_therapy_plan(value):

    if isinstance(
        value,
        list
    ):
        return value

    if pd.isna(
        value
    ):
        return []

    text = str(
        value
    ).strip()

    try:

        result = json.loads(
            text
        )

    except Exception:

        result = ast.literal_eval(
            text
        )

    if isinstance(
        result,
        str
    ):
        return [result]

    return list(
        result
    )


class_to_index = {
    therapy: index
    for index, therapy
    in enumerate(
        THERAPY_CLASSES
    )
}


def create_label_matrix(df):

    y = np.zeros(
        (
            len(df),
            NUM_CLASSES
        ),
        dtype=np.int32
    )

    for row_index, value in enumerate(
        df["therapy_plan"]
    ):

        therapies = parse_therapy_plan(
            value
        )

        for therapy in therapies:

            therapy = str(
                therapy
            ).strip()

            if therapy in class_to_index:

                y[
                    row_index,
                    class_to_index[
                        therapy
                    ]
                ] = 1

    return y


y_train = create_label_matrix(
    train_df
)

y_val = create_label_matrix(
    val_df
)

y_test = create_label_matrix(
    test_df
)


print("\nLabel shapes:")

print(
    "Train:",
    y_train.shape
)

print(
    "Validation:",
    y_val.shape
)

print(
    "Test:",
    y_test.shape
)


# ============================================================
# 6. THRESHOLD SELECTION
#
# Validation only.
# Test labels are NEVER used here.
# ============================================================

CANDIDATE_THRESHOLDS = np.arange(
    0.05,
    0.96,
    0.01
)


def tune_thresholds(
    y_true,
    probabilities
):

    thresholds = np.zeros(
        NUM_CLASSES,
        dtype=np.float32
    )

    validation_f1 = np.zeros(
        NUM_CLASSES,
        dtype=np.float32
    )

    for class_index in range(
        NUM_CLASSES
    ):

        best_threshold = 0.50
        best_f1 = -1.0

        true_class = y_true[
            :,
            class_index
        ]

        probability_class = probabilities[
            :,
            class_index
        ]

        for threshold in CANDIDATE_THRESHOLDS:

            prediction = (
                probability_class
                >= threshold
            ).astype(
                np.int32
            )

            score = f1_score(
                true_class,
                prediction,
                zero_division=0
            )

            if score > best_f1:

                best_f1 = score

                best_threshold = float(
                    threshold
                )

        thresholds[
            class_index
        ] = best_threshold

        validation_f1[
            class_index
        ] = best_f1

    return (
        thresholds,
        validation_f1
    )


# ============================================================
# 7. METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    thresholds
):

    predictions = (
        probabilities
        >= thresholds.reshape(
            1,
            -1
        )
    ).astype(
        np.int32
    )


    exact_match = accuracy_score(
        y_true,
        predictions
    )


    hamming = hamming_loss(
        y_true,
        predictions
    )


    micro_precision = precision_score(
        y_true,
        predictions,
        average="micro",
        zero_division=0
    )


    micro_recall = recall_score(
        y_true,
        predictions,
        average="micro",
        zero_division=0
    )


    micro_f1 = f1_score(
        y_true,
        predictions,
        average="micro",
        zero_division=0
    )


    macro_f1 = f1_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0
    )


    # --------------------------------------------------------
    # AUC
    # --------------------------------------------------------

    valid_indices = []

    for i in range(
        NUM_CLASSES
    ):

        if len(
            np.unique(
                y_true[:, i]
            )
        ) == 2:

            valid_indices.append(
                i
            )


    macro_roc_auc = roc_auc_score(
        y_true[
            :,
            valid_indices
        ],
        probabilities[
            :,
            valid_indices
        ],
        average="macro"
    )


    macro_pr_auc = average_precision_score(
        y_true[
            :,
            valid_indices
        ],
        probabilities[
            :,
            valid_indices
        ],
        average="macro"
    )


    # --------------------------------------------------------
    # MCC
    # --------------------------------------------------------

    mcc_values = []

    for i in range(
        NUM_CLASSES
    ):

        if len(
            np.unique(
                y_true[:, i]
            )
        ) < 2:

            continue

        mcc_values.append(
            matthews_corrcoef(
                y_true[:, i],
                predictions[:, i]
            )
        )


    mean_mcc = np.mean(
        mcc_values
    )


    return {
        "Exact_Match":
            exact_match,

        "Hamming_Loss":
            hamming,

        "Micro_Precision":
            micro_precision,

        "Micro_Recall":
            micro_recall,

        "Micro_F1":
            micro_f1,

        "Macro_F1":
            macro_f1,

        "Macro_ROC_AUC":
            macro_roc_auc,

        "Macro_PR_AUC":
            macro_pr_auc,

        "Mean_MCC":
            mean_mcc,
    }


# ============================================================
# 8. PROBABILITY EXTRACTION
# ============================================================

def get_probabilities(
    model,
    X
):

    probability_list = []

    for estimator in model.estimators_:

        proba = estimator.predict_proba(
            X
        )

        # Normal binary classifier
        if proba.shape[1] == 2:

            probability_list.append(
                proba[:, 1]
            )

        else:

            # Safety for a single-class estimator
            classes = estimator.classes_

            if 1 in classes:

                positive_index = list(
                    classes
                ).index(
                    1
                )

                probability_list.append(
                    proba[
                        :,
                        positive_index
                    ]
                )

            else:

                probability_list.append(
                    np.zeros(
                        len(X)
                    )
                )


    return np.column_stack(
        probability_list
    )


# ============================================================
# 9. MODELS
# ============================================================

models = {}


# ------------------------------------------------------------
# Logistic Regression
# ------------------------------------------------------------

models[
    "Logistic Regression"
] = MultiOutputClassifier(

    LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear",
        random_state=SEED
    ),

    n_jobs=-1
)


# ------------------------------------------------------------
# Random Forest
# ------------------------------------------------------------

models[
    "Random Forest"
] = MultiOutputClassifier(

    RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1
    ),

    n_jobs=1
)


# ------------------------------------------------------------
# MLP
# ------------------------------------------------------------

models[
    "MLP"
] = MultiOutputClassifier(

    MLPClassifier(
        hidden_layer_sizes=(
            128,
            64
        ),

        activation="relu",

        solver="adam",

        alpha=0.0005,

        learning_rate_init=0.001,

        max_iter=300,

        early_stopping=True,

        validation_fraction=0.15,

        n_iter_no_change=20,

        random_state=SEED
    ),

    n_jobs=-1
)


# ============================================================
# 10. TRAIN AND EVALUATE
# ============================================================

all_results = []

threshold_records = []


for model_name, model in models.items():

    print("\n")
    print("=" * 70)

    print(
        "TRAINING:",
        model_name
    )

    print("=" * 70)


    # --------------------------------------------------------
    # FIT USING TRAIN ONLY
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train
    )


    print(
        "Training completed."
    )


    # --------------------------------------------------------
    # VALIDATION PROBABILITIES
    # --------------------------------------------------------

    val_prob = get_probabilities(
        model,
        X_val
    )


    print(
        "Validation probability shape:",
        val_prob.shape
    )


    # --------------------------------------------------------
    # VALIDATION THRESHOLD TUNING
    # --------------------------------------------------------

    thresholds, val_class_f1 = tune_thresholds(
        y_val,
        val_prob
    )


    print(
        "\nValidation thresholds:"
    )


    for (
        therapy,
        threshold,
        class_f1
    ) in zip(
        THERAPY_CLASSES,
        thresholds,
        val_class_f1
    ):

        print(
            f"{therapy:35s} "
            f"Threshold={threshold:.2f} "
            f"F1={class_f1:.4f}"
        )


        threshold_records.append(
            {
                "model":
                    model_name,

                "therapy_category":
                    therapy,

                "threshold":
                    float(
                        threshold
                    ),

                "validation_f1":
                    float(
                        class_f1
                    )
            }
        )


    # --------------------------------------------------------
    # TEST PROBABILITIES
    #
    # Thresholds are now frozen.
    # --------------------------------------------------------

    test_prob = get_probabilities(
        model,
        X_test
    )


    # --------------------------------------------------------
    # TEST METRICS
    # --------------------------------------------------------

    metrics = calculate_metrics(
        y_test,
        test_prob,
        thresholds
    )


    result = {
        "Model":
            model_name,

        **metrics
    }


    all_results.append(
        result
    )


    print(
        "\nFROZEN TEST RESULTS"
    )

    print(
        f"Exact Match     : "
        f"{metrics['Exact_Match'] * 100:.2f}%"
    )

    print(
        f"Hamming Loss    : "
        f"{metrics['Hamming_Loss']:.4f}"
    )

    print(
        f"Micro Precision : "
        f"{metrics['Micro_Precision'] * 100:.2f}%"
    )

    print(
        f"Micro Recall    : "
        f"{metrics['Micro_Recall'] * 100:.2f}%"
    )

    print(
        f"Micro F1        : "
        f"{metrics['Micro_F1'] * 100:.2f}%"
    )

    print(
        f"Macro F1        : "
        f"{metrics['Macro_F1'] * 100:.2f}%"
    )

    print(
        f"Macro ROC-AUC   : "
        f"{metrics['Macro_ROC_AUC'] * 100:.2f}%"
    )

    print(
        f"Macro PR-AUC    : "
        f"{metrics['Macro_PR_AUC'] * 100:.2f}%"
    )

    print(
        f"Mean MCC        : "
        f"{metrics['Mean_MCC'] * 100:.2f}%"
    )


    # --------------------------------------------------------
    # SAVE PROBABILITIES
    # --------------------------------------------------------

    safe_name = (
        model_name
        .lower()
        .replace(
            " ",
            "_"
        )
    )


    np.save(
        RESULT_DIR
        / f"{safe_name}_test_probabilities.npy",
        test_prob
    )


    np.save(
        RESULT_DIR
        / f"{safe_name}_thresholds.npy",
        thresholds
    )


# ============================================================
# 11. ADD EXISTING GAT RESULT
# ============================================================

gat_result = {
    "Model":
        "GAT",

    "Exact_Match":
        0.1110,

    "Hamming_Loss":
        0.2075,

    "Micro_Precision":
        0.5910,

    "Micro_Recall":
        0.7865,

    "Micro_F1":
        0.6749,

    "Macro_F1":
        0.4009,

    "Macro_ROC_AUC":
        0.7035,

    "Macro_PR_AUC":
        0.4170,

    "Mean_MCC":
        0.1869,
}

all_results.append(
    gat_result
)


# ============================================================
# 12. SAVE COMPARISON
# ============================================================

results_df = pd.DataFrame(
    all_results
)


results_df.to_csv(
    RESULT_DIR
    / "baseline_vs_gat_results.csv",
    index=False
)


threshold_df = pd.DataFrame(
    threshold_records
)


threshold_df.to_csv(
    RESULT_DIR
    / "baseline_validation_thresholds.csv",
    index=False
)


# ============================================================
# 13. DISPLAY FINAL COMPARISON
# ============================================================

print("\n")
print("=" * 100)
print("FINAL BASELINE VS GAT COMPARISON")
print("=" * 100)


display_df = (
    results_df.copy()
)


percentage_columns = [
    "Exact_Match",
    "Micro_Precision",
    "Micro_Recall",
    "Micro_F1",
    "Macro_F1",
    "Macro_ROC_AUC",
    "Macro_PR_AUC",
    "Mean_MCC",
]


for column in percentage_columns:

    display_df[
        column
    ] = (
        display_df[
            column
        ]
        * 100
    ).round(
        2
    )


display_df[
    "Hamming_Loss"
] = (
    display_df[
        "Hamming_Loss"
    ]
    .round(
        4
    )
)


print(
    display_df.to_string(
        index=False
    )
)


print(
    "\nResults saved:"
)

print(
    RESULT_DIR
    / "baseline_vs_gat_results.csv"
)

print(
    "\nBaseline experiment completed."
)