
from pathlib import Path
import json
import re
import unicodedata

import matplotlib
matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "Pokemon.csv"
CARDS_PATH = BASE_DIR / "data" / "pokemon-cards.csv"

MODEL_PATH = BASE_DIR / "pokemon_model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"
PLOT_PATH = BASE_DIR / "confusion_matrix.png"
UNMATCHED_PATH = BASE_DIR / "unmatched_cards.csv"

BASE_FEATURES = [
    "HP",
    "Attack",
    "Defense",
    "Sp. Atk",
    "Sp. Def",
    "Speed",
    "Generation",
]

CARD_FEATURES = [
    "Card_Count",
    "Average_Card_HP",
    "Maximum_Card_HP",
    "Set_Count",
    "Basic_Card_Count",
    "Stage_1_Card_Count",
    "Stage_2_Card_Count",
    "Has_TCG_Cards",
]

EXTENDED_FEATURES = BASE_FEATURES + CARD_FEATURES
TARGET = "Legendary"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_SPLITS = 5
CV_REPEATS = 3


def normalize_name(name):
    name = unicodedata.normalize("NFKD", str(name))
    name = name.replace("♀", " female ")
    name = name.replace("♂", " male ")
    name = name.lower()

    return re.sub(r"[^a-z0-9]+", "", name)


def match_card_to_pokemon(card_name, pokemon_names):
    name = str(card_name).strip()

    # Do not assign cards featuring multiple Pokémon.
    if re.search(r"[&/]|\band\b", name, flags=re.IGNORECASE):
        return None

    normalized = normalize_name(name)

    # Remove common TCG card suffixes.
    suffixes = (
        "vmax",
        "vstar",
        "lvx",
        "break",
        "ex",
        "gx",
        "v",
    )

    changed = True

    while changed:
        changed = False

        for suffix in suffixes:
            if normalized.endswith(suffix) and len(normalized) > len(suffix):
                normalized = normalized[:-len(suffix)]
                changed = True
                break

    # Handle Mega Evolution names.
    if normalized.startswith("mega"):
        normalized = normalized[4:]

        if normalized.endswith("x") or normalized.endswith("y"):
            normalized = normalized[:-1]

    matches = [
        pokemon
        for pokemon, normalized_pokemon in pokemon_names.items()
        if normalized.endswith(normalized_pokemon)
    ]

    if not matches:
        return None

    # Prefer the longest matching Pokémon name.
    return max(
        matches,
        key=lambda pokemon: len(pokemon_names[pokemon]),
    )


def build_card_features(pokemon_df):
    cards = pd.read_csv(CARDS_PATH)

    required = ["name", "hp", "set_name", "caption"]
    missing = [column for column in required if column not in cards.columns]

    if missing:
        raise ValueError(f"Missing columns in pokemon-cards.csv: {missing}")

    pokemon_names = {
        name: normalize_name(name)
        for name in pokemon_df["Name"].dropna().unique()
    }

    cards["Pokemon"] = cards["name"].apply(
        lambda name: match_card_to_pokemon(name, pokemon_names)
    )

    unmatched = cards[cards["Pokemon"].isna()].copy()
    matched = cards.dropna(subset=["Pokemon"]).copy()

    # Save unmatched cards for further inspection.
    unmatched.to_csv(UNMATCHED_PATH, index=False)

    matched["hp"] = pd.to_numeric(
        matched["hp"].astype(str).str.extract(r"(\d+)", expand=False),
        errors="coerce",
    )

    captions = matched["caption"].fillna("").str.lower()

    matched["Basic_Card_Count"] = captions.str.contains(
        r"\bbasic\b",
        regex=True,
    ).astype(int)

    matched["Stage_1_Card_Count"] = captions.str.contains(
        r"\bstage\s*1\b",
        regex=True,
    ).astype(int)

    matched["Stage_2_Card_Count"] = captions.str.contains(
        r"\bstage\s*2\b",
        regex=True,
    ).astype(int)

    features = matched.groupby("Pokemon").agg(
        Card_Count=("name", "count"),
        Average_Card_HP=("hp", "mean"),
        Maximum_Card_HP=("hp", "max"),
        Set_Count=("set_name", "nunique"),
        Basic_Card_Count=("Basic_Card_Count", "sum"),
        Stage_1_Card_Count=("Stage_1_Card_Count", "sum"),
        Stage_2_Card_Count=("Stage_2_Card_Count", "sum"),
    )

    features["Has_TCG_Cards"] = 1

    print("\nCard matching:")
    print(f"Cards loaded: {len(cards)}")
    print(f"Matched cards: {len(matched)}")
    print(f"Pokémon matched: {len(features)}")
    print(f"Unmatched cards: {len(unmatched)}")
    print(f"Unmatched report: {UNMATCHED_PATH}")

    return features.reset_index()


def create_model():
    return RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
    )


def find_best_threshold(X_train, y_train):
    cv = StratifiedKFold(
        n_splits=CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_probabilities = pd.Series(
        index=y_train.index,
        dtype=float,
    )

    for train_indices, validation_indices in cv.split(X_train, y_train):
        X_fold_train = X_train.iloc[train_indices]
        X_fold_validation = X_train.iloc[validation_indices]

        y_fold_train = y_train.iloc[train_indices]

        model = create_model()
        model.fit(X_fold_train, y_fold_train)

        oof_probabilities.iloc[validation_indices] = (
            model.predict_proba(X_fold_validation)[:, 1]
        )

    thresholds = [i / 100 for i in range(10, 81)]

    results = []

    for threshold in thresholds:
        predictions = oof_probabilities >= threshold

        precision = precision_score(
            y_train,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_train,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_train,
            predictions,
            zero_division=0,
        )

        results.append({
            "threshold": threshold,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        })

    # Maximize F1; use precision to break ties.
    best = max(
        results,
        key=lambda result: (
            result["f1"],
            result["precision"],
            result["threshold"],
        ),
    )

    print("\nThreshold tuning (training data only):")
    print(
        f"{'Threshold':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
    )

    for result in results:
        if (
            result["threshold"] in (0.2, 0.3, 0.4, 0.5, 0.6)
            or result is best
        ):
            print(
                f"{result['threshold']:<12.2f}"
                f"{result['precision']:<12.3f}"
                f"{result['recall']:<12.3f}"
                f"{result['f1']:<12.3f}"
            )

    print(f"\nSelected threshold: {best['threshold']:.2f}")
    print(f"OOF precision: {best['precision']:.3f}")
    print(f"OOF recall: {best['recall']:.3f}")
    print(f"OOF F1: {best['f1']:.3f}")

    return best["threshold"], results


def evaluate_feature_sets(df):
    y = df[TARGET].astype(bool)

    feature_sets = {
        "baseline": BASE_FEATURES,
        "extended": EXTENDED_FEATURES,
    }

    cv = RepeatedStratifiedKFold(
        n_splits=CV_SPLITS,
        n_repeats=CV_REPEATS,
        random_state=RANDOM_STATE,
    )

    results = {}

    for name, features in feature_sets.items():
        scores = {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": [],
            "pr_auc": [],
        }

        X = df[features]

        for train_indices, test_indices in cv.split(X, y):
            X_train = X.iloc[train_indices]
            X_test = X.iloc[test_indices]

            y_train = y.iloc[train_indices]
            y_test = y.iloc[test_indices]

            model = create_model()
            model.fit(X_train, y_train)

            probabilities = model.predict_proba(X_test)[:, 1]
            predictions = probabilities >= 0.5

            scores["accuracy"].append(
                accuracy_score(y_test, predictions)
            )

            scores["precision"].append(
                precision_score(
                    y_test,
                    predictions,
                    zero_division=0,
                )
            )

            scores["recall"].append(
                recall_score(
                    y_test,
                    predictions,
                    zero_division=0,
                )
            )

            scores["f1"].append(
                f1_score(
                    y_test,
                    predictions,
                    zero_division=0,
                )
            )

            scores["pr_auc"].append(
                average_precision_score(y_test, probabilities)
            )

        results[name] = {}

        for metric, values in scores.items():
            results[name][metric] = {
                "mean": float(pd.Series(values).mean()),
                "std": float(pd.Series(values).std()),
            }

    return results


def print_cv_results(results):
    print("\nCross-validation results:")
    print(f"Folds: {CV_SPLITS}")
    print(f"Repeats: {CV_REPEATS}")
    print(f"Total evaluations per feature set: {CV_SPLITS * CV_REPEATS}")

    metrics = ["accuracy", "precision", "recall", "f1", "pr_auc"]

    print(
        f"\n{'Metric':<12}"
        f"{'Baseline':<22}"
        f"{'Extended':<22}"
    )

    for metric in metrics:
        baseline = results["baseline"][metric]
        extended = results["extended"][metric]

        baseline_text = (
            f"{baseline['mean']:.3f} +/- {baseline['std']:.3f}"
        )

        extended_text = (
            f"{extended['mean']:.3f} +/- {extended['std']:.3f}"
        )

        print(
            f"{metric:<12}"
            f"{baseline_text:<22}"
            f"{extended_text:<22}"
        )


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Cannot find {DATA_PATH}")

    if not CARDS_PATH.exists():
        raise FileNotFoundError(f"Cannot find {CARDS_PATH}")

    df = pd.read_csv(DATA_PATH)

    required = ["Name"] + BASE_FEATURES + [TARGET]
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing columns in Pokemon.csv: {missing}")

    df = df[required].copy()

    for column in BASE_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    target_values = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
    }

    y = df[TARGET].astype(str).str.strip().str.lower().map(target_values)

    if y.isna().any():
        invalid = df.loc[y.isna(), TARGET].unique().tolist()
        raise ValueError(f"Unexpected target values: {invalid}")

    df[TARGET] = y

    card_features = build_card_features(df)

    df = df.merge(
        card_features,
        left_on="Name",
        right_on="Pokemon",
        how="left",
    )

    df["Has_TCG_Cards"] = df["Has_TCG_Cards"].fillna(0)

    for column in CARD_FEATURES:
        if column != "Has_TCG_Cards":
            df[column] = df[column].fillna(0)

    df = df.dropna(subset=BASE_FEATURES + [TARGET]).reset_index(drop=True)

    y = df[TARGET].astype(bool)

    if y.nunique() != 2 or y.value_counts().min() < CV_SPLITS:
        raise ValueError(
            f"Need at least {CV_SPLITS} examples of each class "
            "for stratified cross-validation."
        )

    print(f"\nRows used: {len(df)}")
    print(f"Legendary Pokémon: {int(y.sum())}")
    print(f"Non-legendary Pokémon: {int((~y).sum())}")

    # Compare original and extended feature sets.
    cv_results = evaluate_feature_sets(df)
    print_cv_results(cv_results)

    # Keep a separate holdout test set for the final extended model.
    X = df[EXTENDED_FEATURES]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    best_threshold, threshold_results = find_best_threshold(
        X_train,
        y_train,
    )

    # Train the final model.
    model = create_model()
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = probabilities >= best_threshold

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        labels=[False, True],
        target_names=["Not legendary", "Legendary"],
        output_dict=True,
        zero_division=0,
    )

    print("\nFinal extended model (holdout test):")
    print(f"Accuracy: {accuracy:.3f}")
    print(f"PR AUC: {average_precision_score(y_test, probabilities):.3f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[False, True],
            target_names=["Not legendary", "Legendary"],
            zero_division=0,
        )
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=[False, True],
        display_labels=["Not legendary", "Legendary"],
    )

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()

    importance = {
        feature: float(value)
        for feature, value in sorted(
            zip(EXTENDED_FEATURES, model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    joblib.dump(
        {
            "model": model,
            "features": EXTENDED_FEATURES,
            "threshold": best_threshold,
        },
        MODEL_PATH,
    )

    metrics = {
        "cross_validation": cv_results,
        "final_model": {
            "accuracy": float(accuracy),
            "pr_auc": float(average_precision_score(y_test, probabilities)),
            "threshold": float(best_threshold),
            "threshold_tuning": threshold_results,
            "classification_report": report,
            "legendary_metrics": report["Legendary"],
            "feature_importance": importance,
            "training_rows": len(X_train),
            "test_rows": len(X_test),
        },
        "dataset": {
            "rows_used": len(df),
            "legendary_count": int(y.sum()),
            "non_legendary_count": int((~y).sum()),
        },
        "settings": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv_splits": CV_SPLITS,
            "cv_repeats": CV_REPEATS,
        },
    }

    METRICS_PATH.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8",
    )

    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved confusion matrix: {PLOT_PATH}")

    print("\nExtended model feature importance:")
    for feature, value in importance.items():
        print(f"{feature}: {value:.3f}")


if __name__ == "__main__":
    main()
