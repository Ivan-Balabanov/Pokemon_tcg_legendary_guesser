# Pokémon ML project

This project uses `data/Pokemon.csv` to train a Random Forest classifier that predicts
whether a Pokémon is Legendary from its six base stats and generation.

## Setup

```bash
py -m pip install -r requirements.txt
```

## 1. Inspect and visualize the dataset

```bash
py analysis.py
```

This prints dataset information and creates two PNG charts.

## 2. Train and evaluate the model

```bash
py train.py
```

The script creates:

- `pokemon_model.joblib` — saved trained model
- `metrics.json` — accuracy, classification report, and feature importance
- `confusion_matrix.png` — test-set confusion matrix

## 3. Make a prediction

Run this after training:

```bash
py predict.py --hp 45 --attack 49 --defense 49 --sp-atk 65 --sp-def 65 --speed 45 --generation 1
```

Replace the example values with the stats of the Pokémon you want to test.

## Dataset notes

The included `Pokemon.csv` has 800 rows and 13 columns. It contains 735 non-legendary
and 65 legendary records. `Type 2` has missing values for some Pokémon, but it is not
used by this model.

The model deliberately does not use `Total`, because it is calculated from the six
base stats already supplied as inputs. It also does not use the Pokémon name or type.

The dataset is imbalanced: legendary Pokémon are a minority. The training script uses
class weighting and reports precision and recall in addition to accuracy. The reported
test score is only an estimate from one train/test split; it is not proof that the
model generalizes to every generation or Pokémon form.
