
import argparse

import joblib
import pandas as pd

MODEL_PATH = "pokemon_model.joblib"


def main():
    parser = argparse.ArgumentParser(
        description="Predict whether a Pokémon is legendary."
    )
    parser.add_argument("--hp", type=float, required=True)
    parser.add_argument("--attack", type=float, required=True)
    parser.add_argument("--defense", type=float, required=True)
    parser.add_argument("--sp-atk", type=float, required=True)
    parser.add_argument("--sp-def", type=float, required=True)
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--generation", type=int, required=True)

    # Optional TCG features
    parser.add_argument("--card-count", type=int, default=0)
    parser.add_argument("--average-card-hp", type=float, default=0)
    parser.add_argument("--maximum-card-hp", type=float, default=0)
    parser.add_argument("--set-count", type=int, default=0)
    parser.add_argument("--basic-card-count", type=int, default=0)
    parser.add_argument("--stage-1-card-count", type=int, default=0)
    parser.add_argument("--stage-2-card-count", type=int, default=0)
    parser.add_argument("--has-tcg-cards", type=int, choices=[0, 1], default=0)

    args = parser.parse_args()

    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    features = saved["features"]
    threshold = saved["threshold"]

    pokemon = pd.DataFrame([{
        "HP": args.hp,
        "Attack": args.attack,
        "Defense": args.defense,
        "Sp. Atk": args.sp_atk,
        "Sp. Def": args.sp_def,
        "Speed": args.speed,
        "Generation": args.generation,
        "Card_Count": args.card_count,
        "Average_Card_HP": args.average_card_hp,
        "Maximum_Card_HP": args.maximum_card_hp,
        "Set_Count": args.set_count,
        "Basic_Card_Count": args.basic_card_count,
        "Stage_1_Card_Count": args.stage_1_card_count,
        "Stage_2_Card_Count": args.stage_2_card_count,
        "Has_TCG_Cards": args.has_tcg_cards,
    }])

    probability = model.predict_proba(pokemon[features])[:, 1][0]
    prediction = probability >= threshold

    print(f"Legendary probability: {probability:.3f}")
    print(f"Classification threshold: {threshold:.2f}")
    print(f"Prediction: {'Legendary' if prediction else 'Not legendary'}")


if __name__ == "__main__":
    main()
