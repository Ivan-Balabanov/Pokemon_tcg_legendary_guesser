from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA_PATH = Path("data/Pokemon.csv")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cannot find {DATA_PATH}. Put Pokemon.csv inside the data folder."
        )

    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("\nColumns:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nLegendary class counts:")
    print(df["Legendary"].value_counts())
    print("\nAverage stats by legendary status:")
    stat_columns = ["HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]
    print(df.groupby("Legendary")[stat_columns].mean().round(1))

    df["Legendary"].value_counts().sort_index().plot(
        kind="bar",
        rot=0,
        xlabel="Legendary",
        ylabel="Number of Pokémon",
        title="Pokémon: legendary vs. non-legendary",
    )
    plt.tight_layout()
    plt.savefig("legendary_distribution.png", dpi=150)
    plt.close()

    df.groupby("Legendary")[stat_columns].mean().T.plot(
        kind="bar",
        title="Average base stats by legendary status",
        ylabel="Average stat",
    )
    plt.tight_layout()
    plt.savefig("average_stats.png", dpi=150)
    plt.close()

    print("\nSaved legendary_distribution.png and average_stats.png")


if __name__ == "__main__":
    main()
