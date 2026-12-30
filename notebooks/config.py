from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]

art = root / "artifacts"
art.mkdir(exist_ok=True)

numeric = (
    ["LIMIT_BAL", "AGE"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)

categorical = ["SEX", "EDUCATION", "MARRIAGE"]

ordinal = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

target = "default payment next month"


def load_data():

    train = pd.read_pickle(art / "train.pkl")
    test = pd.read_pickle(art / "test.pkl")

    X = train.drop(columns=target)
    y = train[target].to_numpy()

    return train, test, X, y