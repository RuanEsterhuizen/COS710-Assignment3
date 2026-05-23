import pandas as pd
import numpy as np

def process_csv(input_path, output_path):
    df = pd.read_csv(
        input_path,
        usecols=["utc_timestamp", "Electricity_load"],
        parse_dates=["utc_timestamp"],
        dayfirst=True
    )

    df = df.sort_values("utc_timestamp")

    df.to_csv(output_path, index=False)

    print(f"Processed file saved to: {output_path}")

def split_dataset(input_csv, train_csv="train.csv", test_csv="test.csv", split_ratio=0.8):
    df = pd.read_csv(input_csv)

    split_index = int(len(df) * split_ratio)

    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]

    train_df.to_csv("../data/"+train_csv, index=False)
    test_df.to_csv("../data/"+test_csv, index=False)

    print(f"Train dataset size: {len(train_df)}")
    print(f"Test dataset size: {len(test_df)}")


def create_gp_dataset(csv_file, m):
    df = pd.read_csv(csv_file)
    series = df["Electricity_load"].values

    X, y = [], []

    for i in range(m, len(series)):
        X.append(series[i-m:i])
        y.append(series[i])

    return np.array(X), np.array(y)

def print_dataset(X, y, max_rows=10):
    print("Dataset Preview")

    for i in range(min(len(X), max_rows)):
        inputs = ", ".join([f"{v:.3f}" for v in X[i]])
        print(f"[{inputs}] -> {y[i]:.3f}")

    print(f"\nSamples count: {len(X)}")