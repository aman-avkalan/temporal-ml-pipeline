import warnings
from urllib3.exceptions import NotOpenSSLWarning
warnings.filterwarnings("ignore", category=NotOpenSSLWarning)

from temporalio import activity
from dataclasses import dataclass
import pandas as pd
import requests
from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle


# ---------- Data Contracts (VERY IMPORTANT) ----------

@dataclass
class SplitOutput:
    X_train: dict
    X_test: dict
    y_train: list
    y_test: list


@dataclass
class TrainInput:
    X_train: dict
    y_train: list


@dataclass
class EvalInput:
    model_bytes: bytes
    X_test: dict
    y_test: list


# ---------- Activities ----------

@activity.defn
async def download_dataset(url: str) -> str:
    activity.logger.info("Downloading dataset...")
    resp = requests.get(url)
    resp.raise_for_status()
    return resp.text


@activity.defn
async def preprocess_and_split(csv_data: str, test_size: float = 0.2) -> SplitOutput:
    activity.logger.info("Preprocessing and splitting data...")

    df = pd.read_csv(StringIO(csv_data))

    # Robust label detection
    if "target" in df.columns:
        label_col = "target"
    elif "Outcome" in df.columns:
        label_col = "Outcome"
    else:
        raise ValueError(f"No label column found. Columns: {df.columns.tolist()}")

    X = df.drop(label_col, axis=1)
    y = df[label_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    return SplitOutput(
        X_train=X_train.to_dict(),
        X_test=X_test.to_dict(),
        y_train=y_train.tolist(),
        y_test=y_test.tolist(),
    )


@activity.defn
async def train_model(data: TrainInput) -> bytes:
    activity.logger.info("Training model...")

    model = LogisticRegression(max_iter=200)
    model.fit(pd.DataFrame(data.X_train), data.y_train)

    return pickle.dumps(model)


@activity.defn
async def evaluate_model(data: EvalInput) -> float:
    activity.logger.info("Evaluating model...")

    model = pickle.loads(data.model_bytes)
    preds = model.predict(pd.DataFrame(data.X_test))

    return accuracy_score(data.y_test, preds)
