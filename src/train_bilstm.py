import os
import json
import pickle
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


DATA_PATH = "data/tickets_dataset.csv"
MODEL_DIR = "models/bilstm"

MAX_WORDS = 5000
MAX_LEN = 60
EMBEDDING_DIM = 64
EPOCHS = 15
BATCH_SIZE = 8


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Cargando dataset...")
    df = pd.read_csv(DATA_PATH)

    if "text" not in df.columns or "priority" not in df.columns:
        raise ValueError("El dataset debe tener las columnas: text, priority")

    df = df.dropna(subset=["text", "priority"])

    texts = df["text"].astype(str).values
    labels = df["priority"].astype(str).values

    print("Distribución de clases:")
    print(df["priority"].value_counts())

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    num_classes = len(label_encoder.classes_)

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)

    sequences = tokenizer.texts_to_sequences(texts)

    padded_sequences = pad_sequences(
        sequences,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        padded_sequences,
        encoded_labels,
        test_size=0.2,
        random_state=42,
        stratify=encoded_labels
    )

    model = Sequential([
        Embedding(
            input_dim=MAX_WORDS,
            output_dim=EMBEDDING_DIM,
            input_length=MAX_LEN
        ),
        Bidirectional(LSTM(64, return_sequences=False)),
        Dropout(0.4),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )

    print("Entrenando modelo BiLSTM...")

    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

    probabilities = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    f1_weighted = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print(f"Accuracy de prueba: {accuracy:.4f}")
    print(f"F1 weighted: {f1_weighted:.4f}")
    print(f"Loss de prueba: {loss:.4f}")

    print("\nReporte por clase:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        zero_division=0
    ))

    print("Matriz de confusión:")
    print(confusion_matrix(y_test, y_pred))

    model.save(os.path.join(MODEL_DIR, "bilstm_model.keras"))

    with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "wb") as file:
        pickle.dump(tokenizer, file)

    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as file:
        pickle.dump(label_encoder, file)

    metrics = {
        "model": "BiLSTM",
        "accuracy": float(accuracy),
        "f1_weighted": float(f1_weighted),
        "loss": float(loss),
        "classes": label_encoder.classes_.tolist(),
        "max_words": MAX_WORDS,
        "max_len": MAX_LEN,
        "embedding_dim": EMBEDDING_DIM,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE
    }

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    print("Modelo BiLSTM guardado correctamente en models/bilstm")


if __name__ == "__main__":
    main()