import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pickle
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences


MODEL_DIR = "models/bilstm"
MAX_LEN = 60


def load_artifacts():
    model_path = os.path.join(MODEL_DIR, "bilstm_model.keras")
    tokenizer_path = os.path.join(MODEL_DIR, "tokenizer.pkl")
    label_encoder_path = os.path.join(MODEL_DIR, "label_encoder.pkl")

    model = tf.keras.models.load_model(model_path)

    with open(tokenizer_path, "rb") as file:
        tokenizer = pickle.load(file)

    with open(label_encoder_path, "rb") as file:
        label_encoder = pickle.load(file)

    return model, tokenizer, label_encoder


def predict_priority(text, model, tokenizer, label_encoder):
    sequence = tokenizer.texts_to_sequences([text])

    padded_sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    probabilities = model.predict(padded_sequence, verbose=0)[0]

    predicted_index = np.argmax(probabilities)
    predicted_label = label_encoder.inverse_transform([predicted_index])[0]

    return predicted_label, probabilities


def main():
    print("Cargando modelo BiLSTM...")
    model, tokenizer, label_encoder = load_artifacts()
    classes = label_encoder.classes_

    print("Clasificador de prioridad de tickets - BiLSTM")
    print("Escribe un ticket para predecir su prioridad.")
    print("Escribe 'salir' para terminar.\n")

    while True:
        text = input("Ticket: ").strip()

        if text.lower() == "salir":
            break

        if not text:
            print("Debes escribir un ticket.\n")
            continue

        predicted_label, probabilities = predict_priority(
            text,
            model,
            tokenizer,
            label_encoder
        )

        print("\nResultado:")
        print(f"Prioridad predicha: {predicted_label}")

        print("\nProbabilidades:")
        for label, probability in zip(classes, probabilities):
            print(f"{label}: {probability:.4f}")

        print("-" * 40)


if __name__ == "__main__":
    main()