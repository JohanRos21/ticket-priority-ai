import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pickle
import torch
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Carpeta donde se guardó el modelo Transformer entrenado
MODEL_DIR = "models/transformer"

# Debe ser igual al MAX_LEN usado en train_transformer.py
MAX_LEN = 96


def load_artifacts():
    """
    Carga:
    - tokenizer entrenado/guardado
    - modelo Transformer fine-tuned
    - label_encoder para convertir índices a etiquetas reales
    """

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    label_encoder_path = os.path.join(MODEL_DIR, "label_encoder.pkl")

    with open(label_encoder_path, "rb") as file:
        label_encoder = pickle.load(file)

    return tokenizer, model, label_encoder


def predict_priority(text, tokenizer, model, label_encoder, device):
    """
    Recibe un texto de ticket y devuelve:
    - etiqueta predicha
    - probabilidades por clase
    """

    # Convierte el texto en input_ids y attention_mask
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    )

    # Envía los tensores al dispositivo CPU/GPU
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Desactiva cálculo de gradientes porque solo estamos prediciendo
    with torch.no_grad():
        outputs = model(**inputs)

    # Salida cruda del modelo antes de Softmax
    logits = outputs.logits[0]

    # Convierte logits en probabilidades
    probabilities = F.softmax(logits, dim=0)

    # Obtiene el índice de la clase con mayor probabilidad
    predicted_index = torch.argmax(probabilities).item()

    # Convierte índice numérico a etiqueta real: baja, media o alta
    predicted_label = label_encoder.inverse_transform([predicted_index])[0]

    return predicted_label, probabilities.cpu().numpy()


def main():
    print("Cargando modelo Transformer...")

    tokenizer, model, label_encoder = load_artifacts()

    # Usa GPU si PyTorch la detecta; si no, usa CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    classes = label_encoder.classes_

    print("Clasificador de prioridad de tickets - Transformer")
    print(f"Dispositivo usado: {device}")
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
            tokenizer,
            model,
            label_encoder,
            device
        )

        print("\nResultado:")
        print(f"Prioridad predicha: {predicted_label}")

        print("\nProbabilidades:")
        for label, probability in zip(classes, probabilities):
            print(f"{label}: {probability:.4f}")

        print("-" * 40)


if __name__ == "__main__":
    main()