import os

# Reduce mensajes informativos de TensorFlow si aparece en el entorno.
# No afecta al entrenamiento con PyTorch/Transformers.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import pickle
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)


# Ruta del dataset CSV
DATA_PATH = "data/tickets_dataset.csv"

# Carpeta donde se guardará el modelo Transformer entrenado
MODEL_DIR = "models/transformer"

# Carpeta temporal para checkpoints si se necesitaran
CHECKPOINT_DIR = "models/transformer/checkpoints"

# Modelo base preentrenado.
# DistilBERT multilingüe sirve para texto en español y es más ligero que BERT completo.
MODEL_NAME = "distilbert-base-multilingual-cased"

# Longitud máxima de tokens por ticket.
# Si el texto es más largo, se recorta.
# Si es más corto, se rellena con padding.
MAX_LEN = 96

# Cantidad de veces que el modelo verá el dataset completo
EPOCHS = 3

# Cantidad de ejemplos procesados por lote
BATCH_SIZE = 8

# Tasa de aprendizaje para ajustar pesos durante fine-tuning
LEARNING_RATE = 2e-5


class TicketDataset(torch.utils.data.Dataset):
    """
    Clase personalizada para que Hugging Face Trainer pueda leer
    nuestros textos tokenizados y sus etiquetas.

    Cada elemento del dataset devuelve:
    - input_ids
    - attention_mask
    - labels
    """

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        # Obtiene los input_ids y attention_mask del ejemplo idx
        item = {
            key: torch.tensor(value[idx])
            for key, value in self.encodings.items()
        }

        # Agrega la etiqueta real del ejemplo
        item["labels"] = torch.tensor(self.labels[idx])

        return item

    def __len__(self):
        return len(self.labels)


def compute_metrics(eval_pred):
    """
    Función que calcula métricas después de evaluar el modelo.

    eval_pred contiene:
    - logits: salidas crudas del modelo antes de Softmax
    - labels: etiquetas reales
    """

    logits, labels = eval_pred

    # Convierte los logits en la clase con mayor puntaje.
    # Ejemplo:
    # logits = [0.2, 0.8, 2.5]
    # argmax = 2
    predictions = np.argmax(logits, axis=1)

    # Accuracy: porcentaje de aciertos
    accuracy = accuracy_score(labels, predictions)

    # F1 weighted: métrica útil cuando hay varias clases
    f1 = f1_score(labels, predictions, average="weighted", zero_division=0)

    return {
        "accuracy": accuracy,
        "f1_weighted": f1
    }


def main():
    # Crea carpetas necesarias si no existen
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print("Cargando dataset...")

    # Lee el archivo CSV
    df = pd.read_csv(DATA_PATH)

    # Verifica que el CSV tenga las columnas correctas
    if "text" not in df.columns or "priority" not in df.columns:
        raise ValueError("El dataset debe tener las columnas: text, priority")

    # Elimina filas vacías en text o priority
    df = df.dropna(subset=["text", "priority"])

    # Separa textos y etiquetas
    texts = df["text"].astype(str).tolist()
    labels = df["priority"].astype(str).tolist()

    print("Distribución de clases:")
    print(df["priority"].value_counts())

    # Convierte etiquetas de texto a números
    # Ejemplo:
    # alta  -> 0
    # baja  -> 1
    # media -> 2
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    # Obtiene las clases detectadas
    classes = label_encoder.classes_.tolist()
    num_classes = len(classes)

    # Diccionarios para que el modelo sepa qué número corresponde a qué clase
    id2label = {i: label for i, label in enumerate(classes)}
    label2id = {label: i for i, label in enumerate(classes)}

    print("Clases detectadas:")
    print(classes)

    # Divide dataset en entrenamiento y prueba
    # 80% entrenamiento, 20% prueba
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        encoded_labels,
        test_size=0.2,
        random_state=42,
        stratify=encoded_labels
    )

    print(f"Ejemplos de entrenamiento: {len(X_train)}")
    print(f"Ejemplos de prueba: {len(X_test)}")

    print("Cargando tokenizer Transformer...")

    # Carga el tokenizer del modelo preentrenado
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Convierte textos de entrenamiento a input_ids y attention_mask
    train_encodings = tokenizer(
        X_train,
        truncation=True,
        padding=True,
        max_length=MAX_LEN
    )

    # Convierte textos de prueba a input_ids y attention_mask
    test_encodings = tokenizer(
        X_test,
        truncation=True,
        padding=True,
        max_length=MAX_LEN
    )

    # Crea datasets compatibles con PyTorch y Hugging Face Trainer
    train_dataset = TicketDataset(train_encodings, y_train)
    test_dataset = TicketDataset(test_encodings, y_test)

    print("Cargando modelo Transformer...")

    # Carga DistilBERT preentrenado con una cabeza de clasificación.
    # num_labels=3 porque tenemos baja, media y alta.
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id
    )

    # Configuración del entrenamiento
    training_args = TrainingArguments(
        output_dir=CHECKPOINT_DIR,

        # Número de épocas
        num_train_epochs=EPOCHS,

        # Batch size para entrenamiento y evaluación
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,

        # Learning rate para fine-tuning
        learning_rate=LEARNING_RATE,

        # Regularización para evitar sobreajuste
        weight_decay=0.01,

        # Cada cuántos pasos muestra logs
        logging_steps=10,

        # No guarda checkpoints intermedios para no llenar carpetas
        save_strategy="no",

        # Evita integración con herramientas externas como WandB
        report_to="none"
    )

    # Trainer se encarga de:
    # - entrenar
    # - evaluar
    # - calcular métricas
    # - manejar batches
    # - aplicar backpropagation
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics
    )

    print("Entrenando modelo Transformer...")

    # Inicia fine-tuning del modelo
    trainer.train()

    print("Evaluando modelo Transformer...")

    # Evalúa usando X_test / y_test
    metrics = trainer.evaluate()

    print("Resultados:")
    print(metrics)

    print("Guardando modelo Transformer...")

    # Guarda modelo entrenado
    trainer.save_model(MODEL_DIR)

    # Guarda tokenizer para usarlo luego en predicción
    tokenizer.save_pretrained(MODEL_DIR)

    # Guarda label_encoder para convertir números a etiquetas reales
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as file:
        pickle.dump(label_encoder, file)

    # Guarda mapeo de etiquetas en JSON
    label_mapping = {
        "classes": classes,
        "id2label": {str(k): v for k, v in id2label.items()},
        "label2id": label2id
    }

    with open(os.path.join(MODEL_DIR, "label_mapping.json"), "w", encoding="utf-8") as file:
        json.dump(label_mapping, file, indent=4, ensure_ascii=False)

    # Guarda métricas finales del entrenamiento
    report = {
        "model": "Transformer",
        "base_model": MODEL_NAME,
        "accuracy": float(metrics.get("eval_accuracy", 0)),
        "f1_weighted": float(metrics.get("eval_f1_weighted", 0)),
        "loss": float(metrics.get("eval_loss", 0)),
        "classes": classes,
        "max_len": MAX_LEN,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE
    }

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("Modelo Transformer guardado correctamente en models/transformer")


if __name__ == "__main__":
    main()