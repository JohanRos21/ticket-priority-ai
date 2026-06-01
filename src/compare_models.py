import os
import json


BILSTM_METRICS_PATH = "models/bilstm/metrics.json"
TRANSFORMER_METRICS_PATH = "models/transformer/metrics.json"

REPORTS_DIR = "reports"
JSON_REPORT_PATH = os.path.join(REPORTS_DIR, "model_comparison.json")
MD_REPORT_PATH = os.path.join(REPORTS_DIR, "model_comparison.md")


def load_metrics(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"No se encontró el archivo: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def format_percent(value):
    if value is None:
        return "N/A"

    return f"{value * 100:.2f}%"


def format_decimal(value):
    if value is None:
        return "N/A"

    return f"{value:.4f}"


def get_metric(metrics, key):
    return metrics.get(key, None)


def build_model_summary(metrics):
    return {
        "model": get_metric(metrics, "model"),
        "base_model": get_metric(metrics, "base_model"),
        "accuracy": get_metric(metrics, "accuracy"),
        "f1_weighted": get_metric(metrics, "f1_weighted"),
        "loss": get_metric(metrics, "loss"),
        "epochs": get_metric(metrics, "epochs"),
        "batch_size": get_metric(metrics, "batch_size"),
        "classes": get_metric(metrics, "classes")
    }


def choose_best_model(bilstm, transformer):
    bilstm_accuracy = bilstm.get("accuracy", 0)
    transformer_accuracy = transformer.get("accuracy", 0)

    bilstm_f1 = bilstm.get("f1_weighted", 0)
    transformer_f1 = transformer.get("f1_weighted", 0)

    bilstm_loss = bilstm.get("loss", float("inf"))
    transformer_loss = transformer.get("loss", float("inf"))

    if transformer_accuracy > bilstm_accuracy:
        winner = transformer["model"]
        reason = "Mayor accuracy"
    elif bilstm_accuracy > transformer_accuracy:
        winner = bilstm["model"]
        reason = "Mayor accuracy"
    else:
        if transformer_f1 > bilstm_f1:
            winner = transformer["model"]
            reason = "Mismo accuracy, mejor F1 weighted"
        elif bilstm_f1 > transformer_f1:
            winner = bilstm["model"]
            reason = "Mismo accuracy, mejor F1 weighted"
        else:
            if transformer_loss < bilstm_loss:
                winner = transformer["model"]
                reason = "Mismo accuracy y F1, menor loss"
            elif bilstm_loss < transformer_loss:
                winner = bilstm["model"]
                reason = "Mismo accuracy y F1, menor loss"
            else:
                winner = "Empate"
                reason = "Métricas equivalentes"

    return {
        "winner": winner,
        "reason": reason
    }


def print_comparison_table(bilstm, transformer, result):
    print("\nComparación de modelos")
    print("-" * 78)

    header = f"{'Modelo':<28} {'Accuracy':<12} {'F1 weighted':<14} {'Loss':<10} {'Épocas':<8}"
    print(header)
    print("-" * 78)

    rows = [
        bilstm,
        transformer
    ]

    for row in rows:
        model_name = row.get("model", "N/A")

        if row.get("base_model"):
            model_name = f"{model_name} ({row.get('base_model')})"

        print(
            f"{model_name:<28} "
            f"{format_percent(row.get('accuracy')):<12} "
            f"{format_decimal(row.get('f1_weighted')):<14} "
            f"{format_decimal(row.get('loss')):<10} "
            f"{str(row.get('epochs', 'N/A')):<8}"
        )

    print("-" * 78)
    print(f"Mejor modelo: {result['winner']}")
    print(f"Criterio: {result['reason']}")
    print()


def save_json_report(bilstm, transformer, result):
    os.makedirs(REPORTS_DIR, exist_ok=True)

    report = {
        "comparison": {
            "bilstm": bilstm,
            "transformer": transformer
        },
        "result": result
    }

    with open(JSON_REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)


def save_markdown_report(bilstm, transformer, result):
    os.makedirs(REPORTS_DIR, exist_ok=True)

    transformer_name = transformer.get("model", "Transformer")

    if transformer.get("base_model"):
        transformer_name = f"{transformer_name} {transformer.get('base_model')}"

    content = f"""Comparación de modelos
======================

Este reporte compara los resultados obtenidos por los modelos BiLSTM y Transformer para la clasificación de prioridad de tickets.

Resultados
----------

| Modelo | Accuracy | F1 weighted | Loss | Épocas |
|---|---:|---:|---:|---:|
| {bilstm.get("model", "BiLSTM")} | {format_percent(bilstm.get("accuracy"))} | {format_decimal(bilstm.get("f1_weighted"))} | {format_decimal(bilstm.get("loss"))} | {bilstm.get("epochs", "N/A")} |
| {transformer_name} | {format_percent(transformer.get("accuracy"))} | {format_decimal(transformer.get("f1_weighted"))} | {format_decimal(transformer.get("loss"))} | {transformer.get("epochs", "N/A")} |

Conclusión
----------

Mejor modelo: {result["winner"]}

Criterio: {result["reason"]}

Interpretación
--------------

El modelo con mayor accuracy se considera el mejor resultado general. En caso de empate, se revisa F1 weighted y luego loss.

F1 weighted permite evaluar el rendimiento considerando precision y recall de cada clase.
"""

    with open(MD_REPORT_PATH, "w", encoding="utf-8") as file:
        file.write(content)


def main():
    print("Leyendo métricas...")

    bilstm_metrics = load_metrics(BILSTM_METRICS_PATH)
    transformer_metrics = load_metrics(TRANSFORMER_METRICS_PATH)

    bilstm_summary = build_model_summary(bilstm_metrics)
    transformer_summary = build_model_summary(transformer_metrics)

    result = choose_best_model(bilstm_summary, transformer_summary)

    print_comparison_table(bilstm_summary, transformer_summary, result)

    save_json_report(bilstm_summary, transformer_summary, result)
    save_markdown_report(bilstm_summary, transformer_summary, result)

    print(f"Reporte JSON guardado en: {JSON_REPORT_PATH}")
    print(f"Reporte Markdown guardado en: {MD_REPORT_PATH}")


if __name__ == "__main__":
    main()