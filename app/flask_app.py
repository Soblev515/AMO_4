"""
Flask A/B роутер

Предоставляет эндпоинты:
- /predict: Предсказание с A/B роутингом
- /config: Просмотр/обновление конфигурации A/B
- /reload_models: Перезагрузка моделей из MLflow
- /health: Проверка состояния
"""

import os
import sys
import csv
import random
import hashlib
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
from threading import Lock

from flask import Flask, request, jsonify
from flask_cors import CORS

# Добавление корня проекта в путь
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from src.mlflow_utils import get_model_by_stage

# Конфигурация
FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("FLASK_PORT", 5001))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").lower() == "true"

MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "titanic_classifier")
LOGS_PATH = os.path.join(PROJECT_ROOT, os.getenv("LOGS_PATH", "logs/predictions.csv"))
ROUTING_METHOD = os.getenv("AB_ROUTING_METHOD", "probability")

# Инициализация Flask приложения
app = Flask(__name__)
CORS(app)

# Глобальное состояние
models: Dict[str, Any] = {
    "production": None,
    "staging": None
}
model_info: Dict[str, Optional[Dict]] = {
    "production": None,
    "staging": None
}
config = {
    "traffic_split_a": float(os.getenv("TRAFFIC_SPLIT_A", 0.7)),
    "traffic_split_b": float(os.getenv("TRAFFIC_SPLIT_B", 0.3)),
    "routing_method": ROUTING_METHOD,
    "model_name": MLFLOW_MODEL_NAME
}

# Блокировки для потокобезопасного обновления
model_lock = Lock()
log_lock = Lock()


def init_log_file():
    """Инициализация файла логов предсказаний с заголовками."""
    os.makedirs(os.path.dirname(LOGS_PATH), exist_ok=True)

    if not os.path.exists(LOGS_PATH):
        with open(LOGS_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "user_id",
                "variant",
                "model_name",
                "model_version",
                "model_stage",
                "input_features",
                "prediction",
                "prediction_proba",
                "response_time_ms"
            ])


def load_models():
    """Загрузка Production и Staging моделей из MLflow."""
    global models, model_info

    with model_lock:
        print("Загрузка моделей из MLflow...")

        # Загрузка Production модели (Вариант A)
        prod_model, prod_info = get_model_by_stage(MLFLOW_MODEL_NAME, "Production")
        if prod_model is not None:
            models["production"] = prod_model
            model_info["production"] = prod_info
            print(f"Загружена Production модель v{prod_info['version']}")
        else:
            print("Production модель недоступна")

        # Загрузка Staging модели (Вариант B)
        staging_model, staging_info = get_model_by_stage(MLFLOW_MODEL_NAME, "Staging")
        if staging_model is not None:
            models["staging"] = staging_model
            model_info["staging"] = staging_info
            print(f"Загружена Staging модель v{staging_info['version']}")
        else:
            print("Staging модель недоступна")


def get_variant(user_id: Optional[str] = None) -> str:
    """
    Определение варианта (A/B) для запроса.

    Args:
        user_id: Опциональный идентификатор пользователя для консистентного роутинга

    Returns:
        "A" (Production) или "B" (Staging)
    """
    if config["routing_method"] == "user_id_hash" and user_id:
        # Консистентный роутинг на основе хеша user_id
        hash_val = int(hashlib.md5(user_id.encode()).hexdigest(), 16)
        if (hash_val % 100) < (config["traffic_split_a"] * 100):
            return "A"
        return "B"
    else:
        # Случайный роутинг на основе вероятности
        if random.random() < config["traffic_split_a"]:
            return "A"
        return "B"


def get_model_for_variant(variant: str) -> Tuple[Any, Optional[Dict]]:
    """Получение модели и информации для данного варианта."""
    if variant == "A":
        return models["production"], model_info["production"]
    else:
        return models["staging"], model_info["staging"]


def log_prediction(
    user_id: str,
    variant: str,
    info: Optional[Dict],
    features: Dict,
    prediction: Any,
    proba: Optional[float],
    response_time: float
):
    """Логирование предсказания в CSV файл."""
    with log_lock:
        with open(LOGS_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                user_id,
                variant,
                info.get("model_name", "unknown") if info else "unknown",
                info.get("version", "unknown") if info else "unknown",
                info.get("stage", "unknown") if info else "unknown",
                str(features),
                prediction,
                proba,
                f"{response_time:.2f}"
            ])


def preprocess_input(features: Dict) -> Dict:
    """
    Предобработка входных признаков для модели Titanic.

    Выполняет базовые преобразования типов и маппинг признаков.
    """
    import pandas as pd

    # Ожидаемые признаки для модели Titanic
    feature_mapping = {
        "Pclass": int,
        "Sex": str,
        "Age": float,
        "SibSp": int,
        "Parch": int,
        "Fare": float,
        "Embarked": str
    }

    processed = {}
    for feature, dtype in feature_mapping.items():
        if feature in features:
            try:
                processed[feature] = dtype(features[feature])
            except (ValueError, TypeError):
                processed[feature] = features[feature]

    return processed


# ============== API эндпоинты ==============

@app.route("/health", methods=["GET"])
def health():
    """Эндпоинт проверки состояния."""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models": {
            "production": model_info["production"] is not None,
            "staging": model_info["staging"] is not None
        }
    })


@app.route("/config", methods=["GET"])
def get_config():
    """Получение текущей конфигурации A/B."""
    return jsonify({
        "config": config,
        "models": {
            "production": model_info["production"],
            "staging": model_info["staging"]
        }
    })


@app.route("/config", methods=["POST"])
def update_config():
    """Обновление конфигурации A/B."""
    data = request.get_json()

    if "traffic_split_a" in data:
        config["traffic_split_a"] = float(data["traffic_split_a"])
        config["traffic_split_b"] = 1.0 - config["traffic_split_a"]

    if "routing_method" in data:
        if data["routing_method"] in ["probability", "user_id_hash"]:
            config["routing_method"] = data["routing_method"]
        else:
            return jsonify({"error": "Неверный routing_method"}), 400

    return jsonify({
        "status": "updated",
        "config": config
    })


@app.route("/reload_models", methods=["POST"])
def reload_models():
    """Перезагрузка моделей из MLflow."""
    try:
        load_models()
        return jsonify({
            "status": "reloaded",
            "models": {
                "production": model_info["production"],
                "staging": model_info["staging"]
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict", methods=["POST"])
def predict():
    """
    Предсказание с A/B роутингом.

    Ожидаемый JSON:
    {
        "user_id": "user123",  // Опционально
        "features": {
            "Pclass": 3,
            "Sex": "male",
            "Age": 25,
            "SibSp": 0,
            "Parch": 0,
            "Fare": 7.25,
            "Embarked": "S"
        }
    }
    """
    import pandas as pd
    import time

    start_time = time.time()

    try:
        data = request.get_json()

        if not data or "features" not in data:
            return jsonify({"error": "Отсутствует 'features' в теле запроса"}), 400

        user_id = data.get("user_id", f"anon_{random.randint(1000, 9999)}")
        features = preprocess_input(data["features"])

        # Определение варианта
        variant = get_variant(user_id)
        model, info = get_model_for_variant(variant)

        if model is None:
            # Fallback: попытка использовать другой вариант
            other_variant = "B" if variant == "A" else "A"
            model, info = get_model_for_variant(other_variant)
            if model is not None:
                variant = other_variant
            else:
                return jsonify({
                    "error": "Модели недоступны",
                    "variant": variant
                }), 503

        # Создание DataFrame для предсказания
        df = pd.DataFrame([features])

        # Предсказание - обработка моделей PyCaret и sklearn
        try:
            # Сначала пробуем predict_model от PyCaret
            from pycaret.classification import predict_model as pycaret_predict
            result_df = pycaret_predict(model, data=df)
            prediction = result_df["prediction_label"].iloc[0]
            proba = result_df["prediction_score"].iloc[0] if "prediction_score" in result_df.columns else None
        except Exception:
            # Fallback на интерфейс sklearn
            prediction = model.predict(df)[0]
            proba = None
            if hasattr(model, "predict_proba"):
                try:
                    proba = float(model.predict_proba(df)[0][1])
                except Exception:
                    pass

        response_time = (time.time() - start_time) * 1000

        # Логирование предсказания
        log_prediction(
            user_id=user_id,
            variant=variant,
            info=info,
            features=features,
            prediction=int(prediction),
            proba=proba,
            response_time=response_time
        )

        return jsonify({
            "user_id": user_id,
            "variant": variant,
            "model_info": {
                "name": info.get("model_name") if info else None,
                "version": info.get("version") if info else None,
                "stage": info.get("stage") if info else None
            },
            "prediction": int(prediction),
            "probability": proba,
            "response_time_ms": response_time
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Пакетные предсказания.

    Ожидаемый JSON:
    {
        "user_id": "user123",
        "variant": "A",  // Опционально: принудительный вариант
        "records": [
            {"Pclass": 3, "Sex": "male", ...},
            {"Pclass": 1, "Sex": "female", ...}
        ]
    }
    """
    import pandas as pd
    import time

    start_time = time.time()

    try:
        data = request.get_json()

        if not data or "records" not in data:
            return jsonify({"error": "Отсутствует 'records' в теле запроса"}), 400

        user_id = data.get("user_id", f"anon_{random.randint(1000, 9999)}")

        # Разрешение принудительного выбора варианта
        if "variant" in data and data["variant"] in ["A", "B"]:
            variant = data["variant"]
        else:
            variant = get_variant(user_id)

        model, info = get_model_for_variant(variant)

        if model is None:
            return jsonify({"error": "Модель недоступна", "variant": variant}), 503

        # Обработка всех записей
        records = [preprocess_input(r) for r in data["records"]]
        df = pd.DataFrame(records)

        # Предсказания
        predictions = model.predict(df).tolist()

        # Получение вероятностей, если доступно
        probas = None
        if hasattr(model, "predict_proba"):
            try:
                probas = model.predict_proba(df)[:, 1].tolist()
            except Exception:
                pass

        response_time = (time.time() - start_time) * 1000

        return jsonify({
            "user_id": user_id,
            "variant": variant,
            "model_info": {
                "name": info.get("model_name") if info else None,
                "version": info.get("version") if info else None,
                "stage": info.get("stage") if info else None
            },
            "predictions": [int(p) for p in predictions],
            "probabilities": probas,
            "count": len(predictions),
            "response_time_ms": response_time
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/stats", methods=["GET"])
def get_stats():
    """Получение статистики предсказаний из логов."""
    import pandas as pd

    try:
        if not os.path.exists(LOGS_PATH):
            return jsonify({"error": "Логи недоступны"}), 404

        df = pd.read_csv(LOGS_PATH)

        if df.empty:
            return jsonify({"message": "Предсказания пока не записаны"})

        # Расчёт статистики
        stats = {
            "total_predictions": len(df),
            "by_variant": df["variant"].value_counts().to_dict(),
            "by_model_version": df["model_version"].value_counts().to_dict(),
            "avg_response_time_ms": df["response_time_ms"].mean(),
            "prediction_distribution": df["prediction"].value_counts().to_dict(),
            "unique_users": df["user_id"].nunique(),
            "time_range": {
                "start": df["timestamp"].min(),
                "end": df["timestamp"].max()
            }
        }

        return jsonify(stats)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============== Запуск приложения ==============

def create_app():
    """Фабричная функция для создания Flask приложения."""
    init_log_file()
    load_models()
    return app


if __name__ == "__main__":
    init_log_file()

    print("=" * 60)
    print("A/B тестирование Flask сервер")
    print("=" * 60)

    # Попытка загрузки моделей
    try:
        load_models()
    except Exception as e:
        print(f"Предупреждение: Не удалось загрузить модели: {e}")
        print("Модели нужно загрузить через /reload_models")

    print(f"\nЗапуск сервера на {FLASK_HOST}:{FLASK_PORT}")
    print(f"Распределение трафика: A={config['traffic_split_a']:.0%} B={config['traffic_split_b']:.0%}")
    print(f"Метод роутинга: {config['routing_method']}")

    app.run(
        host=FLASK_HOST,
        port=FLASK_PORT,
        debug=FLASK_DEBUG
    )
