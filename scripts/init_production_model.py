"""
Инициализация Production модели

Этот скрипт обучает начальную модель и устанавливает её как Production
для системы A/B тестирования.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from src.retrain import retrain_pipeline
from src.mlflow_utils import (
    transition_model_stage,
    get_latest_model_version,
    get_model_stages
)

TRAIN_DATA_PATH = os.path.join(PROJECT_ROOT, os.getenv("TRAIN_DATA_PATH", "data/train_data.csv"))
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "titanic_classifier")


def init_production():
    """Инициализация production модели."""
    print("=" * 60)
    print("ИНИЦИАЛИЗАЦИЯ PRODUCTION МОДЕЛИ")
    print("=" * 60)

    # Проверка наличия данных
    if not os.path.exists(TRAIN_DATA_PATH):
        print(f"Обучающие данные не найдены: {TRAIN_DATA_PATH}")
        print("Сначала запускаем скрипт подготовки данных...")

        prepare_script = os.path.join(PROJECT_ROOT, "scripts", "prepare_data.py")
        os.system(f"python {prepare_script}")

    # Обучение начальной модели
    print("\n1. Обучение начальной модели...")
    result = retrain_pipeline(
        data_path=TRAIN_DATA_PATH,
        drift_score=None  # Начальное обучение, без дрифта
    )

    if result.get("status") != "success":
        print(f"Обучение не удалось: {result}")
        return False

    # Получение последней версии
    print("\n2. Получение последней версии модели...")
    version = get_latest_model_version(MLFLOW_MODEL_NAME)

    if not version:
        print("Версия модели не найдена!")
        return False

    print(f"Последняя версия: {version}")

    # Перевод в Production
    print("\n3. Установка модели как Production...")
    transition_model_stage(
        model_name=MLFLOW_MODEL_NAME,
        version=version,
        stage="Production",
        archive_existing=True
    )

    # Проверка
    print("\n4. Проверка стадий...")
    stages = get_model_stages(MLFLOW_MODEL_NAME)
    print(f"Текущие стадии: {stages}")

    print("\n" + "=" * 60)
    print("ИНИЦИАЛИЗАЦИЯ ЗАВЕРШЕНА")
    print("=" * 60)
    print(f"\nProduction модель: {MLFLOW_MODEL_NAME} v{version}")
    print("\nТеперь можно запустить Flask A/B сервер:")
    print("  python app/flask_app.py")

    return True


if __name__ == "__main__":
    success = init_production()
    sys.exit(0 if success else 1)
