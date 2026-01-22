"""
Модуль переобучения PyCaret AutoML

Автоматическое обучение моделей с использованием PyCaret и интеграцией с MLflow.
"""

import os
import sys
import pandas as pd
import mlflow
from datetime import datetime
from typing import Optional, Dict, Any, Tuple
from dotenv import load_dotenv

load_dotenv()

# Конфигурация
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "titanic_drift_experiment")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "titanic_classifier")
TARGET = os.getenv("PYCARET_TARGET", "Survived")
METRIC = os.getenv("PYCARET_METRIC", "AUC")
N_SELECT = int(os.getenv("PYCARET_N_SELECT", 3))
MODELS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def setup_mlflow():
    """Настройка MLflow tracking."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    # Создание эксперимента, если не существует
    experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT_NAME)

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)


def load_training_data(data_path: str) -> pd.DataFrame:
    """
    Загрузка обучающих данных из CSV.

    Args:
        data_path: Путь к CSV файлу с обучающими данными

    Returns:
        DataFrame с обучающими данными
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Обучающие данные не найдены: {data_path}")

    df = pd.read_csv(data_path)
    print(f"Загружены обучающие данные: {len(df)} строк, {len(df.columns)} столбцов")
    return df


def preprocess_titanic_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Предобработка датасета Titanic для обучения.

    Args:
        df: Исходный DataFrame Titanic

    Returns:
        Предобработанный DataFrame только с основными признаками
    """
    # Оставляем только основные признаки, доступные при предсказании
    core_features = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    available_features = [f for f in core_features if f in df.columns]
    df = df[available_features].copy()

    # Заполнение пропущенных значений
    if "Age" in df.columns:
        df["Age"] = df["Age"].fillna(df["Age"].median())

    if "Embarked" in df.columns:
        df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    if "Fare" in df.columns:
        df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    return df


def train_model(
    data_path: str,
    drift_score: Optional[float] = None,
    data_version: Optional[str] = None
) -> Tuple[Any, str, Dict[str, Any]]:
    """
    Обучение модели с использованием PyCaret AutoML.

    Args:
        data_path: Путь к обучающим данным
        drift_score: Опциональный показатель drift, вызвавший переобучение
        data_version: Опциональный идентификатор версии данных

    Returns:
        Кортеж (лучшая_модель, run_id, словарь_метрик)
    """
    from pycaret.classification import (
        setup, compare_models, pull, save_model, get_config
    )

    setup_mlflow()

    # Загрузка и предобработка данных
    df = load_training_data(data_path)
    df = preprocess_titanic_data(df)

    # Проверка наличия целевой колонки
    if TARGET not in df.columns:
        raise ValueError(f"Целевая колонка '{TARGET}' не найдена в данных")

    print(f"Обучение с целевой переменной: {TARGET}")
    print(f"Размер данных: {df.shape}")

    # Запуск MLflow run
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"MLflow Run ID: {run_id}")

        # Логирование пользовательских тегов
        mlflow.set_tag("run_type", "retrain")
        mlflow.set_tag("trigger", "drift_detection")

        if drift_score is not None:
            mlflow.log_param("drift_score", drift_score)
            mlflow.set_tag("drift_score", f"{drift_score:.4f}")

        if data_version is not None:
            mlflow.set_tag("data_version", data_version)

        mlflow.set_tag("timestamp", datetime.now().isoformat())

        # Настройка PyCaret с включённым логированием в MLflow
        # ВАЖНО: Требуется MLflow 2.x (закреплён в requirements.txt) для совместимости
        setup(
            data=df,
            target=TARGET,
            session_id=42,
            log_experiment=True,
            experiment_name=MLFLOW_EXPERIMENT_NAME,
            verbose=False,
            html=False
        )

        # Сравнение моделей и выбор лучшей
        print(f"Сравнение моделей (выбор топ {N_SELECT} по {METRIC})...")
        best_model = compare_models(
            sort=METRIC,
            n_select=1,
            verbose=False
        )

        # Получение метрик из сравнения
        results_df = pull()
        print("\nРезультаты сравнения моделей:")
        print(results_df.head(N_SELECT).to_string())

        # Сохранение полной таблицы сравнения как артефакт (все эксперименты)
        comparison_path = os.path.join(MODELS_PATH, "model_comparison.csv")
        os.makedirs(MODELS_PATH, exist_ok=True)
        results_df.to_csv(comparison_path, index=False)
        mlflow.log_artifact(comparison_path, artifact_path="comparison")
        print(f"Полная таблица сравнения сохранена: {comparison_path}")

        # Извлечение метрик лучшей модели
        best_metrics = results_df.iloc[0].to_dict()

        # Логирование дополнительных метрик (очистка имён для MLflow)
        for metric_name, metric_value in best_metrics.items():
            if isinstance(metric_value, (int, float)):
                # Очистка имени метрики: замена проблемных символов
                safe_name = metric_name.lower().replace("(", "").replace(")", "").replace(" ", "_")
                mlflow.log_metric(f"best_{safe_name}", metric_value)

        # Логирование гиперпараметров модели
        try:
            if hasattr(best_model, "get_params"):
                params = best_model.get_params()
                for param_name, param_value in params.items():
                    if param_value is not None and not callable(param_value):
                        try:
                            mlflow.log_param(f"model_{param_name}", str(param_value)[:250])
                        except Exception:
                            pass  # Пропуск параметров, которые не удаётся залогировать
            mlflow.log_param("model_type", best_metrics.get("Model", "unknown"))
        except Exception as e:
            print(f"Предупреждение: Не удалось залогировать гиперпараметры: {e}")

        # Сохранение модели локально
        os.makedirs(MODELS_PATH, exist_ok=True)
        model_filename = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        model_path = os.path.join(MODELS_PATH, model_filename)
        save_model(best_model, model_path)
        print(f"Модель сохранена: {model_path}.pkl")

        # Логирование модели как артефакта
        mlflow.log_artifact(f"{model_path}.pkl")

        # Регистрация модели в MLflow
        mlflow.sklearn.log_model(
            best_model,
            "model",
            registered_model_name=MLFLOW_MODEL_NAME
        )

        print(f"\nМодель зарегистрирована как: {MLFLOW_MODEL_NAME}")

    return best_model, run_id, best_metrics


def retrain_pipeline(
    data_path: str,
    drift_score: Optional[float] = None
) -> Dict[str, Any]:
    """
    Полный пайплайн переобучения.

    Args:
        data_path: Путь к обучающим данным
        drift_score: Показатель drift, вызвавший переобучение

    Returns:
        Словарь с результатами обучения
    """
    print("=" * 60)
    print("ЗАПУСК ПАЙПЛАЙНА ПЕРЕОБУЧЕНИЯ")
    print("=" * 60)

    timestamp = datetime.now().isoformat()
    data_version = f"v_{datetime.now().strftime('%Y%m%d')}"

    try:
        model, run_id, metrics = train_model(
            data_path=data_path,
            drift_score=drift_score,
            data_version=data_version
        )

        result = {
            "status": "success",
            "run_id": run_id,
            "model_name": MLFLOW_MODEL_NAME,
            "metrics": metrics,
            "timestamp": timestamp,
            "data_version": data_version,
            "drift_score": drift_score
        }

        print("\n" + "=" * 60)
        print("ПЕРЕОБУЧЕНИЕ УСПЕШНО ЗАВЕРШЕНО")
        print("=" * 60)

    except Exception as e:
        result = {
            "status": "failed",
            "error": str(e),
            "timestamp": timestamp
        }
        print(f"\nОшибка переобучения: {e}")
        raise

    return result


if __name__ == "__main__":
    # Тестовое переобучение с демо-данными
    import argparse

    parser = argparse.ArgumentParser(description="Переобучение модели с PyCaret")
    parser.add_argument(
        "--data-path",
        type=str,
        default=os.getenv("TRAIN_DATA_PATH", "data/train_data.csv"),
        help="Путь к обучающим данным"
    )
    parser.add_argument(
        "--drift-score",
        type=float,
        default=None,
        help="Показатель drift, вызвавший переобучение"
    )

    args = parser.parse_args()

    result = retrain_pipeline(
        data_path=args.data_path,
        drift_score=args.drift_score
    )

    print("\nРезультат:")
    print(result)
