"""
Airflow DAG для мониторинга дрифта данных и автоматического переобучения

Этот DAG:
1. Загружает обучающие и текущие данные
2. Рассчитывает метрики дрифта
3. Ветвится на основе порога дрифта
4. Запускает переобучение при обнаружении дрифта
5. Регистрирует новую модель в MLflow
"""

import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

# Добавление корня проекта в путь
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

# Конфигурация
TRAIN_DATA_PATH = os.path.join(PROJECT_ROOT, os.getenv("TRAIN_DATA_PATH", "data/train_data.csv"))
CURRENT_DATA_PATH = os.path.join(PROJECT_ROOT, os.getenv("CURRENT_DATA_PATH", "data/current_data.csv"))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", 0.2))
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "titanic_classifier")

# Аргументы DAG по умолчанию
default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def load_data(**context):
    """Загрузка обучающих и текущих данных для анализа дрифта."""
    import pandas as pd

    print(f"Загрузка обучающих данных из: {TRAIN_DATA_PATH}")
    print(f"Загрузка текущих данных из: {CURRENT_DATA_PATH}")

    if not os.path.exists(TRAIN_DATA_PATH):
        raise FileNotFoundError(f"Обучающие данные не найдены: {TRAIN_DATA_PATH}")

    if not os.path.exists(CURRENT_DATA_PATH):
        raise FileNotFoundError(f"Текущие данные не найдены: {CURRENT_DATA_PATH}")

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    current_df = pd.read_csv(CURRENT_DATA_PATH)

    print(f"Размер обучающих данных: {train_df.shape}")
    print(f"Размер текущих данных: {current_df.shape}")

    # Сохранение путей в XCom для последующих задач
    context["ti"].xcom_push(key="train_data_path", value=TRAIN_DATA_PATH)
    context["ti"].xcom_push(key="current_data_path", value=CURRENT_DATA_PATH)

    return {
        "train_rows": len(train_df),
        "current_rows": len(current_df),
        "train_columns": list(train_df.columns),
        "current_columns": list(current_df.columns)
    }


def calculate_drift(**context):
    """Расчёт метрик дрифта между обучающими и текущими данными."""
    import pandas as pd
    from src.drift import check_drift, generate_drift_report

    ti = context["ti"]

    train_path = ti.xcom_pull(task_ids="load_data", key="train_data_path")
    current_path = ti.xcom_pull(task_ids="load_data", key="current_data_path")

    train_df = pd.read_csv(train_path)
    current_df = pd.read_csv(current_path)

    # Удаление целевой колонки для анализа дрифта (анализируем только дрифт признаков)
    target_col = os.getenv("PYCARET_TARGET", "Survived")
    train_features = train_df.drop(columns=[target_col], errors="ignore")
    current_features = current_df.drop(columns=[target_col], errors="ignore")

    # Расчёт дрифта
    drift_detected, drift_score, feature_drift = check_drift(
        train_features,
        current_features,
        threshold=DRIFT_THRESHOLD
    )

    # Генерация и вывод отчёта
    report = generate_drift_report(train_features, current_features, DRIFT_THRESHOLD)
    print(report)

    # Сохранение результатов
    ti.xcom_push(key="drift_detected", value=drift_detected)
    ti.xcom_push(key="drift_score", value=drift_score)
    ti.xcom_push(key="feature_drift", value=feature_drift)

    return {
        "drift_detected": drift_detected,
        "drift_score": drift_score,
        "threshold": DRIFT_THRESHOLD,
        "features_with_drift": [
            f for f, m in feature_drift.items() if m.get("has_drift", False)
        ]
    }


def branch_on_drift(**context):
    """
    Ветвление на основе результата детекции дрифта.

    Возвращает task_id для следующего выполнения:
    - "retrain_model" если дрифт обнаружен
    - "skip_retrain" если дрифт не обнаружен
    """
    ti = context["ti"]

    drift_detected = ti.xcom_pull(task_ids="calculate_drift", key="drift_detected")
    drift_score = ti.xcom_pull(task_ids="calculate_drift", key="drift_score")

    print(f"Показатель дрифта: {drift_score}")
    print(f"Порог: {DRIFT_THRESHOLD}")
    print(f"Дрифт обнаружен: {drift_detected}")

    if drift_detected:
        print(">>> ПЕРЕХОД К ПЕРЕОБУЧЕНИЮ")
        return "retrain_model"
    else:
        print(">>> ПЕРЕХОД К ПРОПУСКУ")
        return "skip_retrain"


def retrain_model(**context):
    """Переобучение модели с использованием PyCaret на объединённых данных."""
    import pandas as pd
    from src.retrain import retrain_pipeline

    ti = context["ti"]

    drift_score = ti.xcom_pull(task_ids="calculate_drift", key="drift_score")

    print(f"Запуск переобучения из-за показателя дрифта: {drift_score}")

    # Объединение обучающих и текущих данных для переобучения (дрифт означает изменение текущих данных)
    train_df = pd.read_csv(TRAIN_DATA_PATH)
    current_df = pd.read_csv(CURRENT_DATA_PATH)

    # Объединение датасетов для переобучения на всех доступных данных
    combined_df = pd.concat([train_df, current_df], ignore_index=True)

    # Сохранение объединённых данных временно
    combined_path = os.path.join(PROJECT_ROOT, "data", "combined_retrain_data.csv")
    combined_df.to_csv(combined_path, index=False)
    print(f"Объединённые данные для переобучения: {len(combined_df)} строк (train: {len(train_df)} + current: {len(current_df)})")

    result = retrain_pipeline(
        data_path=combined_path,
        drift_score=drift_score
    )

    ti.xcom_push(key="retrain_result", value=result)
    ti.xcom_push(key="run_id", value=result.get("run_id"))

    return result


def register_model(**context):
    """Регистрация модели в MLflow и установка стадии Staging."""
    from src.mlflow_utils import transition_model_stage, get_latest_model_version

    ti = context["ti"]

    run_id = ti.xcom_pull(task_ids="retrain_model", key="run_id")

    if not run_id:
        print("run_id не найден, пропуск регистрации")
        return {"status": "skipped", "reason": "no_run_id"}

    # Получение последней версии (только что зарегистрированной PyCaret)
    latest_version = get_latest_model_version(MLFLOW_MODEL_NAME)

    if latest_version:
        # Перевод в Staging
        result = transition_model_stage(
            model_name=MLFLOW_MODEL_NAME,
            version=latest_version,
            stage="Staging",
            archive_existing=True
        )
        print(f"Модель версии {latest_version} переведена в Staging")
        return result
    else:
        print("Версия модели для регистрации не найдена")
        return {"status": "failed", "reason": "no_version_found"}


# Определение DAG
with DAG(
    dag_id="drift_monitoring_retrain",
    default_args=default_args,
    description="Мониторинг дрифта данных и автоматическое переобучение",
    schedule_interval=os.getenv("AIRFLOW_DAG_SCHEDULE", "@daily"),
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ml", "drift", "retrain"],
) as dag:

    # Задача 1: Загрузка данных
    task_load_data = PythonOperator(
        task_id="load_data",
        python_callable=load_data,
        provide_context=True,
    )

    # Задача 2: Расчёт дрифта
    task_calc_drift = PythonOperator(
        task_id="calculate_drift",
        python_callable=calculate_drift,
        provide_context=True,
    )

    # Задача 3: Ветвление на основе дрифта
    task_branch = BranchPythonOperator(
        task_id="branch_if_drift",
        python_callable=branch_on_drift,
        provide_context=True,
    )

    # Задача 4a: Переобучение модели (если дрифт обнаружен)
    task_retrain = PythonOperator(
        task_id="retrain_model",
        python_callable=retrain_model,
        provide_context=True,
    )

    # Задача 4b: Пропуск переобучения (если дрифт не обнаружен)
    task_skip = EmptyOperator(
        task_id="skip_retrain",
    )

    # Задача 5: Регистрация модели (только после переобучения)
    task_register = PythonOperator(
        task_id="register_model",
        python_callable=register_model,
        provide_context=True,
    )

    # Задача 6: Завершение
    task_end = EmptyOperator(
        task_id="end",
        trigger_rule="none_failed_min_one_success",
    )

    # Определение зависимостей
    task_load_data >> task_calc_drift >> task_branch

    task_branch >> task_retrain >> task_register >> task_end
    task_branch >> task_skip >> task_end
