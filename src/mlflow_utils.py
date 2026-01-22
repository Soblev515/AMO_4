"""
Модуль утилит MLflow

Функции для регистрации моделей, переходов между стадиями и загрузки моделей.
"""

import os
import mlflow
from mlflow.tracking import MlflowClient
from typing import Optional, Dict, Any, List, Tuple
from dotenv import load_dotenv

load_dotenv()

# Конфигурация
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "titanic_classifier")
PRODUCTION_STAGE = os.getenv("PRODUCTION_STAGE", "Production")
STAGING_STAGE = os.getenv("STAGING_STAGE", "Staging")


def get_client() -> MlflowClient:
    """Получение клиента MLflow с настроенным URI."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return MlflowClient()


def register_model(
    run_id: str,
    model_path: str = "model",
    model_name: str = MLFLOW_MODEL_NAME
) -> str:
    """
    Регистрация модели из run в MLflow Model Registry.

    Args:
        run_id: ID запуска MLflow, содержащего модель
        model_path: Путь к артефакту модели внутри run
        model_name: Имя для регистрации модели

    Returns:
        Строка с версией модели
    """
    client = get_client()

    model_uri = f"runs:/{run_id}/{model_path}"

    # Регистрация модели
    result = mlflow.register_model(model_uri, model_name)

    print(f"Модель зарегистрирована: {model_name} версия {result.version}")
    return result.version


def transition_model_stage(
    model_name: str = MLFLOW_MODEL_NAME,
    version: Optional[str] = None,
    stage: str = STAGING_STAGE,
    archive_existing: bool = True
) -> Dict[str, Any]:
    """
    Перевод версии модели в новую стадию.

    Args:
        model_name: Имя зарегистрированной модели
        version: Версия модели (если None, используется последняя)
        stage: Целевая стадия (Staging, Production, Archived, None)
        archive_existing: Архивировать ли существующие модели в целевой стадии

    Returns:
        Словарь с деталями перехода
    """
    client = get_client()

    # Получение последней версии, если не указана
    if version is None:
        versions = client.get_latest_versions(model_name)
        if not versions:
            raise ValueError(f"Версии для модели не найдены: {model_name}")
        version = versions[0].version

    # Архивирование существующих моделей в целевой стадии
    if archive_existing and stage in [PRODUCTION_STAGE, STAGING_STAGE]:
        existing = client.get_latest_versions(model_name, stages=[stage])
        for mv in existing:
            if mv.version != version:
                client.transition_model_version_stage(
                    name=model_name,
                    version=mv.version,
                    stage="Archived"
                )
                print(f"Архивирована {model_name} версия {mv.version}")

    # Переход в новую стадию
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage
    )

    print(f"Переведена {model_name} версия {version} в {stage}")

    return {
        "model_name": model_name,
        "version": version,
        "stage": stage,
        "status": "success"
    }


def get_model_by_stage(
    model_name: str = MLFLOW_MODEL_NAME,
    stage: str = PRODUCTION_STAGE
) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """
    Загрузка модели по стадии из MLflow Registry.

    Скачивает точный артефакт модели из MLflow для конкретной версии,
    обеспечивая использование правильных версий в A/B тестах.

    Args:
        model_name: Имя зарегистрированной модели
        stage: Стадия для загрузки (Production, Staging и т.д.)

    Returns:
        Кортеж (модель, информация_о_модели) или (None, None) если не найдена
    """
    client = get_client()

    try:
        versions = client.get_latest_versions(model_name, stages=[stage])

        if not versions:
            print(f"Модель {stage} не найдена для {model_name}")
            return None, None

        mv = versions[0]
        run_id = mv.run_id
        version = mv.version

        print(f"Загрузка {model_name} версия {version} ({stage}) из run {run_id}")

        # Скачивание pkl артефакта из MLflow для этого run
        import os
        import tempfile

        models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
        os.makedirs(models_dir, exist_ok=True)

        # Путь для версионной модели
        version_model_path = os.path.join(models_dir, f"model_v{version}")

        model = None

        # Попытка скачать pkl артефакт из MLflow run
        try:
            artifacts = client.list_artifacts(run_id)
            pkl_artifact = None
            for art in artifacts:
                # Ищем файл модели PyCaret (model_*.pkl), не Transformation Pipeline
                if art.path.endswith(".pkl") and art.path.startswith("model_"):
                    pkl_artifact = art.path
                    break

            if pkl_artifact:
                # Скачивание артефакта в версионный путь
                local_path = client.download_artifacts(run_id, pkl_artifact, models_dir)
                # Переименование в версионное имя
                import shutil
                target_path = f"{version_model_path}.pkl"
                if local_path != target_path:
                    shutil.copy(local_path, target_path)

                # Загрузка через PyCaret
                from pycaret.classification import load_model as pycaret_load
                model = pycaret_load(version_model_path)
                print(f"Загружена PyCaret модель v{version} из артефактов MLflow")

        except Exception as e:
            print(f"Не удалось загрузить из артефактов MLflow: {e}")

        # Fallback: попытка загрузки sklearn модели из MLflow
        if model is None:
            try:
                model_uri = f"models:/{model_name}/{stage}"
                model = mlflow.sklearn.load_model(model_uri)
                print(f"Загружена модель v{version} через MLflow sklearn")
            except Exception as e:
                print(f"Загрузка MLflow sklearn не удалась: {e}")

        # Финальный fallback: pyfunc
        if model is None:
            model_uri = f"models:/{model_name}/{stage}"
            model = mlflow.pyfunc.load_model(model_uri)
            print(f"Загружена модель v{version} через MLflow pyfunc")

        model_info = {
            "model_name": model_name,
            "version": version,
            "stage": stage,
            "run_id": run_id,
            "creation_timestamp": mv.creation_timestamp,
            "last_updated_timestamp": mv.last_updated_timestamp
        }

        print(f"Успешно загружена {model_name} версия {version} ({stage})")
        return model, model_info

    except Exception as e:
        print(f"Ошибка загрузки модели: {e}")
        return None, None


def get_latest_model_version(
    model_name: str = MLFLOW_MODEL_NAME
) -> Optional[str]:
    """
    Получение номера последней версии модели.

    Args:
        model_name: Имя зарегистрированной модели

    Returns:
        Строка с последней версией или None
    """
    client = get_client()

    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        if versions:
            latest = max(versions, key=lambda v: int(v.version))
            return latest.version
        return None
    except Exception as e:
        print(f"Ошибка получения последней версии: {e}")
        return None


def get_model_stages(
    model_name: str = MLFLOW_MODEL_NAME
) -> Dict[str, Optional[str]]:
    """
    Получение текущих версий модели для каждой стадии.

    Args:
        model_name: Имя зарегистрированной модели

    Returns:
        Словарь соответствия стадии и версии
    """
    client = get_client()

    stages = {
        "Production": None,
        "Staging": None,
        "Archived": None,
        "None": None
    }

    try:
        for stage in stages.keys():
            versions = client.get_latest_versions(model_name, stages=[stage])
            if versions:
                stages[stage] = versions[0].version
    except Exception as e:
        print(f"Ошибка получения стадий модели: {e}")

    return stages


def promote_staging_to_production(
    model_name: str = MLFLOW_MODEL_NAME
) -> Dict[str, Any]:
    """
    Продвижение текущей Staging модели в Production.

    Args:
        model_name: Имя зарегистрированной модели

    Returns:
        Словарь с деталями продвижения
    """
    client = get_client()

    # Получение текущей staging версии
    staging_versions = client.get_latest_versions(model_name, stages=[STAGING_STAGE])

    if not staging_versions:
        raise ValueError(f"Staging модель не найдена для {model_name}")

    staging_version = staging_versions[0].version

    # Архивирование текущей production
    prod_versions = client.get_latest_versions(model_name, stages=[PRODUCTION_STAGE])
    for mv in prod_versions:
        client.transition_model_version_stage(
            name=model_name,
            version=mv.version,
            stage="Archived"
        )
        print(f"Архивирована предыдущая Production версия {mv.version}")

    # Продвижение staging в production
    client.transition_model_version_stage(
        name=model_name,
        version=staging_version,
        stage=PRODUCTION_STAGE
    )

    print(f"Продвинута версия {staging_version} из Staging в Production")

    return {
        "model_name": model_name,
        "version": staging_version,
        "previous_stage": STAGING_STAGE,
        "new_stage": PRODUCTION_STAGE,
        "status": "success"
    }


def list_model_versions(
    model_name: str = MLFLOW_MODEL_NAME
) -> List[Dict[str, Any]]:
    """
    Список всех версий модели с деталями.

    Args:
        model_name: Имя зарегистрированной модели

    Returns:
        Список словарей с информацией о версиях
    """
    client = get_client()

    try:
        versions = client.search_model_versions(f"name='{model_name}'")

        return [
            {
                "version": v.version,
                "stage": v.current_stage,
                "run_id": v.run_id,
                "status": v.status,
                "creation_timestamp": v.creation_timestamp
            }
            for v in sorted(versions, key=lambda x: int(x.version), reverse=True)
        ]
    except Exception as e:
        print(f"Ошибка получения списка версий: {e}")
        return []


def get_run_metrics(run_id: str) -> Dict[str, float]:
    """
    Получение метрик из MLflow run.

    Args:
        run_id: ID запуска MLflow

    Returns:
        Словарь имён метрик и их значений
    """
    client = get_client()

    try:
        run = client.get_run(run_id)
        return run.data.metrics
    except Exception as e:
        print(f"Ошибка получения метрик run: {e}")
        return {}


def compare_model_versions(
    model_name: str = MLFLOW_MODEL_NAME,
    version_a: str = None,
    version_b: str = None,
    stage_a: str = PRODUCTION_STAGE,
    stage_b: str = STAGING_STAGE
) -> Dict[str, Any]:
    """
    Сравнение метрик между двумя версиями модели.

    Args:
        model_name: Имя зарегистрированной модели
        version_a: Версия A (если None, использовать stage_a)
        version_b: Версия B (если None, использовать stage_b)
        stage_a: Стадия для версии A
        stage_b: Стадия для версии B

    Returns:
        Словарь сравнения
    """
    client = get_client()

    # Получение версий по стадии, если не указаны
    if version_a is None:
        versions_a = client.get_latest_versions(model_name, stages=[stage_a])
        if versions_a:
            version_a = versions_a[0].version
            run_id_a = versions_a[0].run_id

    if version_b is None:
        versions_b = client.get_latest_versions(model_name, stages=[stage_b])
        if versions_b:
            version_b = versions_b[0].version
            run_id_b = versions_b[0].run_id

    if version_a is None or version_b is None:
        return {"error": "Не удалось найти модели для сравнения"}

    metrics_a = get_run_metrics(run_id_a)
    metrics_b = get_run_metrics(run_id_b)

    comparison = {
        "version_a": version_a,
        "version_b": version_b,
        "stage_a": stage_a,
        "stage_b": stage_b,
        "metrics_a": metrics_a,
        "metrics_b": metrics_b,
        "differences": {}
    }

    # Расчёт различий
    all_metrics = set(metrics_a.keys()) | set(metrics_b.keys())
    for metric in all_metrics:
        val_a = metrics_a.get(metric, 0)
        val_b = metrics_b.get(metric, 0)
        comparison["differences"][metric] = {
            "a": val_a,
            "b": val_b,
            "diff": val_b - val_a,
            "pct_change": ((val_b - val_a) / val_a * 100) if val_a != 0 else 0
        }

    return comparison


if __name__ == "__main__":
    # Тестирование утилит
    print("Тест утилит MLflow")
    print("=" * 60)

    # Список версий модели
    print("\nВерсии модели:")
    versions = list_model_versions()
    for v in versions:
        print(f"  v{v['version']} - {v['stage']}")

    # Получение стадий модели
    print("\nТекущие стадии:")
    stages = get_model_stages()
    for stage, version in stages.items():
        if version:
            print(f"  {stage}: v{version}")
