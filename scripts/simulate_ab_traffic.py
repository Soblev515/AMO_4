"""
Скрипт симуляции A/B трафика

Симулирует пользовательский трафик к Flask A/B роутеру для тестирования.
Поддерживает режим ground truth для реальной оценки качества.
"""

import os
import sys
import json
import random
import time
import requests
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

FLASK_HOST = os.getenv("FLASK_HOST", "localhost")
FLASK_PORT = os.getenv("FLASK_PORT", "5001")
BASE_URL = f"http://{FLASK_HOST}:{FLASK_PORT}"
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "titanic_full.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "ab_results")


def load_ground_truth_data() -> pd.DataFrame:
    """Загрузка данных Titanic с известными метками Survived для оценки качества."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Данные ground truth не найдены: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    # Оставляем только строки с валидными метками Survived
    if "Survived" not in df.columns:
        raise ValueError("Данные ground truth должны содержать колонку 'Survived'")

    df = df.dropna(subset=["Survived"])
    print(f"Загружено {len(df)} пассажиров с метками ground truth")
    return df


def get_passenger_from_data(df: pd.DataFrame, idx: int) -> Tuple[Dict, int]:
    """
    Получение признаков пассажира и фактической метки из DataFrame.

    Returns:
        Кортеж (словарь_признаков, фактическое_выживание)
    """
    row = df.iloc[idx % len(df)]

    features = {
        "Pclass": int(row["Pclass"]) if pd.notna(row.get("Pclass")) else 2,
        "Sex": str(row["Sex"]) if pd.notna(row.get("Sex")) else "male",
        "Age": float(row["Age"]) if pd.notna(row.get("Age")) else 30.0,
        "SibSp": int(row["SibSp"]) if pd.notna(row.get("SibSp")) else 0,
        "Parch": int(row["Parch"]) if pd.notna(row.get("Parch")) else 0,
        "Fare": float(row["Fare"]) if pd.notna(row.get("Fare")) else 32.0,
        "Embarked": str(row["Embarked"]) if pd.notna(row.get("Embarked")) else "S"
    }

    actual = int(row["Survived"])
    return features, actual


def generate_random_passenger() -> Dict:
    """Генерация случайных признаков пассажира Titanic."""
    return {
        "Pclass": random.choice([1, 2, 3]),
        "Sex": random.choice(["male", "female"]),
        "Age": random.randint(1, 80),
        "SibSp": random.randint(0, 4),
        "Parch": random.randint(0, 4),
        "Fare": round(random.uniform(5, 500), 2),
        "Embarked": random.choice(["S", "C", "Q"])
    }


def make_prediction(user_id: str, features: Dict) -> Dict:
    """Отправка запроса на предсказание в Flask API."""
    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            json={"user_id": user_id, "features": features},
            timeout=10
        )
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}


def simulate_traffic(
    n_requests: int = 100,
    delay_ms: int = 100,
    verbose: bool = True,
    with_ground_truth: bool = False
) -> List[Dict]:
    """
    Симуляция трафика к A/B роутеру.

    Args:
        n_requests: Количество запросов
        delay_ms: Задержка между запросами в миллисекундах
        verbose: Выводить прогресс
        with_ground_truth: Использовать реальные данные с известными метками

    Returns:
        Список словарей с ответами
    """
    results = []
    variants = {"A": 0, "B": 0}
    ground_truth_df = None

    if with_ground_truth:
        ground_truth_df = load_ground_truth_data()
        # Перемешивание индексов для разнообразия
        indices = list(range(len(ground_truth_df)))
        random.shuffle(indices)

    print(f"Симуляция {n_requests} запросов к {BASE_URL}")
    if with_ground_truth:
        print("Режим: Ground Truth (реальные данные с известными метками)")
    else:
        print("Режим: Случайный (синтетические данные)")
    print("=" * 60)

    for i in range(n_requests):
        user_id = f"sim_user_{i:04d}"

        if with_ground_truth:
            features, actual = get_passenger_from_data(ground_truth_df, indices[i % len(indices)])
        else:
            features = generate_random_passenger()
            actual = None

        result = make_prediction(user_id, features)

        # Добавление ground truth к результату
        if actual is not None:
            result["actual"] = actual
            result["correct"] = (result.get("prediction") == actual) if "prediction" in result else None

        results.append(result)

        if "variant" in result:
            variants[result["variant"]] = variants.get(result["variant"], 0) + 1

        if verbose and (i + 1) % 10 == 0:
            print(f"Прогресс: {i + 1}/{n_requests} | A: {variants['A']} | B: {variants['B']}")

        if delay_ms > 0:
            time.sleep(delay_ms / 1000)

    print("=" * 60)
    print(f"Выполнено {n_requests} запросов")
    print(f"Вариант A: {variants['A']} ({variants['A']/n_requests*100:.1f}%)")
    print(f"Вариант B: {variants['B']} ({variants['B']/n_requests*100:.1f}%)")

    # Если режим ground truth, рассчитать и показать accuracy по вариантам
    if with_ground_truth:
        save_ground_truth_results(results)
        print_quality_metrics(results)

    return results


def save_ground_truth_results(results: List[Dict]) -> str:
    """Сохранение результатов ground truth в CSV для анализа."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(OUTPUT_DIR, f"ab_ground_truth_{timestamp}.csv")

    rows = []
    for r in results:
        rows.append({
            "user_id": r.get("user_id"),
            "variant": r.get("variant"),
            "prediction": r.get("prediction"),
            "actual": r.get("actual"),
            "correct": r.get("correct"),
            "latency_ms": r.get("response_time_ms"),
            "model_version": r.get("model_info", {}).get("version") if r.get("model_info") else None,
            "timestamp": datetime.now().isoformat()
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"\nРезультаты ground truth сохранены в: {output_path}")
    return output_path


def print_quality_metrics(results: List[Dict]):
    """Вывод accuracy и других метрик качества по вариантам."""
    print("\n" + "=" * 60)
    print("МЕТРИКИ КАЧЕСТВА (Оценка Ground Truth)")
    print("=" * 60)

    for variant in ["A", "B"]:
        variant_results = [r for r in results if r.get("variant") == variant and r.get("correct") is not None]

        if not variant_results:
            print(f"\nВариант {variant}: Нет предсказаний с ground truth")
            continue

        total = len(variant_results)
        correct = sum(1 for r in variant_results if r.get("correct"))
        accuracy = correct / total if total > 0 else 0

        # Расчёт статистики latency (API возвращает response_time_ms)
        latencies = [r.get("response_time_ms", 0) for r in variant_results if r.get("response_time_ms")]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0

        print(f"\nВариант {variant}:")
        print(f"  Выборка:     {total}")
        print(f"  Правильных:  {correct}")
        print(f"  Accuracy:    {accuracy:.2%}")
        print(f"  Ср. Latency: {avg_latency:.1f}мс")


def check_api_health() -> bool:
    """Проверка работоспособности Flask API."""
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def get_current_stats() -> Dict:
    """Получение текущей статистики из API."""
    try:
        response = requests.get(f"{BASE_URL}/stats", timeout=5)
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Симуляция A/B трафика")
    parser.add_argument(
        "-n", "--requests",
        type=int,
        default=100,
        help="Количество запросов для симуляции"
    )
    parser.add_argument(
        "-d", "--delay",
        type=int,
        default=50,
        help="Задержка между запросами (мс)"
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Только показать текущую статистику, без симуляции"
    )
    parser.add_argument(
        "--with-ground-truth",
        action="store_true",
        help="Использовать реальные данные Titanic с известными метками"
    )

    args = parser.parse_args()

    # Проверка состояния API
    print("Проверка состояния API...")
    if not check_api_health():
        print(f"ОШИБКА: Flask API недоступен по адресу {BASE_URL}")
        print("Сначала запустите Flask сервер:")
        print("  python app/flask_app.py")
        sys.exit(1)

    print("API работает!")

    if args.stats_only:
        print("\nТекущая статистика:")
        stats = get_current_stats()
        print(json.dumps(stats, indent=2))
    else:
        # Симуляция трафика
        results = simulate_traffic(
            n_requests=args.requests,
            delay_ms=args.delay,
            with_ground_truth=args.with_ground_truth
        )

        # Показать финальную статистику
        print("\nФинальная статистика:")
        stats = get_current_stats()
        print(json.dumps(stats, indent=2))
