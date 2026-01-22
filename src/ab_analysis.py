"""
Модуль анализа A/B тестов

Предоставляет статистический анализ результатов A/B тестирования:
- Сравнение ML метрик (accuracy, precision, recall, F1, AUC)
- Проверка статистической значимости (t-test, chi-square)
- Анализ бизнес-метрик
- Автоматическое принятие решений
"""

import os
import sys
import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Any, Optional, Tuple, List
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS_PATH = os.path.join(PROJECT_ROOT, os.getenv("LOGS_PATH", "logs/predictions.csv"))
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "titanic_classifier")

# Пороги статистической значимости
ALPHA = 0.05  # Порог p-value
MIN_SAMPLES_PER_VARIANT = 30  # Минимальное количество образцов для валидного анализа


def load_prediction_logs(
    logs_path: str = LOGS_PATH,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> pd.DataFrame:
    """
    Загрузка логов предсказаний из CSV.

    Args:
        logs_path: Путь к CSV файлу с предсказаниями
        start_date: Опциональный фильтр начальной даты (ISO формат)
        end_date: Опциональный фильтр конечной даты (ISO формат)

    Returns:
        DataFrame с логами предсказаний
    """
    if not os.path.exists(logs_path):
        raise FileNotFoundError(f"Логи не найдены: {logs_path}")

    df = pd.read_csv(logs_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Применение фильтров по дате
    if start_date:
        df = df[df["timestamp"] >= pd.to_datetime(start_date)]

    if end_date:
        df = df[df["timestamp"] <= pd.to_datetime(end_date)]

    return df


def add_ground_truth(
    predictions_df: pd.DataFrame,
    ground_truth_df: pd.DataFrame,
    join_key: str = "user_id"
) -> pd.DataFrame:
    """
    Объединение логов предсказаний с метками ground truth.

    Args:
        predictions_df: DataFrame с предсказаниями
        ground_truth_df: DataFrame с фактическими результатами
        join_key: Колонка для объединения

    Returns:
        Объединённый DataFrame с колонкой 'actual'
    """
    return predictions_df.merge(
        ground_truth_df[[join_key, "actual"]],
        on=join_key,
        how="left"
    )


def calculate_ml_metrics(
    predictions: np.ndarray,
    actuals: np.ndarray,
    probabilities: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Расчёт ML метрик классификации.

    Args:
        predictions: Предсказанные метки
        actuals: Фактические метки
        probabilities: Опциональные вероятности предсказаний

    Returns:
        Словарь метрик
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, roc_auc_score, confusion_matrix
    )

    metrics = {
        "accuracy": accuracy_score(actuals, predictions),
        "precision": precision_score(actuals, predictions, zero_division=0),
        "recall": recall_score(actuals, predictions, zero_division=0),
        "f1": f1_score(actuals, predictions, zero_division=0),
        "samples": len(predictions)
    }

    # Добавление AUC, если доступны вероятности
    if probabilities is not None and len(np.unique(actuals)) > 1:
        try:
            metrics["auc"] = roc_auc_score(actuals, probabilities)
        except ValueError:
            metrics["auc"] = None

    # Добавление матрицы ошибок
    cm = confusion_matrix(actuals, predictions)
    metrics["confusion_matrix"] = cm.tolist()

    return metrics


def perform_ttest(
    group_a: np.ndarray,
    group_b: np.ndarray
) -> Dict[str, float]:
    """
    Выполнение t-теста для независимых выборок.

    Args:
        group_a: Значения для группы A
        group_b: Значения для группы B

    Returns:
        Словарь с t-статистикой, p-value и интерпретацией
    """
    # T-тест Уэлча (не предполагает равенства дисперсий)
    t_stat, p_value = stats.ttest_ind(group_a, group_b, equal_var=False)

    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "significant": p_value < ALPHA,
        "alpha": ALPHA,
        "mean_a": float(np.mean(group_a)),
        "mean_b": float(np.mean(group_b)),
        "std_a": float(np.std(group_a)),
        "std_b": float(np.std(group_b)),
        "effect_size": float((np.mean(group_b) - np.mean(group_a)) / np.std(group_a))
        if np.std(group_a) > 0 else 0
    }


def perform_chi_square(
    successes_a: int,
    total_a: int,
    successes_b: int,
    total_b: int
) -> Dict[str, float]:
    """
    Выполнение хи-квадрат теста для пропорций.

    Args:
        successes_a: Количество успехов в группе A
        total_a: Общее количество образцов в группе A
        successes_b: Количество успехов в группе B
        total_b: Общее количество образцов в группе B

    Returns:
        Словарь с хи-квадрат статистикой, p-value и интерпретацией
    """
    # Таблица сопряжённости
    observed = np.array([
        [successes_a, total_a - successes_a],
        [successes_b, total_b - successes_b]
    ])

    chi2, p_value, dof, expected = stats.chi2_contingency(observed)

    rate_a = successes_a / total_a if total_a > 0 else 0
    rate_b = successes_b / total_b if total_b > 0 else 0

    return {
        "chi2_statistic": float(chi2),
        "p_value": float(p_value),
        "degrees_of_freedom": int(dof),
        "significant": p_value < ALPHA,
        "alpha": ALPHA,
        "rate_a": float(rate_a),
        "rate_b": float(rate_b),
        "rate_difference": float(rate_b - rate_a),
        "relative_improvement": float((rate_b - rate_a) / rate_a * 100) if rate_a > 0 else 0
    }


def calculate_confidence_interval(
    values: np.ndarray,
    confidence: float = 0.95
) -> Tuple[float, float]:
    """
    Расчёт доверительного интервала для среднего.

    Args:
        values: Массив значений
        confidence: Уровень доверия (по умолчанию 95%)

    Returns:
        Кортеж (нижняя_граница, верхняя_граница)
    """
    n = len(values)
    mean = np.mean(values)
    se = stats.sem(values)

    h = se * stats.t.ppf((1 + confidence) / 2, n - 1)

    return float(mean - h), float(mean + h)


def analyze_ab_test(
    logs_path: str = LOGS_PATH,
    ground_truth_path: Optional[str] = None,
    metric: str = "accuracy"
) -> Dict[str, Any]:
    """
    Выполнение комплексного анализа A/B теста.

    Args:
        logs_path: Путь к логам предсказаний
        ground_truth_path: Опциональный путь к CSV с ground truth
        metric: Основная метрика для сравнения

    Returns:
        Словарь с полными результатами анализа
    """
    print("=" * 60)
    print("АНАЛИЗ A/B ТЕСТА")
    print("=" * 60)

    # Загрузка данных
    df = load_prediction_logs(logs_path)
    print(f"Загружено {len(df)} записей предсказаний")

    # Разделение по вариантам
    df_a = df[df["variant"] == "A"]
    df_b = df[df["variant"] == "B"]

    print(f"Вариант A (Production): {len(df_a)} образцов")
    print(f"Вариант B (Staging): {len(df_b)} образцов")

    # Базовая валидация
    if len(df_a) < MIN_SAMPLES_PER_VARIANT or len(df_b) < MIN_SAMPLES_PER_VARIANT:
        return {
            "status": "insufficient_data",
            "message": f"Необходимо минимум {MIN_SAMPLES_PER_VARIANT} образцов на вариант",
            "samples_a": len(df_a),
            "samples_b": len(df_b),
            "sample_sizes": {"total": len(df), "variant_a": len(df_a), "variant_b": len(df_b)},
            "models": {
                "variant_a": df_a["model_version"].iloc[0] if len(df_a) > 0 else None,
                "variant_b": df_b["model_version"].iloc[0] if len(df_b) > 0 else None
            },
            "recommendation": {
                "action": "continue_test",
                "confidence": "low",
                "reasons": [f"Необходимо минимум {MIN_SAMPLES_PER_VARIANT} образцов на вариант"]
            }
        }

    results = {
        "status": "completed",
        "timestamp": datetime.now().isoformat(),
        "sample_sizes": {
            "total": len(df),
            "variant_a": len(df_a),
            "variant_b": len(df_b)
        },
        "models": {
            "variant_a": df_a["model_version"].iloc[0] if len(df_a) > 0 else None,
            "variant_b": df_b["model_version"].iloc[0] if len(df_b) > 0 else None
        }
    }

    # Если доступен ground truth, расчёт ML метрик
    if ground_truth_path and os.path.exists(ground_truth_path):
        gt_df = pd.read_csv(ground_truth_path)
        df = add_ground_truth(df, gt_df)
        df_a = df[df["variant"] == "A"].dropna(subset=["actual"])
        df_b = df[df["variant"] == "B"].dropna(subset=["actual"])

        if len(df_a) > 0 and len(df_b) > 0:
            # Расчёт метрик для каждого варианта
            metrics_a = calculate_ml_metrics(
                df_a["prediction"].values,
                df_a["actual"].values,
                df_a["prediction_proba"].values if "prediction_proba" in df_a else None
            )
            metrics_b = calculate_ml_metrics(
                df_b["prediction"].values,
                df_b["actual"].values,
                df_b["prediction_proba"].values if "prediction_proba" in df_b else None
            )

            results["ml_metrics"] = {
                "variant_a": metrics_a,
                "variant_b": metrics_b,
                "comparison": {
                    k: metrics_b.get(k, 0) - metrics_a.get(k, 0)
                    for k in ["accuracy", "precision", "recall", "f1", "auc"]
                    if k in metrics_a and k in metrics_b
                }
            }

            # Хи-квадрат тест для accuracy
            correct_a = int(np.sum(df_a["prediction"] == df_a["actual"]))
            correct_b = int(np.sum(df_b["prediction"] == df_b["actual"]))

            results["chi_square_test"] = perform_chi_square(
                correct_a, len(df_a),
                correct_b, len(df_b)
            )

    # Анализ времени отклика (всегда доступен)
    results["response_time"] = {
        "ttest": perform_ttest(
            df_a["response_time_ms"].values,
            df_b["response_time_ms"].values
        ),
        "confidence_intervals": {
            "variant_a": calculate_confidence_interval(df_a["response_time_ms"].values),
            "variant_b": calculate_confidence_interval(df_b["response_time_ms"].values)
        }
    }

    # Распределение предсказаний (симуляция бизнес-метрики)
    pred_rate_a = df_a["prediction"].mean()
    pred_rate_b = df_b["prediction"].mean()

    results["prediction_rates"] = {
        "variant_a": float(pred_rate_a),
        "variant_b": float(pred_rate_b),
        "difference": float(pred_rate_b - pred_rate_a)
    }

    # Генерация рекомендации
    results["recommendation"] = generate_recommendation(results)

    return results


def generate_recommendation(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """
    Генерация рекомендации на основе результатов анализа.

    Args:
        analysis: Словарь с результатами анализа

    Returns:
        Словарь с рекомендацией
    """
    recommendation = {
        "action": "continue_test",
        "confidence": "low",
        "reasons": []
    }

    # Проверка ML метрик, если доступны
    if "ml_metrics" in analysis:
        metrics_diff = analysis["ml_metrics"]["comparison"]
        chi_test = analysis.get("chi_square_test", {})

        # B значительно лучше
        if chi_test.get("significant", False) and chi_test.get("rate_b", 0) > chi_test.get("rate_a", 0):
            recommendation["action"] = "promote_staging"
            recommendation["confidence"] = "high"
            recommendation["reasons"].append(
                f"Accuracy варианта B ({chi_test['rate_b']:.2%}) значительно лучше A ({chi_test['rate_a']:.2%})"
            )

        # A значительно лучше
        elif chi_test.get("significant", False) and chi_test.get("rate_a", 0) > chi_test.get("rate_b", 0):
            recommendation["action"] = "keep_production"
            recommendation["confidence"] = "high"
            recommendation["reasons"].append(
                f"Accuracy варианта A ({chi_test['rate_a']:.2%}) значительно лучше B ({chi_test['rate_b']:.2%})"
            )

        # Нет значимой разницы
        elif not chi_test.get("significant", True):
            recommendation["action"] = "continue_test"
            recommendation["reasons"].append(
                f"Значимая разница не обнаружена (p={chi_test.get('p_value', 1):.4f})"
            )

    # Проверка времени отклика
    rt_test = analysis.get("response_time", {}).get("ttest", {})
    if rt_test.get("significant", False):
        if rt_test.get("mean_b", 0) < rt_test.get("mean_a", float("inf")):
            recommendation["reasons"].append(
                f"Вариант B быстрее ({rt_test['mean_b']:.1f}мс vs {rt_test['mean_a']:.1f}мс)"
            )
        else:
            recommendation["reasons"].append(
                f"Вариант A быстрее ({rt_test['mean_a']:.1f}мс vs {rt_test['mean_b']:.1f}мс)"
            )

    return recommendation


def print_analysis_report(analysis: Dict[str, Any]):
    """Вывод форматированного отчёта анализа."""
    print("\n" + "=" * 60)
    print("ОТЧЁТ АНАЛИЗА A/B ТЕСТА")
    print("=" * 60)

    print(f"\nВремя: {analysis.get('timestamp', 'Н/Д')}")
    print(f"Статус: {analysis.get('status', 'Н/Д')}")

    # Размеры выборок
    samples = analysis.get("sample_sizes", {})
    print(f"\nРазмеры выборок:")
    print(f"  Всего: {samples.get('total', 0)}")
    print(f"  Вариант A (Production): {samples.get('variant_a', 0)}")
    print(f"  Вариант B (Staging): {samples.get('variant_b', 0)}")

    # Модели
    models = analysis.get("models", {})
    print(f"\nВерсии моделей:")
    print(f"  Вариант A: v{models.get('variant_a', 'Н/Д')}")
    print(f"  Вариант B: v{models.get('variant_b', 'Н/Д')}")

    # ML Метрики
    if "ml_metrics" in analysis:
        print("\nML Метрики:")
        for variant in ["variant_a", "variant_b"]:
            metrics = analysis["ml_metrics"].get(variant, {})
            label = "A (Production)" if variant == "variant_a" else "B (Staging)"
            print(f"  {label}:")
            print(f"    Accuracy:  {metrics.get('accuracy', 0):.4f}")
            print(f"    Precision: {metrics.get('precision', 0):.4f}")
            print(f"    Recall:    {metrics.get('recall', 0):.4f}")
            print(f"    F1:        {metrics.get('f1', 0):.4f}")
            if metrics.get("auc"):
                print(f"    AUC:       {metrics.get('auc'):.4f}")

        print("\n  Сравнение (B - A):")
        for metric, diff in analysis["ml_metrics"].get("comparison", {}).items():
            if diff is not None:
                sign = "+" if diff > 0 else ""
                print(f"    {metric}: {sign}{diff:.4f}")

    # Хи-квадрат тест
    if "chi_square_test" in analysis:
        chi = analysis["chi_square_test"]
        print(f"\nХи-квадрат тест (Accuracy):")
        print(f"  Статистика Chi²: {chi.get('chi2_statistic', 0):.4f}")
        print(f"  P-value: {chi.get('p_value', 1):.6f}")
        print(f"  Значимо: {'ДА' if chi.get('significant') else 'НЕТ'} (α={chi.get('alpha', 0.05)})")
        print(f"  Rate A: {chi.get('rate_a', 0):.2%}")
        print(f"  Rate B: {chi.get('rate_b', 0):.2%}")
        print(f"  Относительное улучшение: {chi.get('relative_improvement', 0):+.2f}%")

    # Время отклика
    if "response_time" in analysis:
        rt = analysis["response_time"]["ttest"]
        print(f"\nАнализ времени отклика:")
        print(f"  Среднее A: {rt.get('mean_a', 0):.2f}мс (±{rt.get('std_a', 0):.2f})")
        print(f"  Среднее B: {rt.get('mean_b', 0):.2f}мс (±{rt.get('std_b', 0):.2f})")
        print(f"  P-value: {rt.get('p_value', 1):.6f}")
        print(f"  Значимо: {'ДА' if rt.get('significant') else 'НЕТ'}")

    # Рекомендация
    rec = analysis.get("recommendation", {})
    print(f"\n{'=' * 60}")
    print("РЕКОМЕНДАЦИЯ")
    print("=" * 60)
    print(f"  Действие: {rec.get('action', 'Н/Д').upper()}")
    print(f"  Уверенность: {rec.get('confidence', 'Н/Д').upper()}")
    print(f"  Причины:")
    for reason in rec.get("reasons", []):
        print(f"    - {reason}")

    print("=" * 60)


def auto_promote_if_significant(
    analysis: Dict[str, Any],
    dry_run: bool = True
) -> Dict[str, Any]:
    """
    Автоматическое продвижение Staging в Production, если анализ рекомендует.

    Args:
        analysis: Словарь с результатами анализа
        dry_run: Если True, только симуляция продвижения

    Returns:
        Словарь с результатом продвижения
    """
    recommendation = analysis.get("recommendation", {})

    if recommendation.get("action") != "promote_staging":
        return {
            "promoted": False,
            "reason": f"Рекомендация '{recommendation.get('action')}', а не 'promote_staging'"
        }

    if recommendation.get("confidence") != "high":
        return {
            "promoted": False,
            "reason": f"Уверенность '{recommendation.get('confidence')}', а не 'high'"
        }

    if dry_run:
        return {
            "promoted": False,
            "dry_run": True,
            "would_promote": True,
            "reason": "Тестовый запуск - было бы выполнено продвижение Staging в Production"
        }

    # Фактическое продвижение модели
    try:
        from src.mlflow_utils import promote_staging_to_production

        result = promote_staging_to_production(MLFLOW_MODEL_NAME)

        return {
            "promoted": True,
            "result": result,
            "reason": "Успешное продвижение Staging в Production на основе результатов A/B теста"
        }

    except Exception as e:
        return {
            "promoted": False,
            "error": str(e),
            "reason": f"Ошибка продвижения: {e}"
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Анализ A/B теста")
    parser.add_argument(
        "--logs-path",
        type=str,
        default=LOGS_PATH,
        help="Путь к логам предсказаний"
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=None,
        help="Путь к CSV с ground truth"
    )
    parser.add_argument(
        "--auto-promote",
        action="store_true",
        help="Автоматически продвигать при значимости"
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        default=False,
        help="Фактически выполнить продвижение (по умолчанию тестовый запуск)"
    )

    args = parser.parse_args()

    try:
        analysis = analyze_ab_test(
            logs_path=args.logs_path,
            ground_truth_path=args.ground_truth
        )

        print_analysis_report(analysis)

        if args.auto_promote:
            print("\n" + "=" * 60)
            print("ПРОВЕРКА АВТО-ПРОДВИЖЕНИЯ")
            print("=" * 60)
            promotion_result = auto_promote_if_significant(
                analysis,
                dry_run=not args.execute  # Флаг --execute отключает тестовый режим
            )
            print(f"Результат: {promotion_result}")

    except FileNotFoundError as e:
        print(f"Ошибка: {e}")
        print("Логи предсказаний не найдены. Сначала запустите Flask приложение и выполните несколько предсказаний.")
