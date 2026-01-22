"""
Модуль детекции дрифта данных

Реализует PSI (Population Stability Index) и KS-тест для обнаружения дрифта.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Tuple, List, Optional
import os
from dotenv import load_dotenv

load_dotenv()

PSI_BINS = int(os.getenv("PSI_BINS", 10))
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", 0.2))


def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = PSI_BINS
) -> float:
    """
    Расчёт Population Stability Index (PSI) для одного признака.

    PSI < 0.1: Нет значительного дрифта
    0.1 <= PSI < 0.2: Умеренный дрифт
    PSI >= 0.2: Значительный дрифт

    Args:
        expected: Эталонное/обучающее распределение
        actual: Текущее/продакшн распределение
        bins: Количество бинов для дискретизации

    Returns:
        Значение PSI
    """
    # Обработка граничных случаев
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    # Создание бинов на основе эталонного распределения
    min_val = min(expected.min(), actual.min())
    max_val = max(expected.max(), actual.max())

    # Добавление малого epsilon для избежания граничных проблем
    eps = 1e-10
    breakpoints = np.linspace(min_val - eps, max_val + eps, bins + 1)

    # Расчёт распределений
    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    # Конвертация в проценты
    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    # Замена нулей малым значением для избежания деления на ноль
    expected_pct = np.where(expected_pct == 0, eps, expected_pct)
    actual_pct = np.where(actual_pct == 0, eps, actual_pct)

    # Расчёт PSI
    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))

    return float(psi)


def calculate_ks_statistic(
    expected: np.ndarray,
    actual: np.ndarray
) -> Tuple[float, float]:
    """
    Расчёт статистики Колмогорова-Смирнова для одного признака.

    Args:
        expected: Эталонное/обучающее распределение
        actual: Текущее/продакшн распределение

    Returns:
        Кортеж (KS статистика, p-value)
    """
    if len(expected) == 0 or len(actual) == 0:
        return 0.0, 1.0

    ks_stat, p_value = stats.ks_2samp(expected, actual)
    return float(ks_stat), float(p_value)


def calculate_mean_drift(
    expected: np.ndarray,
    actual: np.ndarray
) -> float:
    """
    Расчёт относительного изменения среднего.

    Args:
        expected: Эталонное/обучающее распределение
        actual: Текущее/продакшн распределение

    Returns:
        Относительное изменение среднего (абсолютное значение)
    """
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    expected_mean = np.mean(expected)
    actual_mean = np.mean(actual)

    if expected_mean == 0:
        return abs(actual_mean)

    return abs((actual_mean - expected_mean) / expected_mean)


def calculate_categorical_psi(
    expected: pd.Series,
    actual: pd.Series
) -> float:
    """
    Расчёт PSI для категориальных признаков на основе частотного распределения.

    Args:
        expected: Эталонная/обучающая категориальная серия
        actual: Текущая/продакшн категориальная серия

    Returns:
        Значение PSI для категориального признака
    """
    eps = 1e-10

    # Получение всех уникальных категорий из обоих датасетов
    all_categories = set(expected.dropna().unique()) | set(actual.dropna().unique())

    # Расчёт частотных распределений
    expected_counts = expected.value_counts(normalize=True)
    actual_counts = actual.value_counts(normalize=True)

    psi = 0.0
    for cat in all_categories:
        expected_pct = expected_counts.get(cat, eps)
        actual_pct = actual_counts.get(cat, eps)

        # Гарантия отсутствия нулей
        expected_pct = max(expected_pct, eps)
        actual_pct = max(actual_pct, eps)

        psi += (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)

    return float(psi)


def calculate_chi_square_drift(
    expected: pd.Series,
    actual: pd.Series
) -> Tuple[float, float]:
    """
    Расчёт хи-квадрат теста для категориального дрифта.

    Args:
        expected: Эталонная/обучающая категориальная серия
        actual: Текущая/продакшн категориальная серия

    Returns:
        Кортеж (хи-квадрат статистика, p-value)
    """
    # Получение всех категорий
    all_categories = list(set(expected.dropna().unique()) | set(actual.dropna().unique()))

    # Подсчёт частот
    expected_counts = expected.value_counts()
    actual_counts = actual.value_counts()

    # Построение таблицы сопряжённости
    expected_freq = [expected_counts.get(cat, 0) for cat in all_categories]
    actual_freq = [actual_counts.get(cat, 0) for cat in all_categories]

    # Хи-квадрат тест
    try:
        contingency = np.array([expected_freq, actual_freq])
        chi2, p_value, dof, _ = stats.chi2_contingency(contingency)
        return float(chi2), float(p_value)
    except Exception:
        return 0.0, 1.0


def calculate_feature_drift(
    train_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None
) -> Dict[str, Dict[str, float]]:
    """
    Расчёт метрик дрифта для каждого признака (числового и категориального).

    Args:
        train_df: Обучающий/эталонный DataFrame
        current_df: Текущий/продакшн DataFrame
        numeric_features: Список числовых признаков для анализа (если None, автоопределение)
        categorical_features: Список категориальных признаков (если None, автоопределение)

    Returns:
        Словарь с метриками дрифта по каждому признаку
    """
    results = {}

    # Автоопределение числовых признаков
    if numeric_features is None:
        numeric_features = train_df.select_dtypes(include=[np.number]).columns.tolist()

    # Автоопределение категориальных признаков
    if categorical_features is None:
        categorical_features = train_df.select_dtypes(include=['object', 'category']).columns.tolist()

    # Обработка числовых признаков
    common_numeric = [f for f in numeric_features
                      if f in train_df.columns and f in current_df.columns]

    for feature in common_numeric:
        train_values = train_df[feature].dropna().values
        current_values = current_df[feature].dropna().values

        psi = calculate_psi(train_values, current_values)
        ks_stat, ks_pvalue = calculate_ks_statistic(train_values, current_values)
        mean_drift = calculate_mean_drift(train_values, current_values)

        results[feature] = {
            "type": "numeric",
            "psi": psi,
            "ks_statistic": ks_stat,
            "ks_pvalue": ks_pvalue,
            "mean_drift": mean_drift,
            "has_drift": psi >= DRIFT_THRESHOLD
        }

    # Обработка категориальных признаков
    common_categorical = [f for f in categorical_features
                          if f in train_df.columns and f in current_df.columns]

    for feature in common_categorical:
        train_series = train_df[feature].dropna()
        current_series = current_df[feature].dropna()

        psi = calculate_categorical_psi(train_series, current_series)
        chi2_stat, chi2_pvalue = calculate_chi_square_drift(train_series, current_series)

        results[feature] = {
            "type": "categorical",
            "psi": psi,
            "chi2_statistic": chi2_stat,
            "chi2_pvalue": chi2_pvalue,
            "has_drift": psi >= DRIFT_THRESHOLD
        }

    return results


def calculate_overall_drift(
    train_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_features: Optional[List[str]] = None,
    method: str = "max_psi"
) -> Tuple[float, Dict[str, Dict[str, float]]]:
    """
    Расчёт общего показателя дрифта и дрифта по признакам.

    Args:
        train_df: Обучающий/эталонный DataFrame
        current_df: Текущий/продакшн DataFrame
        numeric_features: Список числовых признаков для анализа
        method: Метод агрегации показателей дрифта:
            - "max_psi": Максимальный PSI по признакам
            - "mean_psi": Средний PSI по признакам
            - "weighted_psi": Взвешенный средний PSI

    Returns:
        Кортеж (общий_показатель_дрифта, словарь_дрифта_по_признакам)
    """
    feature_drift = calculate_feature_drift(train_df, current_df, numeric_features)

    if not feature_drift:
        return 0.0, {}

    psi_values = [v["psi"] for v in feature_drift.values()]

    if method == "max_psi":
        overall_drift = max(psi_values)
    elif method == "mean_psi":
        overall_drift = np.mean(psi_values)
    elif method == "weighted_psi":
        # Взвешивание по важности признаков (если доступно) или равные веса
        overall_drift = np.mean(psi_values)
    else:
        overall_drift = max(psi_values)

    return float(overall_drift), feature_drift


def check_drift(
    train_df: pd.DataFrame,
    current_df: pd.DataFrame,
    threshold: float = DRIFT_THRESHOLD,
    numeric_features: Optional[List[str]] = None
) -> Tuple[bool, float, Dict[str, Dict[str, float]]]:
    """
    Основная функция проверки превышения порога дрифта.

    Args:
        train_df: Обучающий/эталонный DataFrame
        current_df: Текущий/продакшн DataFrame
        threshold: Порог дрифта для срабатывания
        numeric_features: Список числовых признаков для анализа

    Returns:
        Кортеж (дрифт_обнаружен, общий_показатель_дрифта, дрифт_по_признакам)
    """
    overall_drift, feature_drift = calculate_overall_drift(
        train_df, current_df, numeric_features
    )

    drift_detected = overall_drift >= threshold

    return drift_detected, overall_drift, feature_drift


def generate_drift_report(
    train_df: pd.DataFrame,
    current_df: pd.DataFrame,
    threshold: float = DRIFT_THRESHOLD
) -> str:
    """
    Генерация человекочитаемого отчёта о дрифте.

    Args:
        train_df: Обучающий/эталонный DataFrame
        current_df: Текущий/продакшн DataFrame
        threshold: Порог дрифта

    Returns:
        Отформатированная строка отчёта
    """
    drift_detected, overall_drift, feature_drift = check_drift(
        train_df, current_df, threshold
    )

    report_lines = [
        "=" * 60,
        "ОТЧЁТ О ДРИФТЕ ДАННЫХ",
        "=" * 60,
        f"Порог: {threshold}",
        f"Общий показатель дрифта: {overall_drift:.4f}",
        f"Дрифт обнаружен: {'ДА' if drift_detected else 'НЕТ'}",
        "",
        "Анализ по признакам:",
        "-" * 60,
    ]

    for feature, metrics in feature_drift.items():
        status = "ДРИФТ" if metrics["has_drift"] else "ОК"
        feature_type = metrics.get("type", "numeric")

        if feature_type == "categorical":
            report_lines.append(
                f"  {feature} (кат):"
                f" PSI={metrics['psi']:.4f}"
                f" Chi2={metrics.get('chi2_statistic', 0):.4f}"
                f" (p={metrics.get('chi2_pvalue', 1):.4f})"
                f" [{status}]"
            )
        else:
            report_lines.append(
                f"  {feature}:"
                f" PSI={metrics['psi']:.4f}"
                f" KS={metrics.get('ks_statistic', 0):.4f}"
                f" (p={metrics.get('ks_pvalue', 1):.4f})"
                f" [{status}]"
            )

    report_lines.append("=" * 60)

    return "\n".join(report_lines)


if __name__ == "__main__":
    # Тест с демо-данными
    np.random.seed(42)

    # Создание демо DataFrame
    train_data = pd.DataFrame({
        "feature1": np.random.normal(0, 1, 1000),
        "feature2": np.random.normal(5, 2, 1000),
        "feature3": np.random.exponential(1, 1000)
    })

    # Текущие данные с дрифтом в feature2
    current_data = pd.DataFrame({
        "feature1": np.random.normal(0, 1, 500),
        "feature2": np.random.normal(6, 2.5, 500),  # Дрифт
        "feature3": np.random.exponential(1, 500)
    })

    print(generate_drift_report(train_data, current_data))
