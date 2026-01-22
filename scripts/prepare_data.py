"""
Скрипт подготовки данных

Загружает датасет Titanic и подготавливает разбиение на обучающие/текущие данные
для демонстрации мониторинга дрифта.
"""

import os
import pandas as pd
import numpy as np
from typing import Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def download_titanic_data() -> pd.DataFrame:
    """
    Загрузка датасета Titanic из seaborn или создание синтетических данных.

    Returns:
        DataFrame с данными Titanic
    """
    try:
        import seaborn as sns
        df = sns.load_dataset("titanic")

        # Переименование колонок в стандартный формат Titanic
        df = df.rename(columns={
            "survived": "Survived",
            "pclass": "Pclass",
            "sex": "Sex",
            "age": "Age",
            "sibsp": "SibSp",
            "parch": "Parch",
            "fare": "Fare",
            "embarked": "Embarked",
            "class": "Class",
            "who": "Who",
            "adult_male": "AdultMale",
            "deck": "Deck",
            "embark_town": "EmbarkTown",
            "alive": "Alive",
            "alone": "Alone"
        })

        print(f"Загружен датасет Titanic: {len(df)} строк")
        return df

    except ImportError:
        print("Seaborn недоступен, создаём синтетические данные")
        return create_synthetic_titanic_data()


def create_synthetic_titanic_data(n_samples: int = 891) -> pd.DataFrame:
    """
    Создание синтетического датасета, похожего на Titanic.

    Args:
        n_samples: Количество образцов для генерации

    Returns:
        DataFrame с синтетическими данными Titanic
    """
    np.random.seed(42)

    # Распределения на основе реальных данных Titanic
    pclass = np.random.choice([1, 2, 3], size=n_samples, p=[0.24, 0.21, 0.55])
    sex = np.random.choice(["male", "female"], size=n_samples, p=[0.65, 0.35])
    age = np.clip(np.random.normal(30, 14, n_samples), 0.5, 80)
    sibsp = np.random.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.68, 0.23, 0.05, 0.02, 0.02])
    parch = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.76, 0.13, 0.09, 0.02])
    fare = np.abs(np.random.exponential(33, n_samples))
    embarked = np.random.choice(["S", "C", "Q"], size=n_samples, p=[0.72, 0.19, 0.09])

    # Вероятность выживания на основе признаков
    survival_prob = np.zeros(n_samples)
    survival_prob += (pclass == 1) * 0.25
    survival_prob += (pclass == 2) * 0.15
    survival_prob += (sex == "female") * 0.35
    survival_prob += (age < 16) * 0.15
    survival_prob += np.random.uniform(0, 0.1, n_samples)
    survival_prob = np.clip(survival_prob, 0, 1)

    survived = (np.random.uniform(0, 1, n_samples) < survival_prob).astype(int)

    df = pd.DataFrame({
        "Survived": survived,
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked
    })

    return df


def introduce_drift(
    df: pd.DataFrame,
    drift_columns: list = None,
    drift_magnitude: float = 0.5
) -> pd.DataFrame:
    """
    Внесение искусственного дрифта в данные.

    Args:
        df: Исходный DataFrame
        drift_columns: Колонки для дрифта (если None, выбор случайный)
        drift_magnitude: Величина сдвига распределений

    Returns:
        DataFrame с дрифтом
    """
    df_drifted = df.copy()

    if drift_columns is None:
        # По умолчанию: дрифт Age и Fare
        drift_columns = ["Age", "Fare"]

    for col in drift_columns:
        if col in df_drifted.columns:
            if df_drifted[col].dtype in [np.float64, np.int64]:
                # Сдвиг числовых колонок
                std = df_drifted[col].std()
                df_drifted[col] = df_drifted[col] + (std * drift_magnitude)
                print(f"Добавлен дрифт к {col}: +{std * drift_magnitude:.2f}")

    # Опционально: изменение распределения категориальных признаков
    if "Embarked" in df_drifted.columns:
        # Сдвиг распределения Embarked
        mask = np.random.random(len(df_drifted)) < 0.2
        df_drifted.loc[mask, "Embarked"] = np.random.choice(["C", "Q"], size=mask.sum())
        print("Добавлен дрифт к распределению Embarked")

    return df_drifted


def prepare_train_current_split(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    add_drift: bool = True,
    drift_magnitude: float = 0.5
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Разделение данных на обучающие и текущие (с опциональным дрифтом).

    Args:
        df: Полный датасет
        train_ratio: Доля обучающих данных
        add_drift: Добавлять ли дрифт в текущие данные
        drift_magnitude: Величина дрифта, если добавляется

    Returns:
        Кортеж (train_df, current_df)
    """
    # Перемешивание данных
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Разделение
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    current_df = df.iloc[split_idx:].copy()

    # Добавление дрифта в текущие данные, если требуется
    if add_drift:
        current_df = introduce_drift(
            current_df,
            drift_columns=["Age", "Fare"],
            drift_magnitude=drift_magnitude
        )

    return train_df, current_df


def main():
    """Основная функция подготовки всех файлов данных."""
    print("=" * 60)
    print("ПОДГОТОВКА ДАННЫХ")
    print("=" * 60)

    # Создание директории данных
    os.makedirs(DATA_DIR, exist_ok=True)

    # Загрузка/создание данных Titanic
    print("\n1. Загрузка датасета Titanic...")
    full_df = download_titanic_data()

    # Сохранение полного датасета
    full_path = os.path.join(DATA_DIR, "titanic_full.csv")
    full_df.to_csv(full_path, index=False)
    print(f"Сохранён полный датасет в: {full_path}")

    # Подготовка разделения train/current с дрифтом
    print("\n2. Подготовка разделения train/current с дрифтом...")
    train_df, current_df = prepare_train_current_split(
        full_df,
        train_ratio=0.7,
        add_drift=True,
        drift_magnitude=0.6  # Заметный дрифт
    )

    # Сохранение обучающих данных
    train_path = os.path.join(DATA_DIR, "train_data.csv")
    train_df.to_csv(train_path, index=False)
    print(f"Сохранены обучающие данные в: {train_path} ({len(train_df)} строк)")

    # Сохранение текущих данных (с дрифтом)
    current_path = os.path.join(DATA_DIR, "current_data.csv")
    current_df.to_csv(current_path, index=False)
    print(f"Сохранены текущие данные в: {current_path} ({len(current_df)} строк)")

    # Также создаём версию без дрифта для сравнения
    print("\n3. Подготовка версии без дрифта...")
    train_df_no_drift, current_df_no_drift = prepare_train_current_split(
        full_df,
        train_ratio=0.7,
        add_drift=False
    )

    no_drift_path = os.path.join(DATA_DIR, "current_data_no_drift.csv")
    current_df_no_drift.to_csv(no_drift_path, index=False)
    print(f"Сохранены данные без дрифта в: {no_drift_path}")

    # Вывод сводки
    print("\n" + "=" * 60)
    print("СВОДКА ПО ДАННЫМ")
    print("=" * 60)
    print(f"Полный датасет: {len(full_df)} строк")
    print(f"Обучающие данные: {len(train_df)} строк")
    print(f"Текущие данные (с дрифтом): {len(current_df)} строк")
    print(f"\nПризнаки: {list(train_df.columns)}")
    print(f"Целевая переменная: Survived")

    # Показать сравнение дрифта
    print("\n" + "=" * 60)
    print("СРАВНЕНИЕ ДРИФТА")
    print("=" * 60)
    for col in ["Age", "Fare"]:
        if col in train_df.columns:
            print(f"\n{col}:")
            print(f"  Среднее train: {train_df[col].mean():.2f}")
            print(f"  Среднее current: {current_df[col].mean():.2f}")
            print(f"  Разница: {current_df[col].mean() - train_df[col].mean():.2f}")


if __name__ == "__main__":
    main()
