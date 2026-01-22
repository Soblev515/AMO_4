# AVTM — Automated ML Pipeline with Drift Monitoring

MLOps-система для автоматического мониторинга data drift, переобучения моделей через PyCaret AutoML, версионирования в MLflow Model Registry и A/B тестирования в production.

## Описание проекта

Проект демонстрирует полный цикл MLOps на примере задачи классификации (датасет Titanic):

1. **Мониторинг дрифта данных** — система отслеживает изменения в распределении входных данных с помощью метрик PSI и KS-теста
2. **Автоматическое переобучение** — при обнаружении значительного дрифта Airflow запускает пайплайн переобучения через PyCaret
3. **Версионирование моделей** — все модели регистрируются в MLflow с метриками, параметрами и артефактами
4. **A/B тестирование** — новая модель (Staging) тестируется на части трафика перед продвижением в Production
5. **Статистический анализ** — chi-square и t-тесты для принятия решения о продвижении модели

### Архитектура системы

```
┌─────────────────────────────────────────────────────────────────┐
│                        Airflow DAG                               │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────────┐  │
│  │  Загрузка │──▶│  Расчёт  │──▶│ Ветвление│──▶│ Переобучение │  │
│  │  данных   │   │  дрифта  │   │          │   │   PyCaret    │  │
│  └──────────┘   └──────────┘   └──────────┘   └──────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                                        │
                                                        ▼
┌─────────────────────────────────────────────────────────────────┐
│                      MLflow Model Registry                       │
│                                                                  │
│   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│   │   v1        │    │   v2        │    │   v3        │         │
│   │ (Archived)  │    │ (Production)│    │  (Staging)  │         │
│   └─────────────┘    └─────────────┘    └─────────────┘         │
└─────────────────────────────────────────────────────────────────┘
                              │                   │
                              ▼                   ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Flask A/B Router                            │
│                                                                  │
│                    ┌─────────────────┐                          │
│    Входящий ──────▶│   Роутинг по    │                          │
│    запрос          │    user_id      │                          │
│                    └─────────────────┘                          │
│                           │                                      │
│              ┌────────────┴────────────┐                        │
│              ▼                         ▼                        │
│     ┌─────────────────┐      ┌─────────────────┐               │
│     │  Production 70% │      │   Staging 30%   │               │
│     └─────────────────┘      └─────────────────┘               │
└─────────────────────────────────────────────────────────────────┘
```

## Структура проекта

```
AVTM/
├── dags/                          # Airflow DAG
│   └── drift_retrain_dag.py       # DAG мониторинга дрифта и переобучения
├── src/                           # Исходный код
│   ├── drift.py                   # Расчёт метрик дрифта (PSI, KS-тест)
│   ├── retrain.py                 # PyCaret AutoML переобучение
│   ├── mlflow_utils.py            # Утилиты MLflow Registry
│   └── ab_analysis.py             # Статистический анализ A/B теста
├── app/                           # Flask API
│   └── flask_app.py               # A/B роутер с логированием
├── scripts/                       # Вспомогательные скрипты
│   ├── prepare_data.py            # Подготовка данных Titanic
│   ├── init_production_model.py   # Инициализация первой модели
│   └── simulate_ab_traffic.py     # Симуляция трафика для тестирования
├── data/                          # Данные
│   ├── train_data.csv             # Обучающие данные
│   ├── current_data.csv           # Текущие данные (с дрифтом)
│   └── titanic_full.csv           # Полный датасет для ground truth
├── models/                        # Локальные артефакты моделей
├── logs/                          # Логи предсказаний
│   └── predictions.csv            # CSV с логами A/B теста
├── docker-compose.yml             # Docker Compose для всех сервисов
├── Dockerfile.flask               # Dockerfile для Flask
├── requirements.txt               # Python зависимости
├── .env                           # Конфигурация
└── README.md                      # Документация
```

## Требования

- Python 3.9, 3.10 или 3.11 (PyCaret не поддерживает Python 3.12)
- Docker и Docker Compose (для контейнеризированного запуска)

## Установка и запуск

### Вариант 1: Локальный запуск

#### Шаг 1. Установка зависимостей

```bash
cd AVTM

# Создание виртуального окружения
python3.11 -m venv venv
source venv/bin/activate

# Установка зависимостей
pip install -r requirements.txt

# Копирование конфигурации
cp .env.example .env
```

#### Шаг 2. Подготовка данных

```bash
python scripts/prepare_data.py
```

Скрипт создаст:
- `data/titanic_full.csv` — полный датасет Titanic
- `data/train_data.csv` — обучающие данные (70%)
- `data/current_data.csv` — текущие данные с искусственным дрифтом (30%)

#### Шаг 3. Запуск MLflow

В отдельном терминале:

```bash
mlflow server --host 0.0.0.0 --port 5000
```

MLflow UI доступен по адресу http://localhost:5000

#### Шаг 4. Обучение и регистрация первой модели

```bash
python scripts/init_production_model.py
```

Скрипт обучит модель через PyCaret и установит её как Production в MLflow Registry.

#### Шаг 5. Запуск Flask A/B сервера

В отдельном терминале:

```bash
python app/flask_app.py
```

API доступен по адресу http://localhost:5001

### Вариант 2: Запуск через Docker Compose

```bash
# Установка UID для Airflow
echo "AIRFLOW_UID=$(id -u)" >> .env

# Запуск всех сервисов
docker compose up -d

# Проверка статуса
docker compose ps
```

Доступные сервисы:
- **Airflow UI**: http://localhost:8080 (логин: airflow, пароль: airflow)
- **MLflow UI**: http://localhost:5000
- **Flask API**: http://localhost:5001

## Использование системы

### Отправка запроса на предсказание

```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user123",
    "features": {
      "Pclass": 3,
      "Sex": "male",
      "Age": 25,
      "SibSp": 0,
      "Parch": 0,
      "Fare": 7.25,
      "Embarked": "S"
    }
  }'
```

Ответ содержит:
- `variant` — A (Production) или B (Staging)
- `prediction` — предсказание модели (0 или 1)
- `model_info` — информация о версии использованной модели

### Симуляция трафика с оценкой качества

```bash
# Симуляция 100 запросов с ground truth для оценки accuracy
python scripts/simulate_ab_traffic.py -n 100 --with-ground-truth
```

Результат покажет accuracy каждого варианта на реальных данных.

### Просмотр статистики A/B теста

```bash
curl http://localhost:5001/stats
```

### Проверка дрифта данных

```bash
python -c "
from src.drift import generate_drift_report
import pandas as pd

train = pd.read_csv('data/train_data.csv')
current = pd.read_csv('data/current_data.csv')
print(generate_drift_report(train, current))
"
```

### Ручное переобучение модели

```bash
python src/retrain.py --data-path data/current_data.csv --drift-score 0.25
```

### Анализ результатов A/B теста

```bash
python src/ab_analysis.py
```

## Компоненты системы

### Мониторинг дрифта данных

Модуль `src/drift.py` реализует детекцию дрифта через:

- **PSI (Population Stability Index)** — основная метрика для числовых признаков
- **KS-тест (Колмогорова-Смирнова)** — статистический тест распределений
- **Chi-square тест** — для категориальных признаков

Пороги PSI:
- `< 0.1` — дрифт отсутствует
- `0.1 - 0.2` — умеренный дрифт
- `> 0.2` — значительный дрифт (запуск переобучения)

### PyCaret AutoML

Модуль `src/retrain.py` использует PyCaret для автоматического подбора лучшей модели:

- Сравнение нескольких алгоритмов через `compare_models()`
- Логирование всех экспериментов в MLflow (`log_experiment=True`)
- Сохранение полной таблицы сравнения как артефакта
- Регистрация лучшей модели в MLflow Model Registry

### MLflow Model Registry

Модуль `src/mlflow_utils.py` обеспечивает:

- Регистрацию моделей с версионированием
- Переходы между стадиями (None → Staging → Production → Archived)
- Загрузку моделей по стадии для A/B роутера
- Сравнение метрик между версиями

### Airflow DAG

DAG `dags/drift_retrain_dag.py` выполняет ежедневно:

1. Загрузка обучающих и текущих данных
2. Расчёт метрик дрифта
3. Ветвление: если дрифт > порога — переобучение, иначе — пропуск
4. Переобучение через PyCaret (при необходимости)
5. Регистрация новой модели в Staging

### Flask A/B Router

Модуль `app/flask_app.py` реализует:

- Роутинг трафика между Production (70%) и Staging (30%)
- Консистентный роутинг по user_id (один пользователь всегда получает один вариант)
- Логирование всех предсказаний с версией модели
- Эндпоинты для конфигурации и статистики

### Статистический анализ A/B

Модуль `src/ab_analysis.py` предоставляет:

- Расчёт ML метрик (accuracy, precision, recall, F1, AUC)
- Chi-square тест для сравнения accuracy вариантов
- T-тест для сравнения времени отклика
- Автоматическую рекомендацию (promote_staging / keep_production / continue_test)

## Конфигурация

Все параметры вынесены в файл `.env`:

```ini
# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=titanic_drift_experiment
MLFLOW_MODEL_NAME=titanic_classifier

# Данные
TRAIN_DATA_PATH=data/train_data.csv
CURRENT_DATA_PATH=data/current_data.csv

# Дрифт
DRIFT_THRESHOLD=0.2
PSI_BINS=10

# A/B тестирование
TRAFFIC_SPLIT_A=0.7
TRAFFIC_SPLIT_B=0.3
AB_ROUTING_METHOD=probability

# Flask
FLASK_HOST=0.0.0.0
FLASK_PORT=5001

# PyCaret
PYCARET_TARGET=Survived
PYCARET_METRIC=AUC
```

## Типичный сценарий работы

1. **Начальное развёртывание**: обучение первой модели, установка как Production
2. **Эксплуатация**: Flask API обрабатывает запросы, логирует предсказания
3. **Мониторинг**: Airflow DAG ежедневно проверяет дрифт данных
4. **Обнаружение дрифта**: PSI превышает порог 0.2
5. **Автоматическое переобучение**: PyCaret обучает новую модель
6. **A/B тестирование**: новая модель получает 30% трафика как Staging
7. **Анализ**: статистические тесты сравнивают Production и Staging
8. **Решение**: при значимом улучшении — продвижение Staging в Production

## Технические особенности

### Совместимость MLflow и PyCaret

PyCaret использует `log_experiment=True` для интеграции с MLflow. Для корректной работы требуется MLflow версии 2.x (закреплено в requirements.txt как `mlflow>=2.9.0,<3.0.0`).

### Ground Truth режим

Симулятор трафика поддерживает режим `--with-ground-truth`, который использует реальные данные Titanic с известными метками для объективной оценки качества моделей в A/B тесте.

### Консистентный роутинг

При использовании `AB_ROUTING_METHOD=user_id_hash` один и тот же пользователь всегда направляется на один вариант, что обеспечивает корректность A/B эксперимента.

## Решение проблем

### MLflow недоступен

```bash
# Проверка доступности
curl http://localhost:5000/health

# Запуск локально
mlflow server --host 0.0.0.0 --port 5000
```

### Airflow DAG не отображается

```bash
# Проверка синтаксиса
python dags/drift_retrain_dag.py

# Обновление списка DAG
airflow dags reserialize
```

### Модели не загружаются

```bash
# Проверка зарегистрированных моделей
python -c "from src.mlflow_utils import list_model_versions; print(list_model_versions())"
```
