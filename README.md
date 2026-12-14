# mlops-telco-churn

Курсовой проект по MLOps: модель бинарной классификации оттока клиентов телеком-оператора (Telco Customer Churn), учет данных и экспериментов в ClearML, HTTP-сервис на FastAPI, простой интерфейс на Streamlit, Docker и CI в GitHub Actions.

## Схема ML-процесса

```mermaid
flowchart LR
    csv[WA_Fn-UseC_-Telco-Customer-Churn.csv] --> data[src/data.py]
    data --> v1[ClearML Dataset v1]
    data --> v2[ClearML Dataset v2]
    v1 --> train[src/train.py]
    v2 --> train
    train --> clearml[ClearML Experiments]
    train --> model[model.joblib]
    model --> api[FastAPI]
    api --> ui[Streamlit UI]
```

Связь UI, API и модели:
- модель `artifacts/model.joblib` содержит весь sklearn Pipeline (препроцессинг и HistGradientBoostingClassifier) и загружается один раз при старте FastAPI;
- FastAPI принимает 19 сырых признаков клиента на `/predict`, проверяет их через Pydantic и возвращает предсказание, вероятность и `model_version` (в ClearML на инференсе не ходит);
- Streamlit (`src/ui/app.py`) своей модели не содержит, а общается с FastAPI по HTTP (`API_URL`): берет статус и версию из `/health` и отправляет форму на `/predict`.

## Схема CI

```mermaid
flowchart LR
    trigger["PR в main / push в main / tag v*"] --> quality["quality: ruff + pytest + coverage >= 50%"]
    quality --> artifacts["junit.xml + coverage.xml"]
    quality --> docker["docker: build + smoke /health и /predict + rm"]
```

## Окружение и установка

Нужны Python 3.12 (`>=3.12,<3.13`), Poetry 2.5.3 и Docker.

Клонирование и установка зависимостей:
```powershell
git clone https://github.com/pri3ra41k/mlops-telco-churn.git
cd mlops-telco-churn
git checkout v1.0.0
poetry install --no-interaction --no-ansi
Copy-Item .env.example .env
```

## Данные и модель

Скачать итоговую модель из GitHub Release (проверяется SHA256, ключи ClearML не нужны):
```powershell
poetry run python -m src.data --download-model
```

Исходный датасет: Telco Customer Churn (Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn, оригинал от IBM: https://github.com/IBM/telco-customer-churn-on-icp4d). Файл `WA_Fn-UseC_-Telco-Customer-Churn.csv` кладется в `data/raw/`. Подготовленные версии `v1` и `v2` лежат в ClearML, подробнее в `DATASET_CARD.md`.

## Тесты и линтер

Тесты автономные, работают без сети и ClearML:
```powershell
poetry run ruff check .
poetry run ruff format --check .
poetry run pytest -v --cov=src --cov-report=term-missing --cov-fail-under=50
```

## Обучение (ClearML)

После заполнения `CLEARML_*` в `.env`:
```powershell
poetry run python -m src.data
poetry run python -m src.train --dataset-version v1 --model-type logreg --task-name "exp1-logreg-v1"
poetry run python -m src.train --dataset-version v1 --model-type hgb --task-name "exp2-hgb-v1"
poetry run python -m src.train --dataset-version v2 --model-type hgb --tuned --task-name "exp3-hgb-tuned-v2"
poetry run python -m src.train --dataset-version v1 --model-type hgb --evaluate-test --task-name "final-hgb-v1"
```

Последняя команда переобучает выбранную конфигурацию (`exp2-hgb-v1`), один раз считает метрики на `test`, сохраняет `artifacts/model.joblib` и регистрирует его в ClearML как OutputModel.

## Запуск в Docker

Сборка и запуск одного API (образ сам скачивает модель по `configs/config.yaml` и запускается от пользователя `appuser`):
```powershell
docker build -t telco-churn-api:v1.0.0 .
docker run --rm -p 8000:8000 telco-churn-api:v1.0.0
```

Запуск связки API + Streamlit UI:
```powershell
docker compose up --build
```
- Swagger: http://localhost:8000/docs
- API health: http://localhost:8000/health
- Streamlit UI: http://localhost:8501

Остановка:
```powershell
docker compose down
```

## Примеры запросов

Проверка `/health`:
```powershell
Invoke-RestMethod http://localhost:8000/health
```
```json
{"status": "ok", "model_loaded": true, "model_version": "v1.0.0"}
```

Корректный `/predict`:
```powershell
$body = @{
  gender = "Female"; SeniorCitizen = 0; Partner = "Yes"; Dependents = "No"; tenure = 5
  PhoneService = "Yes"; MultipleLines = "No"; InternetService = "Fiber optic"
  OnlineSecurity = "No"; OnlineBackup = "No"; DeviceProtection = "No"; TechSupport = "No"
  StreamingTV = "Yes"; StreamingMovies = "No"; Contract = "Month-to-month"
  PaperlessBilling = "Yes"; PaymentMethod = "Electronic check"
  MonthlyCharges = 85.5; TotalCharges = 430.2
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body $body
```
```json
{"prediction": 1, "churn_probability": 0.7368, "model_version": "v1.0.0"}
```

Некорректный `/predict` (возвращает 422):
```powershell
$bad = @{ tenure = -5; MonthlyCharges = -10; Contract = "Forever" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body $bad
```

## Структура репозитория

```
mlops-telco-churn/
  .github/workflows/ci.yml
  configs/config.yaml
  src/
    config.py
    data.py
    train.py
    api/
      main.py
      schemas.py
    ui/
      app.py
  tests/
    test_api.py
    test_preprocessing.py
  Dockerfile
  docker-compose.yml
  .dockerignore
  .gitignore
  .env.example
  pyproject.toml
  poetry.lock
  README.md
  MODEL_CARD.md
  DATASET_CARD.md
  REPORT.md
```
