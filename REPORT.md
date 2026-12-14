# REPORT


ClearML и модель:
- Dataset v1 (`1.0.0`): `<DATASET_V1_ID>` - `<ССЫЛКА>`
- Dataset v2 (`2.0.0`): `<DATASET_V2_ID>` - `<ССЫЛКА>`
- exp1-logreg-v1: `<TASK_ID_1>` - `<ССЫЛКА>`
- exp2-hgb-v1: `<TASK_ID_2>` - `<ССЫЛКА>`
- exp3-hgb-tuned-v2: `<TASK_ID_3>` - `<ССЫЛКА>`
- final-hgb-v1: `<TASK_ID_FINAL>` - `<ССЫЛКА>`
- ClearML OutputModel ID: `<OUTPUT_MODEL_ID>`
- Артефакт модели (GitHub Release `model-v1`): https://github.com/pri3ra41k/mlops-telco-churn/releases/download/model-v1/model.joblib
- SHA256 модели: `<MODEL_SHA256>`

## Проверка по пунктам требований

- Git и окружение: ветка `main`, разработка через фича-ветки и PR, `.gitignore`, `pyproject.toml` + `poetry.lock` (Python 3.12), тег `v1.0.0`.
- Docker: базовый образ `python:3.12.7-slim`, Poetry 2.5.3, `.dockerignore`, запуск от `appuser`, модель качается при сборке с проверкой SHA256, сервис поднимается одной командой, работают `/health`, `/predict`, `/docs`.
- Данные и эксперименты: 2 версии датасета в ClearML (`v1`, `v2`) с SHA256, 3 эксперимента на едином `val`, однократная проверка победителя на `test` (`roc_auc=0.8452`), артефакт в ClearML Model Registry и GitHub Release.
- Инференс и тесты: FastAPI (`/health`, `/predict`, `/docs`), Pydantic-схемы с примером, 422 на битых данных, `model_version` в ответе, 12 автономных тестов `pytest`, покрытие `54%` (порог 50%).
- Конфигурация и секреты: `configs/config.yaml` (`train` и `inference`), валидация обязательных переменных через `pydantic-settings`, `SecretStr`, `.env.example`, секретов в Git и образе нет.
- Документация: `README.md`, `MODEL_CARD.md`, `DATASET_CARD.md`, `REPORT.md`, схемы ML-процесса и CI.
- Доп. компонент 1 (CI): GitHub Actions (`ruff check`, `ruff format --check`, `pytest` с coverage и артефактами `junit.xml`/`coverage.xml`, `docker build` с тегом SHA, smoke-тест `/health` и `/predict`, удаление контейнера, без дублей на PR).
- Доп. компонент 2 (UI): Streamlit UI работает по HTTP через `API_URL`, показывает `/health` и `model_version`, есть 3 пресета (лояльный, рискованный, битые данные) и сырой JSON, запускается через `docker compose up --build`.

## Результаты проверок

- `poetry run ruff check .` - ок
- `poetry run ruff format --check .` - ок
- `poetry run pytest -v --cov=src --cov-fail-under=50` - 12 passed, coverage 54.03%
- `docker run --rm telco-churn-api:test whoami` - `<ЗАПОЛНИТЬ ПОСЛЕ ПРОВЕРКИ>`
- `GET /health` в контейнере - `<ЗАПОЛНИТЬ ПОСЛЕ ПРОВЕРКИ>`
- `docker compose up --build` - `<ЗАПОЛНИТЬ ПОСЛЕ ПРОВЕРКИ>`
- GitHub Actions CI - `<ЗАПОЛНИТЬ ПОСЛЕ ПЕРВОГО ЗЕЛЁНОГО ЗАПУСКА>`
