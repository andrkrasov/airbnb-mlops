# Airbnb MLOps

Учебный проект по курсу ML/DLOps: предсказание цены аренды жилья (`price`, регрессия) на данных **Inside Airbnb** с загрузкой из S3, воспроизводимым `sklearn Pipeline`, логированием экспериментов в MLflow, автотестами, CI в GitHub Actions и дашбордом на Streamlit.

## Структура проекта

- `01_read_data.ipynb` - проверка чтения данных из S3
- `01_training.ipynb` - обучение базовой модели и расчёт метрик
- `02_pipeline.ipynb` - сборка `sklearn Pipeline` и сохранение `model.pkl`
- `03_mlflow.ipynb` - логирование экспериментов и сравнение запусков в MLflow
- `train.py` - скрипт обучения модели для Docker-контейнера
- `app.py` - REST API на FastAPI (`POST /predict`)
- `streamlit_app.py` - локальный интерфейс анализа предсказаний на Streamlit
- `tests/test_pipeline.py` - unit- и интеграционные тесты (`pytest`)
- `.github/workflows/tests.yml` - CI-пайплайн GitHub Actions
- `data/` - примеры CSV-выборок (`baseline_predictions.csv`, `new_predictions.csv`)
- `Dockerfile.train` и `Dockerfile.api` - образы для обучения и API
- `compose.yaml` - запуск обучения и API с общим Docker volume
- `requirements.txt` - список зависимостей

## Настройка S3

Ключи доступа передаются через файл `.env` в корне проекта (он добавлен в `.gitignore` и не публикуется в Git). Перед запуском нужно создать `.env` со следующими переменными:

- `S3_BUCKET` — имя бакета
- `S3_KEY` — путь к CSV-файлу в бакете
- `S3_ENDPOINT_URL` — адрес S3-хранилища
- `KEY_ID` — идентификатор ключа доступа
- `ACCESS_KEY` — секретный ключ доступа

## Запуск Docker-сервисов (обучение и API)

Сборка образов, обучение модели и запуск API (порт `8000`):

```bash
docker compose up --build
```

Остановка контейнеров:

```bash
docker compose down
```

Пример запроса (`curl`):

```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d '{"latitude": 51.51412, "longitude": -0.17681, "accommodates": 5, "bathrooms": 1.0, "bedrooms": 3.0, "beds": 3.0, "minimum_nights": 2.0, "neighbourhood_cleansed": "Westminster", "property_type": "Entire rental unit", "room_type": "Entire home/apt"}'
```

Пример ответа:

```json
{"predicted_price": 231.45}
```

## Запуск тестов (`pytest`)

```bash
pytest -v
```

## Запуск аналитического дашборда (`Streamlit`)

```bash
streamlit run streamlit_app.py
```
