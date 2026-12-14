import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

YES_NO = ["Yes", "No"]
YES_NO_INTERNET = ["Yes", "No", "No internet service"]

SELECT_FIELDS = {
    "gender": ("Пол", ["Female", "Male"]),
    "Partner": ("Есть партнёр", YES_NO),
    "Dependents": ("Есть иждивенцы", YES_NO),
    "PhoneService": ("Телефонная связь", YES_NO),
    "MultipleLines": ("Несколько линий", ["Yes", "No", "No phone service"]),
    "InternetService": ("Интернет", ["DSL", "Fiber optic", "No"]),
    "OnlineSecurity": ("Онлайн-защита", YES_NO_INTERNET),
    "OnlineBackup": ("Онлайн-бэкап", YES_NO_INTERNET),
    "DeviceProtection": ("Защита устройства", YES_NO_INTERNET),
    "TechSupport": ("Техподдержка", YES_NO_INTERNET),
    "StreamingTV": ("Стриминг ТВ", YES_NO_INTERNET),
    "StreamingMovies": ("Стриминг фильмов", YES_NO_INTERNET),
    "Contract": ("Контракт", ["Month-to-month", "One year", "Two year"]),
    "PaperlessBilling": ("Электронный счёт", YES_NO),
    "PaymentMethod": (
        "Способ оплаты",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    ),
}

LOYAL_PRESET = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 60,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 70.0,
    "TotalCharges": 4200.0,
}

RISKY_PRESET = {
    "gender": "Female",
    "SeniorCitizen": 1,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.0,
    "TotalCharges": 190.0,
}

BAD_PAYLOAD = {"tenure": -5, "MonthlyCharges": -10, "Contract": "Forever"}


def show_prediction(payload: dict) -> None:
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    except requests.RequestException as exc:
        st.error(f"Не удалось подключиться к API: {exc}")
        return

    body = resp.json()
    if resp.status_code == 200:
        prob = body["churn_probability"]
        if body["prediction"] == 1:
            st.error(f"Высокий риск оттока: вероятность {prob:.1%}")
        else:
            st.success(f"Низкий риск оттока: вероятность {prob:.1%}")
        st.caption(f"Версия модели: {body['model_version']}")
    else:
        st.error(f"Ошибка валидации API (HTTP {resp.status_code})")

    with st.expander("Сырой JSON ответа"):
        st.json(body)


st.set_page_config(page_title="Telco Churn UI")
st.title("Прогноз оттока клиентов")

try:
    health_resp = requests.get(f"{API_URL}/health", timeout=5)
    health_resp.raise_for_status()
    health = health_resp.json()
    st.caption(f"API доступен | Версия модели: {health.get('model_version', 'unknown')}")
except requests.RequestException as exc:
    st.error(f"API недоступен ({API_URL}): {exc}")

for field, default_value in LOYAL_PRESET.items():
    st.session_state.setdefault(field, default_value)

col1, col2, col3 = st.columns(3)
if col1.button("Лояльный клиент", use_container_width=True):
    st.session_state.update(LOYAL_PRESET)
if col2.button("Рискованный клиент", use_container_width=True):
    st.session_state.update(RISKY_PRESET)
send_bad = col3.button("Битые данные", use_container_width=True)

with st.form("predict_form"):
    left, right = st.columns(2)
    left.number_input("Пенсионер (0/1)", 0, 1, key="SeniorCitizen")
    right.number_input("Стаж клиента (мес.)", 0, 120, key="tenure")
    left.number_input("Платёж в месяц", 1.0, 1000.0, key="MonthlyCharges")
    right.number_input("Всего оплачено", 0.0, 100000.0, key="TotalCharges")
    for i, (field, (label, options)) in enumerate(SELECT_FIELDS.items()):
        (left if i % 2 == 0 else right).selectbox(label, options, key=field)
    submitted = st.form_submit_button("Оценить риск", type="primary", use_container_width=True)

if submitted:
    show_prediction({field: st.session_state[field] for field in LOYAL_PRESET})
elif send_bad:
    show_prediction(BAD_PAYLOAD)
