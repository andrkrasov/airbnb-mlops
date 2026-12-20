import pandas as pd
import streamlit as st

st.set_page_config(page_title="Airbnb Predictions Analysis", layout="wide")
st.title("Анализ предсказаний стоимости аренды (Airbnb)")

st.sidebar.header("Загрузка данных")
source = st.sidebar.radio(
    "Источник CSV-файлов:",
    ["Готовые примеры из папки data/", "Загрузить свои CSV-файлы"],
)

if source == "Готовые примеры из папки data/":
    base_df = pd.read_csv("data/baseline_predictions.csv")
    new_df = pd.read_csv("data/new_predictions.csv")
else:
    base_file = st.sidebar.file_uploader("Базовая выборка (CSV)", type=["csv"])
    new_file = st.sidebar.file_uploader("Новая выборка (CSV, опционально)", type=["csv"])
    if base_file is None:
        st.info("Загрузите CSV-файл базовой выборки в боковой панели.")
        st.stop()
    base_df = pd.read_csv(base_file)
    new_df = pd.read_csv(new_file) if new_file is not None else None

if "predicted_price" not in base_df.columns:
    st.error("В базовом файле отсутствует колонка 'predicted_price'.")
    st.stop()

st.subheader("1. Статистики базовой выборки")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Число объектов", len(base_df))
c2.metric("Средняя цена", f"{base_df['predicted_price'].mean():.2f}")
c3.metric("Медианная цена", f"{base_df['predicted_price'].median():.2f}")
c4.metric("Стд. отклонение", f"{base_df['predicted_price'].std():.2f}")

st.dataframe(base_df["predicted_price"].describe().to_frame().T, use_container_width=True)

st.subheader("2. Распределение предсказаний (базовая выборка)")
hist_base = pd.cut(base_df["predicted_price"], bins=20).value_counts().sort_index()
hist_base.index = hist_base.index.astype(str)
st.bar_chart(hist_base)

if new_df is not None and "predicted_price" in new_df.columns:
    st.subheader("3. Сравнение базовой и новой выборок")
    m1, m2, m3 = st.columns(3)
    mean_diff = new_df["predicted_price"].mean() - base_df["predicted_price"].mean()
    med_diff = new_df["predicted_price"].median() - base_df["predicted_price"].median()
    m1.metric("Объектов в новой выборке", len(new_df))
    m2.metric("Средняя цена (новая)", f"{new_df['predicted_price'].mean():.2f}", f"{mean_diff:+.2f}")
    m3.metric("Медиана (новая)", f"{new_df['predicted_price'].median():.2f}", f"{med_diff:+.2f}")

    bins = pd.cut(pd.concat([base_df["predicted_price"], new_df["predicted_price"]]), bins=15).cat.categories
    comp_df = pd.DataFrame({
        "Базовая выборка": pd.cut(base_df["predicted_price"], bins=bins).value_counts().sort_index(),
        "Новая выборка": pd.cut(new_df["predicted_price"], bins=bins).value_counts().sort_index(),
    })
    comp_df.index = comp_df.index.astype(str)
    st.bar_chart(comp_df)

    if "room_type" in base_df.columns and "room_type" in new_df.columns:
        st.subheader("4. Средняя предсказанная цена по типам жилья")
        room_comp = pd.DataFrame({
            "Базовая выборка": base_df.groupby("room_type")["predicted_price"].mean(),
            "Новая выборка": new_df.groupby("room_type")["predicted_price"].mean(),
        })
        st.bar_chart(room_comp)