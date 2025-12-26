import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import pickle
warnings.filterwarnings('ignore')

# Настройка страницы
st.set_page_config(
    page_title="ML Explorer App",
    layout="wide"
)

df_train = pd.read_csv('https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv')
df_test = pd.read_csv('https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_test.csv')


st.header('Основные информативные графики EDA\n')

plt.figure(figsize=(16, 12))
sns.pairplot(df_train)
plt.suptitle('График распределения всех признаков df_train')
plt.tight_layout()
plt.show()
fig = plt.gcf()
st.pyplot(fig)


plt.figure(figsize=(16, 12))
sns.pairplot(df_test)
plt.suptitle('График распределения всех признаков df_test')
plt.tight_layout()
plt.show()
fig = plt.gcf()
st.pyplot(fig)


st.header("Тепловая карта корреляции")
corr_matrix = df_train.corr(numeric_only=True)
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix,
            annot=True,
            fmt='.2f',
            cmap='coolwarm',
            center=0,
            square=True)
plt.title('Корреляции признаков')
plt.tight_layout()
fig = plt.gcf()
st.pyplot(fig)

@st.cache_resource
def loadPickle():
    try:
        with open('test.pkl', 'rb') as f:
            loaded = pickle.load(f)
        return loaded
    except Exception as e:
        st.error(f"Ошибка при загрузке модели: {e}")
        return None


model = loadPickle()
if model is None:
    st.stop()
input_method = st.radio("", ["Выбрать csv-файл с признаками объектов", "Ручной ввод"])
priznakiDigit = ['year','km_driven','mileage','engine','max_power','seats']

if input_method == "Выбрать csv-файл с признаками объектов":
    uploaded = st.file_uploader("", type=['csv'])

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.write("Данные:")
        st.write(df.head())

        required = model.feature_names
        X = df[required].values
        predictions = model.predict(X)

        df['predicted'] = predictions
        st.write("Результаты:")
        st.write(df[['predicted'] + required])

else:
    st.write("Введите признаки в окошки:")

    year = st.number_input("Год выпуска автомобиля", min_value=1990, max_value=2020, value=2000)
    km_driven = st.number_input("Пробег автомобиля", min_value=0, value=50000)
    mileage = st.number_input("Расход топлива автомобиля", min_value=0.0, value=15.0)
    engine = st.number_input("Объем двигателя", min_value=0.0, value=1.5)
    max_power = st.number_input("Мощность двигателя", min_value=0.0, value=200.0)
    seats = st.number_input("Количество мест", min_value=2, max_value=10, value=5)

    if st.button("Предсказание:"):
        features = np.array([[year, km_driven, mileage, engine, max_power, seats]])
        price = model.predict(features)[0]
        st.success(f"Предсказанная цена: {price}")
        st.write("Влияние признаков:")

    feature_names = ['year', 'km_driven', 'engine', 'max_power', 'mileage', 'seats']
    df_weight = pd.DataFrame({
        'feature': feature_names,
        'weight': model.coef_
    })


    plt.subplots(figsize=(12, 6))
    sns.scatterplot(x='feature', y='weight', data=df_weight, alpha=0.5)
    plt.title('Веса обученной модели')
    plt.xlabel('Признак')
    plt.ylabel('Вес')
    plt.tight_layout()
    fig = plt.gcf()
    st.pyplot(fig)
    