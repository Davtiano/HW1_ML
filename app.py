import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

saved = joblib.load('model.pkl')

model = saved['model']
scaler = saved['scaler']
ohe = saved['ohe']
columns = saved['columns']

df = pd.read_csv('train.csv')

st.title('Прогнозирование стоимости автомобилей')

page = st.sidebar.radio(
    'Раздел',
    ['Анализ данных', 'Прогнозирование', 'Коэффициенты']
)
if page == 'Анализ данных':

    st.header('Исследовательский анализ данных')

    st.dataframe(df.head())
    st.dataframe(df.describe())

    numeric_cols = df.select_dtypes(include='number').columns

    feature = st.selectbox('Выберите признак', numeric_cols)

    fig, ax = plt.subplots()
    sns.histplot(df[feature], kde=True, ax=ax)
    st.pyplot(fig)

    st.subheader('Матрица корреляций')

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(df[numeric_cols].corr(), annot=True, ax=ax)
    st.pyplot(fig)

    st.subheader('Зависимость цены от мощности двигателя')

    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x='max_power', y='selling_price', ax=ax)
    st.pyplot(fig)
elif page == 'Прогнозирование':

    st.header('Введите характеристики автомобиля')

    year = st.number_input('Год выпуска', value=2015)
    km_driven = st.number_input('Пробег', value=50000)
    mileage = st.number_input('Mileage', value=18.0)
    engine = st.number_input('Объём двигателя', value=1500)
    max_power = st.number_input('Мощность двигателя', value=100.0)

    seats = st.selectbox('Количество мест', sorted(df['seats'].unique()))
    fuel = st.selectbox('Топливо', df['fuel'].unique())
    seller_type = st.selectbox('Тип продавца', df['seller_type'].unique())
    transmission = st.selectbox('Коробка передач', df['transmission'].unique())
    owner = st.selectbox('Владельцы', df['owner'].unique())

    if st.button('Предсказать стоимость'):

        data = pd.DataFrame([{
            'year': year,
            'km_driven': km_driven,
            'mileage': mileage,
            'engine': engine,
            'max_power': max_power,
            'seats': seats,
            'fuel': fuel,
            'seller_type': seller_type,
            'transmission': transmission,
            'owner': owner
        }])

        cat_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'seats']

        encoded = ohe.transform(data[cat_cols])

        encoded_df = pd.DataFrame(
            encoded,
            columns=ohe.get_feature_names_out(cat_cols)
        )

        data = pd.concat(
            [data.drop(columns=cat_cols), encoded_df],
            axis=1
        )

        data = data[columns]
        data = scaler.transform(data)

        prediction = model.predict(data)[0]

        st.success(f'Прогноз стоимости: {prediction:.2f}')

elif page == 'Коэффициенты':

    st.header('Коэффициенты модели Ridge')

    coef = pd.DataFrame({
        'Признак': columns,
        'Коэффициент': model.coef_
    })

    coef = coef.sort_values('Коэффициент')

    st.dataframe(coef)

    fig, ax = plt.subplots(figsize=(10, 8))

    sns.barplot(
        data=coef,
        x='Коэффициент',
        y='Признак',
        ax=ax
    )

    st.pyplot(fig)

    st.write(
        'Положительные коэффициенты увеличивают прогнозируемую '
        'стоимость, отрицательные - уменьшают при прочих равных.'
    )
