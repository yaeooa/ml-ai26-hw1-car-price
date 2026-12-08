import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / 'model.pickle'
TRAIN_PATH = BASE_DIR / 'data' / 'cars_train.csv'

UNIT_COLUMNS = ['mileage', 'engine', 'max_power']
NUMERIC_COLUMNS = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']
CATEGORY_COLUMNS = ['fuel', 'seller_type', 'transmission', 'owner']
LABELS = {
    'selling_price': 'цена',
    'year': 'год выпуска',
    'km_driven': 'пробег, км',
    'mileage': 'расход, км на литр',
    'engine': 'объём двигателя, куб. см',
    'max_power': 'мощность, л.с.',
    'seats': 'число мест',
    'fuel': 'топливо',
    'seller_type': 'продавец',
    'transmission': 'коробка передач',
    'owner': 'владелец',
}


@st.cache_resource
def load_bundle():
    with open(MODEL_PATH, 'rb') as file:
        return pickle.load(file)


@st.cache_data
def load_train():
    return pd.read_csv(TRAIN_PATH)


def to_number(column):
    return pd.to_numeric(column.astype(str).str.extract(r'([\d.]+)', expand=False), errors='coerce')


def prepare_features(frame, bundle):
    feature_columns = bundle['real_features'] + bundle['categorical_features']
    absent = [column for column in feature_columns if column not in frame.columns]
    if absent:
        raise ValueError('в таблице не хватает столбцов: ' + ', '.join(absent))

    data = frame[feature_columns].copy()
    notes = []

    for column in UNIT_COLUMNS:
        data[column] = to_number(data[column])
    for column in ['year', 'km_driven', 'seats']:
        data[column] = pd.to_numeric(data[column], errors='coerce')

    required = data[['year', 'km_driven']].notna().all(axis=1)
    if not required.all():
        notes.append(f'пропущено строк без года выпуска или пробега: {int((~required).sum())}')
        data = data[required].copy()

    for column, value in bundle['medians'].items():
        gaps = int(data[column].isna().sum())
        if gaps:
            notes.append(f'{column}: пропусков {gaps}, заполнены медианой {value:g}')
            data[column] = data[column].fillna(value)

    data['year'] = data['year'].round().astype(int)
    data['km_driven'] = data['km_driven'].round().astype(int)
    data['engine'] = data['engine'].round().astype(int)
    data['seats'] = data['seats'].round().astype(int)

    for column in bundle['categorical_features']:
        known = data[column].isin(bundle['categories'][column])
        if not known.all():
            mode = bundle['modes'][column]
            notes.append(f'{column}: значений, которых не было при обучении, {int((~known).sum())}, заменены на {mode}')
            data.loc[~known, column] = mode
    data['seats'] = data['seats'].astype(int)

    return data, notes


def predict_prices(frame, bundle):
    data, notes = prepare_features(frame, bundle)
    if data.empty:
        return data, np.array([]), notes
    return data, bundle['model'].predict(data), notes


def clean_train(raw, bundle):
    feature_columns = [column for column in raw.columns if column != 'selling_price']
    unique = raw.drop_duplicates(subset=feature_columns, keep='first').reset_index(drop=True)
    data, _ = prepare_features(unique, bundle)
    data['selling_price'] = unique.loc[data.index, 'selling_price']
    return data


def show_eda(train):
    st.subheader('Обучающая выборка')
    columns = st.columns(4)
    columns[0].metric('объектов после удаления дублей', len(train))
    columns[1].metric('медианная цена', f"{train['selling_price'].median():,.0f}".replace(',', ' '))
    columns[2].metric('средняя цена', f"{train['selling_price'].mean():,.0f}".replace(',', ' '))
    columns[3].metric('годы выпуска', f"{int(train['year'].min())}-{int(train['year'].max())}")

    left, right = st.columns(2)

    with left:
        st.markdown('**Распределение признака**')
        column = st.selectbox('признак', ['selling_price'] + NUMERIC_COLUMNS, format_func=LABELS.get, key='hist_column')
        log_scale = st.checkbox('логарифм значения', value=(column == 'selling_price'), key='hist_log')
        values = train[column].astype(float)
        if log_scale:
            values = np.log10(values[values > 0])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(values, bins=50, color='#4c72b0')
        ax.set_xlabel(('log10 ' if log_scale else '') + LABELS[column])
        ax.set_ylabel('число машин')
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown('**Цена и вещественный признак**')
        feature = st.selectbox('признак', NUMERIC_COLUMNS, index=4, format_func=LABELS.get, key='scatter_column')
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(train[feature], train['selling_price'], s=6, alpha=0.3, color='#4c72b0')
        ax.set_yscale('log')
        ax.set_xlabel(LABELS[feature])
        ax.set_ylabel('цена, логарифмическая шкала')
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    left, right = st.columns(2)

    with left:
        st.markdown('**Цена по категориям**')
        category = st.selectbox('признак', CATEGORY_COLUMNS + ['seats'], format_func=LABELS.get, key='box_column')
        groups = train.groupby(category)['selling_price']
        names = [str(name) for name in groups.groups]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.boxplot([group.values for _, group in groups], showfliers=False)
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels(names, rotation=20)
        ax.set_yscale('log')
        ax.set_ylabel('цена, логарифмическая шкала')
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)
        summary = groups.agg(['count', 'median']).rename(columns={'count': 'машин', 'median': 'медианная цена'})
        st.dataframe(summary)

    with right:
        st.markdown('**Корреляция Пирсона**')
        corr = train[['selling_price'] + NUMERIC_COLUMNS].corr()
        fig, ax = plt.subplots(figsize=(7, 5.5))
        image = ax.imshow(corr.values, cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)))
        ax.set_yticks(range(len(corr)))
        ax.set_xticklabels(corr.columns, rotation=45, ha='right')
        ax.set_yticklabels(corr.columns)
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(j, i, f'{corr.values[i, j]:.2f}', ha='center', va='center', fontsize=8)
        fig.colorbar(image, ax=ax, fraction=0.046)
        st.pyplot(fig)
        plt.close(fig)


def show_result(data, prices, notes, source=None):
    for note in notes:
        st.warning(note)
    if len(prices) == 0:
        st.error('не осталось строк, для которых можно сделать прогноз')
        return

    result = data.copy()
    result.insert(0, 'predicted_price', np.round(prices).astype(int))

    if source is not None and 'selling_price' in source.columns:
        actual = pd.to_numeric(source.loc[data.index, 'selling_price'], errors='coerce')
        result.insert(1, 'selling_price', actual)
        valid = actual.notna() & (actual > 0)
        if valid.sum() > 1:
            y_true = actual[valid].to_numpy(dtype=float)
            y_pred = prices[valid.to_numpy()]
            r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
            within = np.mean(np.abs(y_pred - y_true) / y_true <= 0.1)
            columns = st.columns(3)
            columns[0].metric('объектов с известной ценой', int(valid.sum()))
            columns[1].metric('R²', f'{r2:.3f}')
            columns[2].metric('прогнозов в пределах 10% от цены', f'{within:.1%}')

    st.dataframe(result)
    st.download_button(
        'скачать прогнозы в csv',
        data=result.to_csv(index=False).encode('utf-8'),
        file_name='predictions.csv',
        mime='text/csv',
    )


def show_prediction(bundle):
    st.subheader('Прогноз цены')
    mode = st.radio('способ ввода', ['csv-файл', 'ввести вручную'], horizontal=True, key='input_mode')

    if mode == 'csv-файл':
        st.caption(
            'нужны столбцы: ' + ', '.join(bundle['real_features'] + bundle['categorical_features'])
            + '. единицы измерения в mileage, engine и max_power можно не убирать. '
            'если в файле есть selling_price, приложение посчитает метрики.'
        )
        uploaded = st.file_uploader('csv-файл с признаками', type=['csv'])
        if uploaded is None:
            return
        try:
            source = pd.read_csv(uploaded)
            data, prices, notes = predict_prices(source, bundle)
        except Exception as error:
            st.error(f'не получилось обработать файл: {error}')
            return
        show_result(data, prices, notes, source)
        return

    with st.form('manual'):
        left, middle, right = st.columns(3)
        with left:
            year = st.number_input('год выпуска', min_value=1980, max_value=2030, value=2015, step=1)
            km_driven = st.number_input('пробег, км', min_value=0, max_value=3000000, value=70000, step=1000)
            mileage = st.number_input('расход, км на литр', min_value=0.0, max_value=60.0, value=float(bundle['medians']['mileage']), step=0.1)
            engine = st.number_input('объём двигателя, куб. см', min_value=500, max_value=7000, value=int(bundle['medians']['engine']), step=1)
        with middle:
            max_power = st.number_input('мощность, л.с.', min_value=20.0, max_value=600.0, value=float(bundle['medians']['max_power']), step=1.0)
            seats = st.selectbox('число мест', bundle['categories']['seats'], index=bundle['categories']['seats'].index(bundle['modes']['seats']))
            fuel = st.selectbox('топливо', bundle['categories']['fuel'], index=bundle['categories']['fuel'].index(bundle['modes']['fuel']))
        with right:
            seller_type = st.selectbox('продавец', bundle['categories']['seller_type'], index=bundle['categories']['seller_type'].index(bundle['modes']['seller_type']))
            transmission = st.selectbox('коробка передач', bundle['categories']['transmission'], index=bundle['categories']['transmission'].index(bundle['modes']['transmission']))
            owner = st.selectbox('владелец', bundle['categories']['owner'], index=bundle['categories']['owner'].index(bundle['modes']['owner']))
        submitted = st.form_submit_button('посчитать цену')

    if not submitted:
        return

    source = pd.DataFrame([{
        'year': year,
        'km_driven': km_driven,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'seats': seats,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner,
    }])
    data, prices, notes = predict_prices(source, bundle)
    for note in notes:
        st.warning(note)
    if len(prices):
        st.metric('прогноз цены', f'{prices[0]:,.0f}'.replace(',', ' '))


def show_weights(bundle):
    st.subheader('Веса модели')
    st.markdown(
        'модель: Ridge на логарифме цены. вещественные признаки стандартизованы, категориальные закодированы one-hot. '
        'вес показывает, на сколько меняется логарифм цены: у вещественного признака при росте на одно стандартное отклонение, '
        'у категории по сравнению с базовым значением этого признака. положительный вес увеличивает цену, отрицательный уменьшает.'
    )
    columns = st.columns(3)
    columns[0].metric('R² на train', f"{bundle['metrics']['R2 train']:.3f}")
    columns[1].metric('R² на test', f"{bundle['metrics']['R2 test']:.3f}")
    columns[2].metric('прогнозов в пределах 10% от цены, test', f"{bundle['metrics']['business_metric test']:.1%}")

    weights = pd.Series(bundle['coefficients'], index=bundle['feature_names']).sort_values()
    fig, ax = plt.subplots(figsize=(9, 8))
    colors = ['#c44e52' if value < 0 else '#4c72b0' for value in weights.values]
    ax.barh(weights.index, weights.values, color=colors)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('вес')
    ax.grid(alpha=0.3, axis='x')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    table = pd.DataFrame({
        'вес': weights.round(3),
        'изменение цены, %': ((np.exp(weights) - 1) * 100).round(1),
    }).sort_values('вес', ascending=False)
    st.dataframe(table)
    base = ', '.join(f"{LABELS[column]}: {bundle['categories'][column][0]}" for column in bundle['categorical_features'])
    st.caption(f"свободный член: {bundle['intercept']:.3f}. базовые значения категорий, с которыми сравниваются остальные: {base}.")


def main():
    st.set_page_config(page_title='Цена подержанного автомобиля', layout='wide')
    st.title('Цена подержанного автомобиля')
    st.caption('домашнее задание 1 по ML: линейная регрессия с инференсом')

    bundle = load_bundle()
    train = clean_train(load_train(), bundle)

    section = st.radio('раздел', ['данные', 'прогноз', 'веса модели'], horizontal=True, label_visibility='collapsed', key='section')
    st.divider()
    if section == 'данные':
        show_eda(train)
    elif section == 'прогноз':
        show_prediction(bundle)
    else:
        show_weights(bundle)


main()
