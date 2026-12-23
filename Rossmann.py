import datetime
import os
import pickle

import numpy as np
import pandas as pd


class Rossmann:
    def __init__(self, home_path: str = None):
        if home_path is None:
            self.home_path = os.path.dirname(os.path.abspath(__file__))
        else:
            self.home_path = home_path

        param_dir = os.path.join(self.home_path, 'parameter')

        self.competition_distance_scaler = pickle.load(
            open(os.path.join(param_dir, 'competition_distance_scaler.pkl'), 'rb')
        )
        self.competition_time_month_scaler = pickle.load(
            open(os.path.join(param_dir, 'competition_time_month_scaler.pkl'), 'rb')
        )
        self.promo_time_week_scaler = pickle.load(
            open(os.path.join(param_dir, 'promo_time_week_scaler.pkl'), 'rb')
        )
        self.year_scaler = pickle.load(
            open(os.path.join(param_dir, 'year_scaler.pkl'), 'rb')
        )
        self.store_type_scaler = pickle.load(
            open(os.path.join(param_dir, 'store_type_scaler.pkl'), 'rb')
        )

    def data_cleaning(self, df1: pd.DataFrame) -> pd.DataFrame:
        df1 = df1.copy()

        # Garante que Date está em datetime
        df1['Date'] = pd.to_datetime(df1['Date'])

        # 1. CompetitionDistance: preenche NAs com uma distância muito grande
        df1['CompetitionDistance'] = df1['CompetitionDistance'].apply(
            lambda x: 200000.0 if pd.isna(x) else x
        )

        # 2. CompetitionOpenSinceMonth
        df1['CompetitionOpenSinceMonth'] = df1.apply(
            lambda x: x['Date'].month if pd.isna(x['CompetitionOpenSinceMonth']) else x['CompetitionOpenSinceMonth'],
            axis=1
        )

        # 3. CompetitionOpenSinceYear
        df1['CompetitionOpenSinceYear'] = df1.apply(
            lambda x: x['Date'].year if pd.isna(x['CompetitionOpenSinceYear']) else x['CompetitionOpenSinceYear'],
            axis=1
        )

        # 4. Promo2SinceWeek
        df1['Promo2SinceWeek'] = df1.apply(
            lambda x: x['Date'].isocalendar().week if pd.isna(x['Promo2SinceWeek']) else x['Promo2SinceWeek'],
            axis=1
        )

        # 5. Promo2SinceYear
        df1['Promo2SinceYear'] = df1.apply(
            lambda x: x['Date'].year if pd.isna(x['Promo2SinceYear']) else x['Promo2SinceYear'],
            axis=1
        )

        # 6. PromoInterval
        df1['PromoInterval'] = df1['PromoInterval'].fillna(0)

        # 7. Conversão de tipos
        df1['CompetitionOpenSinceMonth'] = df1['CompetitionOpenSinceMonth'].astype(int)
        df1['CompetitionOpenSinceYear'] = df1['CompetitionOpenSinceYear'].astype(int)
        df1['Promo2SinceWeek'] = df1['Promo2SinceWeek'].astype(int)
        df1['Promo2SinceYear'] = df1['Promo2SinceYear'].astype(int)

        return df1

    def feature_engineering(self, df2: pd.DataFrame) -> pd.DataFrame:
        df2 = df2.copy()

        # 1. Derivações diretas de Date
        df2['year'] = df2['Date'].dt.year
        df2['month'] = df2['Date'].dt.month
        df2['day'] = df2['Date'].dt.day
        df2['week_of_year'] = df2['Date'].dt.isocalendar().week.astype(int)
        df2['year_week'] = df2['Date'].dt.strftime('%Y-%W')

        # 2. competition_since e competition_time_month
        df2['competition_since'] = df2.apply(
            lambda x: datetime.datetime(
                year=int(x['CompetitionOpenSinceYear']),
                month=int(x['CompetitionOpenSinceMonth']),
                day=1
            ),
            axis=1
        )
        df2['competition_time_month'] = ((df2['Date'] - df2['competition_since']) / 30).dt.days.astype(int)

        # 3. promo_since e promo_time_week
        df2['promo_since'] = df2['Promo2SinceYear'].astype(str) + '-' + df2['Promo2SinceWeek'].astype(str)
        df2['promo_since'] = df2['promo_since'].apply(
            lambda x: datetime.datetime.strptime(x + '-1', '%Y-%W-%w') - datetime.timedelta(days=7)
        )
        df2['promo_time_week'] = ((df2['Date'] - df2['promo_since']) / 7).dt.days.astype(int)

        # 4. Assortment
        df2['Assortment'] = df2['Assortment'].apply(
            lambda x: 'basic' if x == 'a' else ('extra' if x == 'b' else 'extended')
        )

        # 5. StateHoliday
        df2['StateHoliday'] = df2['StateHoliday'].apply(
            lambda x: 'public_holiday' if x == 'a' else (
                'easter_holiday' if x == 'b' else (
                    'christmas' if x == 'c' else 'regular_day'
                )
            )
        )

        # 6. Filtragem de linhas: mantém apenas lojas abertas (Open != 0 e não nulo)
        if 'Open' in df2.columns:
            df2 = df2[df2['Open'] != 0].copy()
            df2 = df2[~df2['Open'].isna()].copy()

        # 7. Remoção de colunas que não entram no modelo
        cols_drop = ['Open', 'Customers', 'PromoInterval', 'competition_since', 'promo_since']
        df2 = df2.drop(columns=[c for c in cols_drop if c in df2.columns])

        return df2

    def data_preparation(self, df5: pd.DataFrame) -> pd.DataFrame:
        df5 = df5.copy()

        # 1. Rescaling (usando os scalers treinados no notebook)
        df5['competition_distance'] = self.competition_distance_scaler.transform(
            df5[['CompetitionDistance']].values
        )
        df5['competition_time_month'] = self.competition_time_month_scaler.transform(
            df5[['competition_time_month']].values
        )
        df5['promo_time_week'] = self.promo_time_week_scaler.transform(
            df5[['promo_time_week']].values
        )
        df5['year'] = self.year_scaler.transform(
            df5[['year']].values
        )

        # 2. Encoding
        # 2.1 One-Hot Encoding (StateHoliday)
        df5 = pd.get_dummies(df5, prefix=['state_holiday'], columns=['StateHoliday'], dtype=int)

        # 2.2 Label Encoding (StoreType -> store_type e StoreType)
        df5['store_type'] = self.store_type_scaler.transform(df5['StoreType'])
        df5['StoreType'] = self.store_type_scaler.transform(df5['StoreType'])

        # 2.3 Ordinal Encoding (Assortment -> assortment e Assortment)
        assortment_dict = {'basic': 1, 'extra': 2, 'extended': 3}
        df5['assortment'] = df5['Assortment'].map(assortment_dict)
        df5['Assortment'] = df5['Assortment'].map(assortment_dict)

        # 3. Transformação Cíclica
        df5['month_sin'] = df5['month'].apply(lambda x: np.sin(x * (2.0 * np.pi / 12)))
        df5['month_cos'] = df5['month'].apply(lambda x: np.cos(x * (2.0 * np.pi / 12)))

        df5['day_sin'] = df5['day'].apply(lambda x: np.sin(x * (2.0 * np.pi / 30)))
        df5['day_cos'] = df5['day'].apply(lambda x: np.cos(x * (2.0 * np.pi / 30)))

        df5['week_of_year_sin'] = df5['week_of_year'].apply(lambda x: np.sin(x * (2.0 * np.pi / 52)))
        df5['week_of_year_cos'] = df5['week_of_year'].apply(lambda x: np.cos(x * (2.0 * np.pi / 52)))

        df5['day_of_week_sin'] = df5['DayOfWeek'].apply(lambda x: np.sin(x * (2.0 * np.pi / 7)))
        df5['day_of_week_cos'] = df5['DayOfWeek'].apply(lambda x: np.cos(x * (2.0 * np.pi / 7)))

        # Remove year_week
        if 'year_week' in df5.columns:
            df5 = df5.drop(columns=['year_week'])

        # Seleção exata das 23 features escolhidas pelo Boruta no rossmann.ipynb
        cols_selected = [
            'Store', 'DayOfWeek', 'Promo', 'StoreType', 'Assortment',
            'CompetitionDistance', 'Promo2', 'Promo2SinceWeek', 'Promo2SinceYear',
            'month', 'day', 'week_of_year', 'competition_time_month',
            'promo_time_week', 'competition_distance', 'store_type', 'assortment',
            'month_cos', 'day_sin', 'day_cos', 'week_of_year_sin',
            'week_of_year_cos', 'day_of_week_cos'
        ]

        return df5[cols_selected]

    def get_prediction(self, model, original_data: pd.DataFrame, test_data: pd.DataFrame) -> str:
        # Predição em escala log
        pred = model.predict(test_data)

        # Junta a predição (escala original) aos dados originais
        result = original_data.copy()
        result['prediction'] = np.expm1(pred)

        return result.to_json(orient='records', date_format='iso')
