import gc
import os

import pandas as pd
import xgboost as xgb
from flask import Flask, Response, jsonify, request

from Rossmann import Rossmann

# Caminho base do projeto
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Carrega o modelo no formato nativo .ubj (muito menos RAM que pickle.load)
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'model_xgb_tuned.ubj')
model = xgb.XGBRegressor()
model.load_model(MODEL_PATH)
model.set_params(device='cpu')
gc.collect()

# Inicializa a API Flask
app = Flask(__name__)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'}), 200


@app.route('/rossmann/predict', methods=['POST'])
def rossmann_predict():
    test_json = request.get_json()

    if test_json:
        # Aceita tanto um único registro (dict) quanto vários (list)
        if isinstance(test_json, dict):
            test_raw = pd.DataFrame(test_json, index=[0])
        else:
            test_raw = pd.DataFrame(test_json, columns=test_json[0].keys())

        # Instancia a classe de preparação dos dados
        pipeline = Rossmann(home_path=BASE_DIR)

        # 1. Data cleaning
        df1 = pipeline.data_cleaning(test_raw)

        # 2. Feature engineering
        df2 = pipeline.feature_engineering(df1)

        # Se nenhuma loja estiver aberta no payload, retorna lista vazia
        if df2.empty:
            return Response('[]', status=200, mimetype='application/json')

        # Mantém apenas as linhas correspondentes às lojas abertas para juntar a predição
        original_filtered = test_raw.loc[df2.index].copy()

        # 3. Data preparation
        df3 = pipeline.data_preparation(df2)

        # 4. Prediction
        df_response = pipeline.get_prediction(model, original_filtered, df3)

        return Response(df_response, status=200, mimetype='application/json')

    return Response('{}', status=200, mimetype='application/json')


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
