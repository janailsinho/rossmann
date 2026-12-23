import json

import pandas as pd
import requests

# URL da API em produção (Render)
URL = 'https://rossmann-sales-api-7g05.onrender.com/rossmann/predict'

# Carrega dados de teste e cadastro das lojas
df_test_raw = pd.read_csv('test.csv', low_memory=False)
df_store_raw = pd.read_csv('store.csv', low_memory=False)

# Une test + store
df_test = pd.merge(df_test_raw, df_store_raw, how='left', on='Store')

# Escolhe algumas lojas para teste (remova o filtro para testar todas)
stores_to_test = [22, 24, 100]
df_sample = df_test[df_test['Store'].isin(stores_to_test)].copy()

# Remove linhas onde a loja está fechada ou Open é nulo
df_sample = df_sample[df_sample['Open'] != 0]
df_sample = df_sample[~df_sample['Open'].isnull()]

# Remove coluna Id antes de enviar
df_sample = df_sample.drop('Id', axis=1)

# Converte o DataFrame para JSON
data = json.dumps(df_sample.to_dict(orient='records'))

# Faz a requisição POST para a API
header = {'Content-type': 'application/json'}
r = requests.post(URL, data=data, headers=header, timeout=60)
print(f'Status Code: {r.status_code}')
r.raise_for_status()

# Converte a resposta em DataFrame
d1 = pd.DataFrame(r.json(), columns=r.json()[0].keys())

# Soma as previsões por loja (próximas 6 semanas)
d2 = d1[['Store', 'prediction']].groupby('Store').sum().reset_index()

print('\nPrevisão de vendas para as próximas 6 semanas:')
for i in range(len(d2)):
    print(f"Loja {int(d2.loc[i, 'Store'])} -> R$ {d2.loc[i, 'prediction']:,.2f}")
