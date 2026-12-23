import json
import os
import time

import pandas as pd
import requests

# Token obtido no @BotFather (defina via variável de ambiente TELEGRAM_TOKEN)
TOKEN = os.environ.get('TELEGRAM_TOKEN', '').strip()

# URL da sua API em produção no Render
ROSSMANN_API_URL = os.environ.get(
    'ROSSMANN_API_URL',
    'https://rossmann-sales-api-7g05.onrender.com/rossmann/predict'
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Carrega os CSVs de teste e lojas uma única vez na inicialização
df_test_raw = pd.read_csv(os.path.join(BASE_DIR, 'test.csv'), low_memory=False)
df_store_raw = pd.read_csv(os.path.join(BASE_DIR, 'store.csv'), low_memory=False)
df_merged = pd.merge(df_test_raw, df_store_raw, how='left', on='Store')


def send_message(chat_id: int, text: str) -> None:
    url = f'https://api.telegram.org/bot{TOKEN}/sendMessage'
    requests.post(url, json={'chat_id': chat_id, 'text': text}, timeout=30)


def load_store_data(store_id: int):
    df_test = df_merged[df_merged['Store'] == store_id].copy()

    if df_test.empty:
        return None

    # Mantém apenas dias em que a loja está aberta
    df_test = df_test[df_test['Open'] != 0]
    df_test = df_test[~df_test['Open'].isnull()]
    df_test = df_test.drop('Id', axis=1)

    if df_test.empty:
        return None

    return json.dumps(df_test.to_dict(orient='records'))


def predict(data_json: str) -> pd.DataFrame:
    headers = {'Content-type': 'application/json'}
    r = requests.post(ROSSMANN_API_URL, data=data_json, headers=headers, timeout=120)
    r.raise_for_status()
    rows = r.json()
    return pd.DataFrame(rows, columns=rows[0].keys())


def parse_store_id(text: str):
    cleaned = text.strip().lstrip('/')
    try:
        return int(cleaned)
    except ValueError:
        return None


def handle_message(chat_id: int, text: str) -> None:
    text = (text or '').strip()

    if text in ('/start', '/help'):
        send_message(
            chat_id,
            'Olá! Eu sou o Rossmann Sales Bot.\n'
            'Envie o número de uma loja (ex.: /22 ou 22) para receber '
            'a previsão de vendas das próximas 6 semanas.'
        )
        return

    store_id = parse_store_id(text)
    if store_id is None:
        send_message(chat_id, 'ID de loja inválido. Envie apenas o número da loja, por exemplo: /22')
        return

    data_json = load_store_data(store_id)
    if data_json is None:
        send_message(chat_id, f'A loja {store_id} não está disponível para previsão.')
        return

    send_message(chat_id, f'Calculando previsão para a loja {store_id}...')

    try:
        df_pred = predict(data_json)
        total_sales = df_pred['prediction'].sum()
        avg_daily = df_pred['prediction'].mean()
        open_days = len(df_pred)

        msg = (
            f'Previsão para a Loja {store_id} (próximas 6 semanas):\n'
            f'Total previsto: R$ {total_sales:,.2f}\n'
            f'Média diária: R$ {avg_daily:,.2f}\n'
            f'Dias abertos no período: {open_days}'
        )
        send_message(chat_id, msg)
    except Exception as exc:
        print(f'Erro ao consultar a API para loja {store_id}: {exc}')
        send_message(
            chat_id,
            'Não consegui obter a previsão agora (a API pode estar iniciando). Tente novamente em alguns segundos.'
        )


def run_polling() -> None:
    if not TOKEN:
        raise RuntimeError(
            'Defina a variável de ambiente TELEGRAM_TOKEN antes de rodar o bot.\n'
            'Exemplo: export TELEGRAM_TOKEN="123456:ABC..."'
        )

    print('Rossmann Bot iniciado! Aguardando mensagens no Telegram...')
    offset = None

    while True:
        try:
            params = {'timeout': 30}
            if offset is not None:
                params['offset'] = offset

            url = f'https://api.telegram.org/bot{TOKEN}/getUpdates'
            resp = requests.get(url, params=params, timeout=40)
            resp.raise_for_status()
            data = resp.json()

            for update in data.get('result', []):
                offset = update['update_id'] + 1
                message = update.get('message')
                if not message or 'text' not in message:
                    continue

                chat_id = message['chat']['id']
                text = message['text']
                print(f'Mensagem recebida de {chat_id}: {text}')
                handle_message(chat_id, text)

        except KeyboardInterrupt:
            print('\nBot encerrado.')
            break
        except Exception as exc:
            print(f'Erro no polling: {exc}')
            time.sleep(3)


if __name__ == '__main__':
    run_polling()
