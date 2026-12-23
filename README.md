# Rossmann Sales Prediction

Previsão de vendas diárias para as lojas da rede **Rossmann** nas próximas **6 semanas**, seguindo o ciclo **CRISP-DS** de ponta a ponta — desde a limpeza e exploração dos dados até o **deploy em produção na nuvem (Render)** e um **bot no Telegram**.

---

## Problema de Negócio

Os gerentes da Rossmann precisam prever as vendas diárias de cada loja com **6 semanas de antecedência** para apoiar decisões de estoque, escala de funcionários e planejamento de reformas/fluxo de caixa.

---

## Arquitetura em Produção

```mermaid
flowchart LR
    U["Usuário / Telegram Bot / Script"] -->|"POST /rossmann/predict (JSON)"| API["Handler.py (Flask + Gunicorn)"]
    API <-->|"data_cleaning / feature_engineering / data_preparation"| R["Rossmann.py"]
    M["model/model_xgb_tuned.ubj"] --> API
    P["parameter/*.pkl (Scalers & Encoders)"] --> R
```

- **API em produção (Render):** `https://rossmann-sales-api-7g05.onrender.com`
- **Health Check:** `GET https://rossmann-sales-api-7g05.onrender.com/health` → `{"status":"ok"}`
- **Predição:** `POST https://rossmann-sales-api-7g05.onrender.com/rossmann/predict`

---

## Metodologia (Ciclo CRISP-DS)

Todo o desenvolvimento exploratório e de modelagem está documentado em [`rossmann.ipynb`](rossmann.ipynb):

1. **Coleta de Dados:** união dos datasets `train.csv` e `store.csv` pela chave `Store`.
2. **Limpeza dos Dados:** tratamento de valores ausentes (`CompetitionDistance`, `CompetitionOpenSince*`, `Promo2Since*`, `PromoInterval`), ajuste de tipos e estatística descritiva.
3. **Exploração dos Dados (FE + EDA):** criação de hipóteses de negócio, engenharia de atributos temporais (`year`, `month`, `day`, `week_of_year`, `competition_time_month`, `promo_time_week`), filtragem de lojas fechadas/sem vendas e análises univariada, bivariada e multivariada.
4. **Modelagem dos Dados:**
   - Reescalonamento com `RobustScaler` e `MinMaxScaler`.
   - Transformação logarítmica na variável alvo (`Sales`).
   - Encoding (`One-Hot`, `LabelEncoder` e `Ordinal`).
   - Transformações cíclicas (`sin`/`cos` para `month`, `day`, `week_of_year` e `DayOfWeek`).
   - Seleção de **23 atributos** com **Boruta**.
5. **Algoritmos de Machine Learning:** comparação entre *Average Model (Baseline)*, *Linear Regression*, *Lasso*, *Random Forest Regressor* e *XGBoost Regressor*, com validação cruzada temporal (**5 dobras de 6 semanas**).
6. **Avaliação e Fine Tuning:** *Random Search* no XGBoost para otimização dos hiperparâmetros.
7. **Tradução do Erro para Negócio:** conversão de MAE/MAPE/RMSE em faturamento previsto e cenários de melhor e pior caso por loja e para toda a rede.
8. **Modelo em Produção:** exportação dos artefatos, criação de `Rossmann.py`, `Handler.py`, `test_api.py`, `rossmann_bot.py` e deploy na nuvem.

---

## Resultados de Machine Learning

### Comparação via Cross-Validation (5 dobras de 6 semanas)

| Modelo | MAE CV | MAPE CV | RMSE CV |
| :--- | :---: | :---: | :---: |
| Linear Regression | 2038.91 +/- 262.06 | 0.2949 +/- 0.0108 | 2910.41 +/- 391.49 |
| Linear Regression - Lasso | 2097.85 +/- 317.25 | 0.2897 +/- 0.0112 | 3032.24 +/- 467.59 |
| Random Forest Regressor | 826.05 +/- 202.13 | 0.1140 +/- 0.0201 | 1253.37 +/- 310.65 |
| XGBoost Regressor (base) | 1144.68 +/- 177.87 | 0.1555 +/- 0.0118 | 1676.50 +/- 262.80 |
| **XGBoost Regressor (Tuned)** | **816.29 +/- 121.11** | **0.1135 +/- 0.0107** | **1197.01 +/- 181.74** |

### Desempenho Final na Validação (Baseline vs. Modelo Otimizado)

| Modelo | MAE | MAPE | RMSE |
| :--- | :---: | :---: | :---: |
| Average Model (Baseline) | 1370.96 | 0.4662 | 1817.75 |
| **XGBoost Regressor (Tuned)** | **637.64** | **0.0910** | **955.98** |

**Melhores hiperparâmetros encontrados no Random Search:**
```python
{
    'n_estimators': 3500,
    'eta': 0.03,
    'max_depth': 9,
    'subsample': 0.5,
    'colsample_bytree': 0.9,
    'min_child_weight': 8
}
```

---

## Impacto de Negócio (Próximas 6 Semanas — Rede Total)

| Cenário | Faturamento Total Previsto |
| :--- | :---: |
| Pior Cenário (`Predictions - MAE`) | R$ 281,049,278.89 |
| **Previsão Central** | **R$ 281,763,328.00** |
| Melhor Cenário (`Predictions + MAE`) | R$ 282,477,432.72 |

---

## Otimização para Deploy Gratuito (Render — 512 MB RAM)

Durante o deploy no plano gratuito do Render, o carregamento via `pickle.load` somado à wheel CUDA padrão do XGBoost estourava o limite de 512 MB de RAM. Duas otimizações resolveram o problema:

1. **Formato nativo `.ubj` (`model.load_model`) + `gc.collect()`:** o pico de RAM caiu de **535.7 MB → 431.3 MB** (~80 MB de folga abaixo do limite), eliminando warnings de serialização e mantendo as previsões idênticas.
2. **`xgboost-cpu` no `requirements.txt`:** removeu a dependência `nvidia-nccl-cu13` (~206.6 MB), deixando o build muito mais leve e rápido.

---

## Como Executar Localmente

### 1. Criar ambiente virtual e instalar dependências
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Subir a API local
```bash
python3 Handler.py
```
A API ficará disponível em `http://127.0.0.1:5000`.

### 3. Testar a API
O script [`test_api.py`](test_api.py) já aponta para a API em produção no Render:
```bash
python3 test_api.py
```

Exemplo real de retorno obtido da API em produção:
```text
Status Code: 200

Previsão de vendas para as próximas 6 semanas:
Loja 22 -> R$ 178,475.67
Loja 24 -> R$ 382,367.15
Loja 100 -> R$ 318,040.99
```

### 4. Rodar o Bot do Telegram
Crie um bot no `@BotFather`, copie o token e execute:
```bash
export TELEGRAM_TOKEN="SEU_TOKEN_AQUI"
python3 rossmann_bot.py
```
Depois, envie `/22`, `/24` ou `/100` para o bot no Telegram.

---

## Estrutura do Repositório

```text
rossmann/
├── model/
│   └── model_xgb_tuned.ubj              # Modelo XGBoost otimizado (formato nativo)
├── parameter/
│   ├── best_params.pkl                  # Melhores hiperparâmetros
│   ├── competition_distance_scaler.pkl  # RobustScaler
│   ├── competition_time_month_scaler.pkl# RobustScaler
│   ├── promo_time_week_scaler.pkl       # MinMaxScaler
│   ├── store_type_scaler.pkl            # LabelEncoder
│   └── year_scaler.pkl                  # MinMaxScaler
├── Handler.py                           # API Flask (/health e /rossmann/predict)
├── Rossmann.py                          # Pipeline de limpeza, FE, encoding e predição
├── rossmann_bot.py                      # Bot do Telegram (polling -> API Render)
├── test_api.py                          # Script de teste da API
├── rossmann.ipynb                       # Notebook completo (ciclo CRISP-DS)
├── Procfile                             # Comando de inicialização para nuvem
├── requirements.txt                     # Dependências (com xgboost-cpu)
└── README.md
```

---

## Tecnologias Utilizadas

- **Linguagem & Dados:** Python, Pandas, NumPy
- **Machine Learning:** Scikit-learn, Boruta, XGBoost (`xgboost-cpu`)
- **API & Deploy:** Flask, Gunicorn, Render
- **Integração:** Telegram Bot API, Requests
- **Versionamento:** Git & GitHub
