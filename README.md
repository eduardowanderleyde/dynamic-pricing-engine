# Dynamic Pricing & Price Elasticity Engine

Sistema interativo de **Precificação Dinâmica e Elasticidade-Preço** para E-commerce:
- **ETL & Simulador de Demanda:** histórico diário por SKU com sazonalidade, preço de concorrente e campanhas promocionais.
- **Modelagem & Elasticidade:** regressão com `scikit-learn` (`Ridge`, `RandomForest`, `GradientBoosting`) + estimativa empírica log-log de elasticidade por SKU.
- **Otimizador de Margem:** `scipy.optimize.minimize_scalar` para encontrar o preço ótimo que maximiza lucro diário respeitando margem mínima.
- **Dashboard Interativo (Streamlit + Plotly)** & **API REST (FastAPI)** prontos para rodar localmente ou via Docker + Caddy na VPS.

## Rodar localmente
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data.generate_pricing_data
python -m src.models.train_and_optimize
pytest -v
streamlit run src/dashboard/app.py
```

## Rodar na VPS (Docker)
```bash
docker compose up -d --build
```
- Dashboard: `http://127.0.0.1:8520`
- API: `http://127.0.0.1:8020/docs`
