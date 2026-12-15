"""Interactive Streamlit Dashboard for Dynamic Pricing & Price Elasticity."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data.generate_pricing_data import SKU_CATALOG
from src.models.train_and_optimize import estimate_sku_elasticities, optimize_price_for_context

HISTORY_PATH = Path(os.getenv("PRICING_HISTORY_PATH", "data/processed/pricing_history.csv"))
MODEL_PATH = Path(os.getenv("PRICING_MODEL_PATH", "models/demand_model.joblib"))
METRICS_PATH = Path(os.getenv("PRICING_METRICS_PATH", "models/metrics.json"))

st.set_page_config(
    page_title="Dynamic Pricing & Elasticity Engine",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 3.1rem;
    padding-bottom: 2rem;
    max-width: 1320px;
}
.hero-banner {
    background: linear-gradient(135deg, rgba(22, 163, 74, 0.14), rgba(37, 99, 235, 0.14));
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 0.75rem;
}
.hero-title {
    font-size: 1.85rem;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.02em;
}
.hero-sub {
    color: #94a3b8;
    font-size: 0.92rem;
    margin-top: 0.25rem;
}
.badge-pill {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: rgba(22, 163, 74, 0.18);
    color: #4ade80;
    border: 1px solid rgba(74, 222, 128, 0.35);
    margin-right: 0.4rem;
}
div[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.45);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 12px;
    padding: 0.85rem 1rem;
}
div[data-testid="stMetricLabel"] {
    font-size: 0.82rem;
    color: #94a3b8;
}
.explain-box {
    background: rgba(37, 99, 235, 0.12);
    border-left: 4px solid #3b82f6;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin: 0.75rem 0 1rem 0;
    font-size: 0.94rem;
}
</style>
"""


@st.cache_data
def load_history() -> pd.DataFrame:
    return pd.read_csv(HISTORY_PATH)


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.dialog("Tutorial: Como funciona este projeto (Passo a Passo)", width="large")
def show_tutorial_dialog() -> None:
    st.markdown(
        """
Este painel mostra, na prática, um pipeline completo de **Ciência de Dados aplicada a Precificação Dinâmica**:

### Passo 1 — Base Histórica & Engenharia de Atributos (ETL)
- Para cada SKU, coletamos diariamente: **preço praticado**, **custo unitário**, **preço do concorrente**, **fim de semana**, **campanha promocional**, **mês (sazonalidade)** e **unidades vendidas**.
- Na aba **Meus Dados (Upload CSV)**, você pode inclusive subir sua própria planilha real de vendas.

### Passo 2 — Cálculo da Elasticidade-Preço (Log-Log)
- Estimamos a sensibilidade de cada produto usando regressão log-log (`log(vendas) ~ log(preço)`).
- **Como interpretar:** se a elasticidade for **`-2,0`**, cada **1% de redução no preço** tende a aumentar as vendas em **~2%**.

### Passo 3 — Previsão de Demanda com Machine Learning Monotônico
- Treinamos e comparamos `Ridge`, `RandomForest` e `HistGradientBoostingRegressor`.
- Aplicamos **restrições monotônicas (`monotonic_cst`)** para garantir que **preço maior nunca gere demanda maior**, eliminando picos artificiais na curva.

### Passo 4 — Otimização de Lucro (`SciPy`)
- O algoritmo (`minimize_scalar`) testa preços entre o piso (definido pela **Margem Mínima Exigida**) e o teto, maximizando:
  **`Lucro Diário = (Preço - Custo) × Demanda Prevista(Preço)`**.
- Por isso às vezes baixar o preço aumenta o lucro total: o ganho de volume compensa a margem unitária menor.

### Passo 5 — Arquitetura em Produção (Docker + FastAPI + Caddy)
- **API (`FastAPI`):** calcula previsões e otimizações em `/optimize`.
- **Dashboard (`Streamlit + Plotly`):** interface interativa conectada ao modelo.
- **Infra:** containers Docker rodando na VPS atrás de proxy reverso Caddy com HTTPS automático.
        """
    )


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if not HISTORY_PATH.exists() or not MODEL_PATH.exists() or not METRICS_PATH.exists():
        st.error("Dados ou modelo não encontrados. Execute o ETL e o treinamento primeiro.")
        return

    df = load_history()
    metrics = load_metrics()
    model = load_model()

    best_name = metrics["best_model"]
    best_r2 = metrics["candidates"][best_name]["r2"]

    st.markdown(
        f"""
        <div class="hero-banner">
            <div>
                <span class="badge-pill">Modelo Ativo: {best_name}</span>
                <span class="badge-pill">R² {best_r2:.3f}</span>
                <span class="badge-pill">{len(SKU_CATALOG)} SKUs</span>
            </div>
            <div class="hero-title">Dynamic Pricing &amp; Price Elasticity Engine</div>
            <div class="hero-sub">
                Simulador interativo de precificação ótima com restrição monotônica de demanda e otimização de margem.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    act1, act2, _ = st.columns([1.2, 1.2, 4.6])
    with act1:
        if st.button("Tutorial Passo a Passo", use_container_width=True, type="primary"):
            show_tutorial_dialog()
    with act2:
        st.link_button(
            "API Docs (Swagger)",
            "https://api-pricing.108-174-149-90.sslip.io/docs",
            use_container_width=True,
        )

    # Sidebar simulator controls + quick presets
    st.sidebar.header("Simulador de Preço Ótimo")
    sku_labels = {f"{item['sku']} — {item['name']}": (idx, item) for idx, item in enumerate(SKU_CATALOG)}
    selected_label = st.sidebar.selectbox("Produto (SKU)", list(sku_labels.keys()))
    sku_idx, sku_info = sku_labels[selected_label]

    preset = st.sidebar.radio(
        "Cenário Rápido",
        ["Personalizado", "Dia Normal", "Concorrente Mais Barato (-15%)", "Campanha / Fim de Semana"],
        index=0,
    )

    default_comp = float(sku_info["base_price"])
    default_weekend = False
    default_promo = False
    if preset == "Concorrente Mais Barato (-15%)":
        default_comp = round(float(sku_info["base_price"]) * 0.85, 2)
    elif preset == "Campanha / Fim de Semana":
        default_weekend = True
        default_promo = True

    comp_price = st.sidebar.slider(
        "Preço do Concorrente (R$)",
        min_value=float(round(sku_info["base_cost"] * 1.1, 2)),
        max_value=float(round(sku_info["base_price"] * 1.5, 2)),
        value=float(max(round(sku_info["base_cost"] * 1.1, 2), default_comp)),
        step=1.0,
    )
    min_margin = st.sidebar.slider("Margem Mínima Exigida (%)", 10, 60, 20, 5) / 100.0
    is_weekend = int(st.sidebar.checkbox("Fim de Semana", value=default_weekend))
    is_promo = int(st.sidebar.checkbox("Campanha Promocional Ativa", value=default_promo))
    month = st.sidebar.slider("Mês (Sazonalidade)", 1, 12, 12)

    emp_elasticity = metrics["estimated_elasticities"].get(sku_info["sku"], sku_info["elasticity"])

    opt = optimize_price_for_context(
        model=model,
        sku_idx=sku_idx,
        unit_cost=sku_info["base_cost"],
        competitor_price=comp_price,
        base_price=sku_info["base_price"],
        is_weekend=is_weekend,
        is_promo_campaign=is_promo,
        month=month,
        min_margin_pct=min_margin,
        elasticity=emp_elasticity,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Preço Base", f"R$ {opt['baseline_price']:.2f}", f"Custo: R$ {sku_info['base_cost']:.2f}")
    k2.metric(
        "Preço Ótimo Sugerido",
        f"R$ {opt['optimal_price']:.2f}",
        f"{((opt['optimal_price'] / opt['baseline_price']) - 1) * 100:+.1f}% vs base",
    )
    k3.metric(
        "Lucro Diário Esperado",
        f"R$ {opt['expected_profit']:,.2f}",
        f"{opt['profit_lift_pct']:+.1f}% vs base",
    )
    k4.metric("Elasticidade Estimada", f"{emp_elasticity:.2f}", f"Margem Ótima: {opt['optimal_margin_pct']:.1f}%")

    st.markdown(
        f'<div class="explain-box"><strong>Por que esse preço?</strong> {opt["explanation"]}</div>',
        unsafe_allow_html=True,
    )

    tab_sim, tab_hist, tab_model, tab_csv = st.tabs(
        [
            "📈 Curva Demanda x Lucro",
            "📊 Histórico & Elasticidade",
            "🤖 Benchmark de Modelos",
            "📂 Meus Dados (Upload CSV)",
        ]
    )

    with tab_sim:
        comp_table = pd.DataFrame(
            [
                {
                    "Cenário": "Atual (Preço Base)",
                    "Preço (R$)": f"R$ {opt['baseline_price']:.2f}",
                    "Margem (%)": f"{opt['baseline_margin_pct']:.1f}%",
                    "Unidades / dia": f"{opt['baseline_units']:.1f}",
                    "Receita / dia": f"R$ {opt['baseline_revenue']:,.2f}",
                    "Lucro / dia": f"R$ {opt['baseline_profit']:,.2f}",
                },
                {
                    "Cenário": "Ótimo Sugerido",
                    "Preço (R$)": f"R$ {opt['optimal_price']:.2f}",
                    "Margem (%)": f"{opt['optimal_margin_pct']:.1f}%",
                    "Unidades / dia": f"{opt['expected_units']:.1f}",
                    "Receita / dia": f"R$ {opt['expected_revenue']:,.2f}",
                    "Lucro / dia": f"R$ {opt['expected_profit']:,.2f}",
                },
            ]
        )
        st.subheader("Comparativo: Atual vs. Ótimo")
        st.dataframe(comp_table, use_container_width=True, hide_index=True)

        curve_df = pd.DataFrame(opt["curve"])

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=curve_df["price"],
                y=curve_df["expected_profit"],
                name="Lucro Esperado (R$/dia)",
                mode="lines+markers",
                line=dict(color="#22c55e", width=3),
                marker=dict(size=6),
                hovertemplate="Preço: R$ %{x:.2f}<br>Lucro: R$ %{y:,.2f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=curve_df["price"],
                y=curve_df["expected_revenue"],
                name="Receita Esperada (R$/dia)",
                mode="lines",
                line=dict(color="#60a5fa", width=2, dash="dot"),
                yaxis="y2",
                hovertemplate="Preço: R$ %{x:.2f}<br>Receita: R$ %{y:,.2f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[opt["optimal_price"]],
                y=[opt["expected_profit"]],
                name="Ponto Ótimo",
                mode="markers",
                marker=dict(color="#ef4444", size=13, symbol="star"),
                hovertemplate="Ótimo: R$ %{x:.2f}<br>Lucro Máx: R$ %{y:,.2f}<extra></extra>",
            )
        )
        fig.add_vline(
            x=opt["optimal_price"],
            line_dash="dash",
            line_color="#ef4444",
            annotation_text=f"Ótimo: R$ {opt['optimal_price']:.2f}",
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.45)",
            title=f"Otimização de Preço — {sku_info['name']}",
            xaxis_title="Preço Unitário (R$)",
            yaxis=dict(title="Lucro Diário (R$)"),
            yaxis2=dict(title="Receita Diária (R$)", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.12),
            height=430,
        )
        st.plotly_chart(fig, use_container_width=True)

        fig_dem = px.area(
            curve_df,
            x="price",
            y="expected_units",
            markers=True,
            title="Curva de Demanda Prevista (Monotônica: Unidades/dia x Preço)",
            labels={"price": "Preço (R$)", "expected_units": "Unidades/dia"},
        )
        fig_dem.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.45)",
            height=340,
        )
        st.plotly_chart(fig_dem, use_container_width=True)

    with tab_hist:
        sku_df = df[df["sku"] == sku_info["sku"]]
        fig_scat = px.scatter(
            sku_df,
            x="unit_price",
            y="units_sold",
            color="is_promo_campaign",
            title=f"Observações Históricas: Preço vs Unidades Vendidas ({sku_info['sku']})",
            labels={"unit_price": "Preço (R$)", "units_sold": "Unidades Vendidas", "is_promo_campaign": "Promoção"},
        )
        fig_scat.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.45)",
        )
        st.plotly_chart(fig_scat, use_container_width=True)

        el_df = pd.DataFrame(
            [{"sku": k, "elasticidade_empirica": v} for k, v in metrics["estimated_elasticities"].items()]
        ).sort_values("elasticidade_empirica")
        fig_el = px.bar(
            el_df,
            x="sku",
            y="elasticidade_empirica",
            color="elasticidade_empirica",
            color_continuous_scale="RdYlGn_r",
            title="Elasticidade-Preço Estimada por SKU (mais negativo = mais sensível a preço)",
        )
        fig_el.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.45)",
        )
        st.plotly_chart(fig_el, use_container_width=True)

    with tab_model:
        comp_df = pd.DataFrame(
            [{"modelo": name, **vals} for name, vals in metrics["candidates"].items()]
        )
        st.subheader("Comparação de Modelos de Previsão de Demanda")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.info(
            "O modelo selecionado usa `HistGradientBoostingRegressor` com restrição monotônica (`monotonic_cst`) "
            "para garantir que aumentos de preço nunca aumentem artificialmente a demanda prevista."
        )

    with tab_csv:
        st.subheader("Analise seus próprios produtos via CSV")
        st.write("Suba um CSV com as colunas obrigatórias: `sku`, `unit_price`, `unit_cost`, `units_sold`.")
        template_csv = df[["sku", "unit_price", "unit_cost", "units_sold"]].head(30).to_csv(index=False)
        st.download_button(
            "Baixar modelo CSV de exemplo",
            data=template_csv,
            file_name="modelo_vendas_elasticidade.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Enviar planilha CSV", type=["csv"])
        if uploaded is not None:
            user_df = pd.read_csv(uploaded)
            required = {"sku", "unit_price", "unit_cost", "units_sold"}
            if not required.issubset(set(user_df.columns)):
                st.error(f"Colunas faltando: {sorted(required - set(user_df.columns))}")
            else:
                user_el = estimate_sku_elasticities(user_df)
                rows = []
                for sku_key, grp in user_df.groupby("sku"):
                    el = user_el[str(sku_key)]
                    avg_cost = float(grp["unit_cost"].mean())
                    avg_price = float(grp["unit_price"].mean())
                    if el < -1.05:
                        rec_price = max(avg_cost * 1.15, avg_cost * (el / (1.0 + el)))
                    else:
                        rec_price = avg_price * 1.05
                    rows.append(
                        {
                            "SKU": str(sku_key),
                            "Observações": len(grp),
                            "Custo Médio (R$)": round(avg_cost, 2),
                            "Preço Médio Atual (R$)": round(avg_price, 2),
                            "Elasticidade Estimada": el,
                            "Preço Sugerido (R$)": round(rec_price, 2),
                        }
                    )
                st.success(f"Análise concluída para {len(rows)} SKUs!")
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
