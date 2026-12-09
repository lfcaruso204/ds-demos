import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data import make_churn_data

st.title("Churn (Cancelamento de Contratos)")
st.caption("Simula risco por conta e prioriza retenção pelo MRR exposto.")

NUM_COLS = ["mensalidade", "meses_ativo", "chamados_90d", "uso_pct", "atraso_fatura"]
CAT_COLS = ["tipo_contrato"]


@st.cache_resource
def train_churn():
    df = make_churn_data()
    X = df[NUM_COLS + CAT_COLS]
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=7, stratify=y
    )

    prep = ColumnTransformer(
        [
            ("num", "passthrough", NUM_COLS),
            ("cat", OneHotEncoder(drop="if_binary"), CAT_COLS),
        ]
    )
    clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=7)
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    pipe.fit(X_train, y_train)

    prob = pipe.predict_proba(X_test)[:, 1]
    scored = X_test.copy()
    scored["prob_churn"] = prob
    scored["mrr_em_risco"] = scored["mensalidade"] * scored["prob_churn"]

    feat_names = list(pipe.named_steps["prep"].get_feature_names_out())
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feat_names]
    imp = pd.DataFrame(
        {"fator": clean_names, "importancia": pipe.named_steps["clf"].feature_importances_}
    ).sort_values("importancia")

    return pipe, scored.sort_values("mrr_em_risco", ascending=False), roc_auc_score(y_test, prob), imp


model, carteira, auc, importancias = train_churn()

with st.expander("Simulador de cancelamento (contrato individual)", expanded=True):
    a1, a2, a3 = st.columns(3)
    mensalidade = a1.number_input("Mensalidade (R$)", 190, 5000, 1450, step=50)
    meses_ativo = a2.slider("Meses ativo", 1, 48, 8)
    chamados = a3.slider("Chamados (90d)", 0, 8, 3)

    a4, a5, a6 = st.columns(3)
    uso_pct = a4.slider("Uso do produto", 0.05, 1.00, 0.35, 0.05)
    atraso_fatura = a5.selectbox("Atraso recente de fatura?", [0, 1], format_func=lambda x: "Sim" if x else "Não")
    tipo_contrato = a6.selectbox("Tipo de contrato", ["Mensal", "Anual"])

contrato_df = pd.DataFrame(
    [
        {
            "mensalidade": mensalidade,
            "meses_ativo": meses_ativo,
            "chamados_90d": chamados,
            "uso_pct": uso_pct,
            "atraso_fatura": atraso_fatura,
            "tipo_contrato": tipo_contrato,
        }
    ]
)
prob_individual = float(model.predict_proba(contrato_df)[0, 1])

with st.sidebar:
    st.header("Campanha de retenção")
    limiar = st.slider("Acionar contas com risco >=", 0.20, 0.85, 0.50, 0.05)
    taxa_retencao = st.slider("Conversão da retenção", 0.05, 0.50, 0.25, 0.05)
    custo_acao = st.number_input("Custo por conta (R$)", 20, 1000, 140, step=20)
    horizonte_meses = st.slider("Meses preservados", 1, 12, 6)

acionadas = carteira[carteira["prob_churn"] >= limiar]
receita_salva = (acionadas["mrr_em_risco"] * horizonte_meses * taxa_retencao).sum()
custo_total = len(acionadas) * custo_acao
saldo = receita_salva - custo_total

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Risco do contrato", f"{prob_individual:.1%}")
c2.metric("Contas acionadas", len(acionadas))
c3.metric("Receita salva", f"R$ {receita_salva:,.0f}")
c4.metric("Resultado líquido", f"R$ {saldo:,.0f}")
c5.metric("ROC AUC (teste)", f"{auc:.3f}")

plot_df = carteira.copy()
plot_df["acao"] = np.where(plot_df["prob_churn"] >= limiar, "Acionar", "Monitorar")
plot_df["risco_pct"] = plot_df["prob_churn"] * 100

g1, g2 = st.columns([1.3, 1])

with g1:
    fig_scatter = px.scatter(
        plot_df,
        x="risco_pct",
        y="mensalidade",
        size="mrr_em_risco",
        color="acao",
        hover_data=["tipo_contrato", "chamados_90d", "uso_pct"],
        title="Matriz de priorização: risco (%) x mensalidade",
        color_discrete_map={"Acionar": "#D94E4E", "Monitorar": "#8D99AE"},
    )
    fig_scatter.add_vline(x=limiar * 100, line_dash="dash", line_color="#264653")
    fig_scatter.update_layout(height=400, xaxis_title="Probabilidade de churn (%)", yaxis_title="Mensalidade (R$)")
    st.plotly_chart(fig_scatter, use_container_width=True)

with g2:
    fig_imp = px.bar(
        importancias,
        x="importancia",
        y="fator",
        orientation="h",
        title="O que mais pesa no modelo",
        color_discrete_sequence=["#2A9D8F"],
    )
    fig_imp.update_layout(height=400, yaxis_title="", xaxis_title="Importância (Random Forest)")
    st.plotly_chart(fig_imp, use_container_width=True)

with st.expander("Ver fila prioritária (top 15 por MRR em risco)"):
    tabela = acionadas.head(15).copy()
    tabela["prob_churn"] = (tabela["prob_churn"] * 100).round(1)
    tabela["mrr_em_risco"] = tabela["mrr_em_risco"].round(2)
    st.dataframe(tabela, use_container_width=True)
