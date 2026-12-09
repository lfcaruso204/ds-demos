import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data import make_churn_data

st.title("Churn (Cancelamento de Contratos)")
st.caption("Prioriza contas por receita em risco, não só por probabilidade.")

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
    return scored.sort_values("mrr_em_risco", ascending=False), roc_auc_score(y_test, prob)


carteira, auc = train_churn()

with st.sidebar:
    st.header("Plano de retenção")
    limiar = st.slider("Acionar contas com risco >=", 0.20, 0.85, 0.50, 0.05)
    taxa_retencao = st.slider("Conversão esperada da retenção", 0.05, 0.50, 0.25, 0.05)
    custo_acao = st.number_input("Custo por conta acionada (R$)", 20, 1000, 140, step=20)
    horizonte_meses = st.slider("Meses preservados se retido", 1, 12, 6)

acionadas = carteira[carteira["prob_churn"] >= limiar]
receita_salva = (acionadas["mrr_em_risco"] * horizonte_meses * taxa_retencao).sum()
custo_total = len(acionadas) * custo_acao
saldo = receita_salva - custo_total

c1, c2, c3, c4 = st.columns(4)
c1.metric("Contas acionadas", len(acionadas))
c2.metric("Receita salva estimada", f"R$ {receita_salva:,.0f}")
c3.metric("Custo da campanha", f"R$ {custo_total:,.0f}")
c4.metric("ROC AUC (teste)", f"{auc:.3f}")

st.metric("Resultado líquido estimado", f"R$ {saldo:,.0f}")

st.subheader("Top 15 contratos por MRR em risco")
tabela = acionadas.head(15).copy()
tabela["prob_churn"] = (tabela["prob_churn"] * 100).round(1)
tabela["mrr_em_risco"] = tabela["mrr_em_risco"].round(2)
st.dataframe(tabela, use_container_width=True)
