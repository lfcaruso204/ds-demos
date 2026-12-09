import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import make_credit_data

st.title("Score de Crédito")
st.caption("Simulador de chance de inadimplência e impacto da política de corte.")

FEATURES = [
    "renda_mensal",
    "idade",
    "comprometimento_renda",
    "uso_limite",
    "atrasos_12m",
    "tempo_relacionamento_meses",
    "valor_emprestimo",
]

LABELS = {
    "renda_mensal": "Renda mensal",
    "idade": "Idade",
    "comprometimento_renda": "Comprometimento de renda",
    "uso_limite": "Uso do limite",
    "atrasos_12m": "Atrasos (12m)",
    "tempo_relacionamento_meses": "Tempo de relacionamento",
    "valor_emprestimo": "Valor solicitado",
}


@st.cache_resource
def train_model():
    df = make_credit_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["default"], test_size=0.25, random_state=42, stratify=df["default"]
    )
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    pipe.fit(X_train, y_train)
    pd_test = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, pd_test)
    return pipe, X_test.assign(default=y_test.values, pd=pd_test), auc


model, eval_df, auc = train_model()

with st.expander("Simulador de chance de inadimplência (cliente individual)", expanded=True):
    s1, s2, s3, s4 = st.columns(4)
    renda = s1.number_input("Renda mensal (R$)", 1800, 50000, 7500, step=250)
    idade = s2.slider("Idade", 19, 75, 34)
    comprometimento = s3.slider("Comprometimento", 0.05, 0.90, 0.30, 0.01)
    uso_limite = s4.slider("Uso do limite", 0.00, 1.00, 0.42, 0.01)

    s5, s6, s7, s8 = st.columns(4)
    atrasos = s5.slider("Atrasos (12m)", 0, 8, 0)
    relacionamento = s6.slider("Relacionamento (meses)", 1, 120, 24)
    emprestimo = s7.number_input("Valor solicitado (R$)", 2000, 150000, 18000, step=1000)
    corte_score = s8.slider("Score mínimo p/ aprovar", 300, 900, 620, step=10)

proponente = pd.DataFrame(
    [
        {
            "renda_mensal": renda,
            "idade": idade,
            "comprometimento_renda": comprometimento,
            "uso_limite": uso_limite,
            "atrasos_12m": atrasos,
            "tempo_relacionamento_meses": relacionamento,
            "valor_emprestimo": emprestimo,
        }
    ]
)

prob_default = float(model.predict_proba(proponente)[0, 1])
score = int(np.clip(round((1.0 - prob_default) * 1000), 0, 1000))
decisao = "Aprovar" if score >= corte_score else "Revisar / Negar"

eval_scores = np.clip(np.round((1.0 - eval_df["pd"]) * 1000), 0, 1000)
aprovado_mask = eval_scores >= corte_score
aprovados = eval_df[aprovado_mask]
taxa_aprovacao = len(aprovados) / len(eval_df)
inadimplencia_aprov = aprovados["default"].mean() if len(aprovados) else 0.0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Chance de inadimplência", f"{prob_default:.1%}")
c2.metric("Score (0–1000)", score)
c3.metric("Decisão", decisao)
c4.metric("Aprovação na base", f"{taxa_aprovacao:.1%}")
c5.metric("Inadimplência aprov.", f"{inadimplencia_aprov:.1%}", f"AUC {auc:.3f}")

left, right = st.columns([1.25, 1])

with left:
    coef_df = pd.DataFrame(
        {
            "variavel": [LABELS[f] for f in FEATURES],
            "peso": model.named_steps["logisticregression"].coef_[0],
        }
    ).sort_values("peso")
    coef_df["direcao"] = np.where(coef_df["peso"] >= 0, "Aumenta risco", "Reduz risco")

    fig_bar = px.bar(
        coef_df,
        x="peso",
        y="variavel",
        color="direcao",
        orientation="h",
        title="Peso padronizado das variáveis",
        color_discrete_map={"Aumenta risco": "#D94E4E", "Reduz risco": "#2A9D8F"},
    )
    fig_bar.update_layout(height=390, yaxis_title="", xaxis_title="Coeficiente padronizado", legend_title="")
    st.plotly_chart(fig_bar, use_container_width=True)

with right:
    status = np.where(
        ~aprovado_mask,
        "Negados / Revisão",
        np.where(eval_df["default"] == 1, "Aprovados inadimplentes", "Aprovados adimplentes"),
    )
    pie_df = pd.Series(status).value_counts().reset_index()
    pie_df.columns = ["grupo", "contas"]

    fig_pie = px.pie(
        pie_df,
        names="grupo",
        values="contas",
        hole=0.45,
        title=f"Composição da carteira (corte {corte_score})",
        color="grupo",
        color_discrete_map={
            "Aprovados adimplentes": "#2A9D8F",
            "Aprovados inadimplentes": "#D94E4E",
            "Negados / Revisão": "#8D99AE",
        },
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    fig_pie.update_layout(height=390, showlegend=False)
    st.plotly_chart(fig_pie, use_container_width=True)
