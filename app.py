import streamlit as st

st.set_page_config(page_title="Demos de Ciência de Dados", layout="wide")

pg = st.navigation(
    [
        st.Page("score_credito.py", title="1. Score de Crédito"),
        st.Page("churn_contratos.py", title="2. Churn de Contratos"),
        st.Page("previsao_demanda.py", title="3. Previsão de Demanda"),
    ]
)
pg.run()
