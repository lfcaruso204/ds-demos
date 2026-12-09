import importlib.util
import subprocess
import sys
import streamlit as st

st.set_page_config(page_title="Demos de Ciência de Dados", layout="wide")

if importlib.util.find_spec("plotly") is None:
    with st.spinner("Instalando plotly neste ambiente..."):
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "plotly>=5.24"],
            capture_output=True,
            text=True,
        )
    if res.returncode != 0:
        st.error("Não consegui instalar o plotly automaticamente.")
        st.code(res.stderr or res.stdout)
        st.stop()
    st.rerun()

pg = st.navigation(
    [
        st.Page("score_credito.py", title="1. Score de Crédito"),
        st.Page("churn_contratos.py", title="2. Churn de Contratos"),
        st.Page("previsao_demanda.py", title="3. Previsão de Demanda"),
    ]
)
pg.run()
