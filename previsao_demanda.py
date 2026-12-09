import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from data import make_demand_data

st.title("Previsão de Demanda")
st.caption("Conecta previsão semanal com promoção e estoque de segurança.")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "t": df["t"],
            "sin_52": np.sin(2 * np.pi * df["t"] / 52.0),
            "cos_52": np.cos(2 * np.pi * df["t"] / 52.0),
            "sin_26": np.sin(4 * np.pi * df["t"] / 52.0),
            "cos_26": np.cos(4 * np.pi * df["t"] / 52.0),
            "promo": df["promo"],
            "preco": df["preco"],
        }
    )


df = make_demand_data()
holdout = 16
train_df = df.iloc[:-holdout].copy()
test_df = df.iloc[-holdout:].copy()

model = Ridge(alpha=1.0)
model.fit(build_features(train_df), train_df["demanda"])

test_pred = np.maximum(0, model.predict(build_features(test_df)))
residuos = train_df["demanda"] - model.predict(build_features(train_df))
desvio = float(np.std(residuos, ddof=1))
mae = mean_absolute_error(test_df["demanda"], test_pred)
wape = np.abs(test_df["demanda"] - test_pred).sum() / test_df["demanda"].sum()

with st.sidebar:
    st.header("Cenário futuro")
    horizonte = st.slider("Semanas à frente", 4, 24, 12)
    promo_futura = st.checkbox("Ativar promoção nas próximas semanas", value=False)
    preco_futuro = st.slider("Preço unitário (R$)", 70.0, 105.0, 81.0 if promo_futura else 89.9, 0.5)
    z_servico = st.selectbox(
        "Nível de serviço",
        options=[("90%", 1.28), ("95%", 1.65), ("98%", 2.05)],
        index=1,
        format_func=lambda x: x[0],
    )[1]
    lead_time = st.slider("Lead time de reposição (semanas)", 1, 6, 2)

ultimo_t = int(df["t"].iloc[-1])
ultima_data = df["data"].iloc[-1]
futuro = pd.DataFrame(
    {
        "data": pd.date_range(ultima_data + pd.Timedelta(weeks=1), periods=horizonte, freq="W-MON"),
        "t": np.arange(ultimo_t + 1, ultimo_t + 1 + horizonte),
        "promo": int(promo_futura),
        "preco": preco_futuro,
    }
)
futuro["previsao"] = np.maximum(0, np.round(model.predict(build_features(futuro)))).astype(int)
estoque_seguranca = int(np.ceil(z_servico * desvio * np.sqrt(lead_time)))

c1, c2, c3 = st.columns(3)
c1.metric("MAE (últimas 16 semanas)", f"{mae:.1f} un.")
c2.metric("WAPE (últimas 16 semanas)", f"{wape:.1%}")
c3.metric("Estoque de segurança", f"{estoque_seguranca} un.")

historico = df[["data", "demanda"]].tail(40).set_index("data")
projecao = futuro[["data", "previsao"]].set_index("data")
st.line_chart(historico.join(projecao, how="outer"))

futuro["compra_sugerida"] = futuro["previsao"] + estoque_seguranca
st.dataframe(futuro[["data", "preco", "promo", "previsao", "compra_sugerida"]], use_container_width=True)
