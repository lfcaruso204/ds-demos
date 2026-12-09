import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error

from data import make_demand_data

st.title("Previsão de Demanda")
st.caption("Seleção automática de modelo, intervalo de confiança e decomposição.")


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


def get_candidates():
    return {
        "Ridge (tendência + sazonalidade)": lambda: Ridge(alpha=1.0),
        "Huber (robusto a picos)": lambda: HuberRegressor(max_iter=500),
        "Gradient Boosting (não linear)": lambda: GradientBoostingRegressor(
            n_estimators=120, max_depth=3, learning_rate=0.05, random_state=42
        ),
    }


@st.cache_data
def benchmark_models(df: pd.DataFrame):
    # Validação temporal em 3 janelas de 12 semanas para escolher sem vazamento
    cutoffs = [len(df) - 36, len(df) - 24, len(df) - 12]
    rows = []
    for name, factory in get_candidates().items():
        y_true_all, y_pred_all = [], []
        for cut in cutoffs:
            tr = df.iloc[:cut]
            va = df.iloc[cut : cut + 12]
            m = factory()
            m.fit(build_features(tr), tr["demanda"])
            pred = np.maximum(0, m.predict(build_features(va)))
            y_true_all.extend(va["demanda"].tolist())
            y_pred_all.extend(pred.tolist())
        y_true_arr = np.array(y_true_all)
        y_pred_arr = np.array(y_pred_all)
        wape = np.abs(y_true_arr - y_pred_arr).sum() / y_true_arr.sum()
        mae = mean_absolute_error(y_true_arr, y_pred_arr)
        rows.append({"modelo": name, "WAPE": wape, "MAE": mae})
    return pd.DataFrame(rows).sort_values("WAPE").reset_index(drop=True)


df = make_demand_data()
ranking = benchmark_models(df)
melhor_nome = ranking.loc[0, "modelo"]
melhor_wape = float(ranking.loc[0, "WAPE"])
melhor_mae = float(ranking.loc[0, "MAE"])

X_all = build_features(df)
best_model = get_candidates()[melhor_nome]()
best_model.fit(X_all, df["demanda"])

# Ridge auxiliar para separar componentes aditivos na decomposição
decomp_model = Ridge(alpha=1.0).fit(X_all, df["demanda"])
coefs = pd.Series(decomp_model.coef_, index=X_all.columns)
preco_ref = 89.9

tendencia = decomp_model.intercept_ + coefs["t"] * X_all["t"]
sazonalidade = (
    coefs["sin_52"] * X_all["sin_52"]
    + coefs["cos_52"] * X_all["cos_52"]
    + coefs["sin_26"] * X_all["sin_26"]
    + coefs["cos_26"] * X_all["cos_26"]
)
efeito_comercial = coefs["promo"] * X_all["promo"] + coefs["preco"] * (X_all["preco"] - preco_ref)
residuo = df["demanda"] - (tendencia + sazonalidade + efeito_comercial)

# Erro fora da amostra na última janela para calibrar a faixa de confiança
holdout_tr = df.iloc[:-16]
holdout_va = df.iloc[-16:]
cal_model = get_candidates()[melhor_nome]()
cal_model.fit(build_features(holdout_tr), holdout_tr["demanda"])
err_std = float(np.std(holdout_va["demanda"] - cal_model.predict(build_features(holdout_va)), ddof=1))

with st.sidebar:
    st.header("Cenário futuro")
    horizonte = st.slider("Semanas à frente", 4, 24, 12)
    promo_futura = st.checkbox("Ativar promoção", value=False)
    preco_futuro = st.slider("Preço unitário (R$)", 70.0, 105.0, 81.0 if promo_futura else 89.9, 0.5)
    conf_label, z_val = st.selectbox(
        "Índice de confiança",
        options=[("90%", 1.645), ("95%", 1.96), ("98%", 2.326)],
        index=1,
        format_func=lambda x: x[0],
    )
    lead_time = st.slider("Lead time (semanas)", 1, 6, 2)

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

prev = np.maximum(0, best_model.predict(build_features(futuro)))
# Incerteza cresce levemente com o horizonte
passo = np.sqrt(1.0 + 0.04 * np.arange(horizonte))
margem = z_val * err_std * passo

futuro["previsao"] = np.round(prev).astype(int)
futuro["limite_inf"] = np.maximum(0, np.round(prev - margem)).astype(int)
futuro["limite_sup"] = np.round(prev + margem).astype(int)
estoque_seguranca = int(np.ceil(z_val * err_std * np.sqrt(lead_time)))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Melhor modelo (WAPE)", melhor_nome.split(" (")[0])
c2.metric("WAPE validação temporal", f"{melhor_wape:.1%}")
c3.metric("MAE validação temporal", f"{melhor_mae:.1f} un.")
c4.metric(f"Estoque seg. ({conf_label})", f"{estoque_seguranca} un.")

hist = df.tail(44)
fig = go.Figure()
fig.add_trace(
    go.Scatter(x=hist["data"], y=hist["demanda"], name="Histórico", line=dict(color="#264653", width=2))
)
fig.add_trace(
    go.Scatter(
        x=pd.concat([futuro["data"], futuro["data"][::-1]]),
        y=pd.concat([futuro["limite_sup"], futuro["limite_inf"][::-1]]),
        fill="toself",
        fillcolor="rgba(42, 157, 143, 0.20)",
        line=dict(color="rgba(255,255,255,0)"),
        name=f"IC {conf_label}",
    )
)
fig.add_trace(
    go.Scatter(
        x=futuro["data"],
        y=futuro["previsao"],
        name="Previsão",
        line=dict(color="#2A9D8F", width=3, dash="dash"),
    )
)
fig.update_layout(title=f"Projeção semanal — {melhor_nome}", height=390, yaxis_title="Unidades")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Decomposição da série")
fig_dec = make_subplots(
    rows=4,
    cols=1,
    shared_xaxes=True,
    subplot_titles=("Tendência", "Sazonalidade", "Efeito de preço e promoção", "Resíduo"),
)
fig_dec.add_trace(go.Scatter(x=df["data"], y=tendencia, line=dict(color="#264653")), row=1, col=1)
fig_dec.add_trace(go.Scatter(x=df["data"], y=sazonalidade, line=dict(color="#2A9D8F")), row=2, col=1)
fig_dec.add_trace(go.Scatter(x=df["data"], y=efeito_comercial, line=dict(color="#E9C46A")), row=3, col=1)
fig_dec.add_trace(go.Scatter(x=df["data"], y=residuo, line=dict(color="#D94E4E")), row=4, col=1)
fig_dec.update_layout(height=540, showlegend=False)
st.plotly_chart(fig_dec, use_container_width=True)

with st.expander("Comparativo dos modelos testados"):
    comp = ranking.copy()
    comp["WAPE"] = (comp["WAPE"] * 100).round(2)
    comp["MAE"] = comp["MAE"].round(1)
    st.dataframe(comp, use_container_width=True)
