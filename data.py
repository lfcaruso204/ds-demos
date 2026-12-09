import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make_credit_data(n: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    renda = rng.lognormal(mean=8.7, sigma=0.55, size=n).clip(1800, 45000)
    idade = rng.integers(19, 72, size=n)
    comprometimento = rng.beta(2.2, 4.5, size=n)
    uso_limite = rng.beta(2.0, 2.8, size=n)
    atrasos_12m = rng.poisson(0.65, size=n)
    tempo_relacionamento = rng.integers(1, 120, size=n)
    valor_emprestimo = rng.lognormal(mean=9.4, sigma=0.65, size=n).clip(2000, 120000)

    logit = (
        -2.3
        + 2.6 * comprometimento
        + 1.9 * uso_limite
        + 0.75 * atrasos_12m
        - 0.35 * np.log(renda / 5000.0)
        - 0.012 * tempo_relacionamento
        + 0.30 * (valor_emprestimo / (renda * 4.0))
    )
    default = rng.binomial(1, _sigmoid(logit))

    return pd.DataFrame(
        {
            "renda_mensal": np.round(renda, 2),
            "idade": idade,
            "comprometimento_renda": np.round(comprometimento, 3),
            "uso_limite": np.round(uso_limite, 3),
            "atrasos_12m": atrasos_12m,
            "tempo_relacionamento_meses": tempo_relacionamento,
            "valor_emprestimo": np.round(valor_emprestimo, 2),
            "default": default,
        }
    )


def make_churn_data(n: int = 2500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mensalidade = rng.uniform(190, 3200, size=n)
    meses_ativo = rng.integers(1, 48, size=n)
    chamados_90d = rng.poisson(1.4, size=n)
    uso_pct = rng.beta(3.2, 2.0, size=n)
    atraso_fatura = rng.binomial(1, 0.22, size=n)
    tipo_contrato = rng.choice(["Mensal", "Anual"], size=n, p=[0.58, 0.42])

    logit = (
        -1.35
        + 0.95 * (tipo_contrato == "Mensal").astype(float)
        + 0.42 * chamados_90d
        + 1.15 * atraso_fatura
        - 2.2 * uso_pct
        - 0.04 * meses_ativo
        + 0.00018 * mensalidade
    )
    churn = rng.binomial(1, _sigmoid(logit))

    return pd.DataFrame(
        {
            "mensalidade": np.round(mensalidade, 2),
            "meses_ativo": meses_ativo,
            "chamados_90d": chamados_90d,
            "uso_pct": np.round(uso_pct, 3),
            "atraso_fatura": atraso_fatura,
            "tipo_contrato": tipo_contrato,
            "churn": churn,
        }
    )


def make_demand_data(weeks: int = 156, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    datas = pd.date_range("2024-01-01", periods=weeks, freq="W-MON")
    t = np.arange(weeks)

    promo = rng.binomial(1, 0.22, size=weeks)
    preco_base = 89.9
    preco = np.where(promo == 1, preco_base * rng.uniform(0.80, 0.90, size=weeks), preco_base)
    sazonalidade = 1.0 + 0.22 * np.sin(2 * np.pi * t / 52.0) + 0.08 * np.cos(4 * np.pi * t / 52.0)
    tendencia = 1.0 + 0.0018 * t

    demanda = (
        420 * tendencia * sazonalidade
        + 135 * promo
        - 3.8 * (preco - preco_base)
        + rng.normal(0, 26, size=weeks)
    )
    demanda = np.maximum(50, np.round(demanda)).astype(int)

    return pd.DataFrame(
        {
            "data": datas,
            "t": t,
            "promo": promo,
            "preco": np.round(preco, 2),
            "demanda": demanda,
        }
    )
