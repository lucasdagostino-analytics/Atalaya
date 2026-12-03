"""Lotes de reservas hechas juntas, las dos variables de lote y el historial de la agencia y la empresa.

La misma definición la usan el módulo 2 (2.1.2), utils_residual.q_residual() y el módulo 4.
"""
import numpy as np
import pandas as pd

COLS_LOTE = ["hotel", "arrival_date", "lead_time", "agent", "company",
             "market_segment", "distribution_channel", "customer_type"]
VARIABLES_LOTE = ["tam_lote", "frac_lote_cancelada"]
# tam_lote se cuenta solo donde un intermediario reserva para un grupo; en el resto de los segmentos vale 1
SEGMENTOS_LOTE = ["Groups", "Offline TA/TO"]
_ORIGEN = np.datetime64("2000-01-01", "D").astype(np.int64)
_ESCALA = 100_000            # días posibles por lote en la clave (id_lote, día)


def _dias(fechas):
    """Días desde 2000-01-01 (vector de enteros)."""
    d = np.asarray(pd.to_datetime(fechas), dtype="datetime64[D]").astype(np.int64) - _ORIGEN
    assert (d >= 0).all() and (d < _ESCALA).all(), "fecha fuera del rango de la clave"
    return d


def definir_lotes(df, restringir=True):
    """id_lote y tam_lote de cada fila de `df` (el parquet limpio completo, sin reordenar).

    id_lote se arma igual para todas las reservas. Con restringir=True (la definición que usan los modelos),
    tam_lote se cuenta solo en SEGMENTOS_LOTE y vale 1 en el resto; con False, es el tamaño del lote en todos
    los segmentos (definición amplia, solo para describir). Como el segmento es parte del lote, todas las
    reservas de un lote quedan del mismo lado de la restricción. Devuelve dos arrays alineados con df."""
    k = df[COLS_LOTE].copy()
    k["arrival_date"] = pd.to_datetime(k["arrival_date"])
    id_lote = k.groupby(COLS_LOTE, dropna=False, sort=True).ngroup().to_numpy()
    tam = np.bincount(id_lote)[id_lote]
    if restringir:
        tam = np.where(df["market_segment"].isin(SEGMENTOS_LOTE).to_numpy(), tam, 1)
    return id_lote, tam


def eventos_cancelacion(df):
    """Claves ordenadas (id_lote, día de cancelación) de las reservas canceladas de `df`.

    `df` necesita id_lote, is_canceled y reservation_status_date (la fecha de la cancelación)."""
    c = df[df["is_canceled"] == 1]
    return np.sort(c["id_lote"].to_numpy(np.int64) * _ESCALA + _dias(c["reservation_status_date"]))


def frac_lote_cancelada(id_lote, tam_lote, t, is_canceled, status_date, eventos):
    """Parte de las OTRAS reservas del lote ya canceladas en el momento de decidir t.

    Cuenta las cancelaciones del lote con fecha <= t (solo lo conocido en t), descuenta la propia si
    corresponde y divide por tam_lote - 1. Vale 0 si tam_lote = 1."""
    id_lote = np.asarray(id_lote, np.int64)
    tam = np.asarray(tam_lote, float)
    t_dia = _dias(t)
    base = id_lote * _ESCALA
    n = (np.searchsorted(eventos, base + t_dia, side="right")
         - np.searchsorted(eventos, base, side="left")).astype(float)
    propia = (np.asarray(is_canceled) == 1) & (_dias(status_date) <= t_dia)
    n = n - propia
    assert (n >= 0).all()
    return np.where(tam > 1, n / np.maximum(tam - 1, 1), 0.0)


def agregar_frac(v, eventos, t=None):
    """Agrega frac_lote_cancelada a `v` (filas con id_lote, tam_lote, is_canceled,
    reservation_status_date). El momento de decidir es `t` o, si no se pasa, arrival_date - h."""
    if t is None:
        t = v["arrival_date"] - pd.to_timedelta(v["h"], unit="D")
    v["frac_lote_cancelada"] = frac_lote_cancelada(v["id_lote"], v["tam_lote"], t, v["is_canceled"],
                                                   v["reservation_status_date"], eventos)
    return v


# ---------------- Historial de la agencia y de la empresa ----------------
M_HIST = 20          # lotes de "pseudohistorial" con la tasa del hotel; fijado de antemano
VARIABLES_HIST = ["hist_cancel_agente", "n_hist_agente", "hist_cancel_empresa", "n_hist_empresa"]


def tabla_lotes(df):
    """Un registro por lote: hotel, agencia, empresa, llegada y fracción de sus habitaciones que se canceló."""
    t = df.groupby("id_lote", sort=True).agg(
        hotel=("hotel", "first"), agent=("agent", "first"), company=("company", "first"),
        arrival_date=("arrival_date", "first"), frac=("is_canceled", "mean"))
    t["dia"] = _dias(t["arrival_date"])
    return t


def _indice(lotes, cols):
    ent = pd.MultiIndex.from_frame(lotes[cols].drop_duplicates().sort_values(cols))
    code = ent.get_indexer(pd.MultiIndex.from_frame(lotes[cols]))
    clave = code.astype(np.int64) * _ESCALA + lotes["dia"].to_numpy(np.int64)
    orden = np.argsort(clave, kind="stable")
    cum = np.concatenate([[0.0], np.cumsum(lotes["frac"].to_numpy(float)[orden])])
    return {"cols": list(cols), "ent": ent, "clave": clave[orden], "cum": cum}


def indice_historial(df):
    """Índices para consultar el historial por hotel, (hotel, agencia) y (hotel, empresa).

    `df` es el parquet limpio completo con id_lote. La unidad es el lote: cada uno aporta la fracción de sus
    habitaciones que se canceló."""
    lotes = tabla_lotes(df)
    return {"hotel": _indice(lotes, ["hotel"]), "agente": _indice(lotes, ["hotel", "agent"]),
            "empresa": _indice(lotes, ["hotel", "company"])}


def _consultar(ix, filas, d_dia):
    """Cantidad y suma de fracciones de los lotes de la entidad de cada fila con llegada ANTERIOR a d."""
    code = ix["ent"].get_indexer(pd.MultiIndex.from_frame(filas[ix["cols"]]))
    base = np.maximum(code, 0).astype(np.int64) * _ESCALA
    lo = np.searchsorted(ix["clave"], base, side="left")
    hi = np.searchsorted(ix["clave"], base + d_dia, side="left")
    n = np.where(code >= 0, hi - lo, 0)
    s = np.where(code >= 0, ix["cum"][hi] - ix["cum"][lo], 0.0)
    return n, s


def agregar_historial(v, indice, t, sufijo="", m=M_HIST):
    """Agrega las cuatro variables de historial a `v` (filas con hotel, agent y company), con fecha de
    referencia `t` (escalar o una por fila). Solo usa lotes con llegada anterior a t.

    hist = (suma de fracciones de los lotes previos + m·p) / (lotes previos + m), con p = tasa media de los lotes
    del hotel con llegada anterior a t. Sin agencia (agent = 0) es una entidad propia; sin empresa (company = 0)
    deja la variable faltante."""
    d = np.broadcast_to(_dias(t), (len(v),)).astype(np.int64)
    nh, sh = _consultar(indice["hotel"], v, d)
    p = np.where(nh > 0, sh / np.maximum(nh, 1), np.nan)
    na, sa = _consultar(indice["agente"], v, d)
    ne, se = _consultar(indice["empresa"], v, d)
    sin_emp = v["company"].to_numpy() == 0
    v["hist_cancel_agente" + sufijo] = (sa + m * p) / (na + m)
    v["n_hist_agente" + sufijo] = na.astype(float)
    v["hist_cancel_empresa" + sufijo] = np.where(sin_emp, np.nan, (se + m * p) / (ne + m))
    v["n_hist_empresa" + sufijo] = np.where(sin_emp, np.nan, ne.astype(float))
    return v
