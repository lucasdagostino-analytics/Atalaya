# -*- coding: utf-8 -*-
"""Atalaya: lógica del panel del administrador.

Toda decisión se calcula llamando a utils_decisiones.py (copia sin modificar del de la tesis). Acá solo se arman
las vistas combinando lo que devuelven esas funciones, y se dibujan los gráficos. Los riesgos de cada reserva (al
reservar y hoy) y sus explicaciones vienen precalculados por preparar_demo.py: la app no carga ningún modelo.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.special import expit

from utils_decisiones import (PERFILES, UNIFORME, cargar_supuestos, backtest_sobreventa, sobreventa,
                              porcentaje_deposito, politica_deposito, reservas_deposito, resultado_minlos,
                              estadia_minima)

DATOS = Path(__file__).resolve().parent / "datos"

# ----------------------------------------------------------------------------------------------- sistema visual
# Los mismos colores y tipografía de la presentación (presentacion/atalaya_v2/armar_presentacion.py)
PALETA = {
    "fondo": "#FDFCF9", "blanco": "#FFFFFF", "borde": "#E3DED3",
    "noche": "#13294B", "pizarra": "#2B3F63", "gris": "#66728A", "gris_m": "#9AA3B5", "gris_c": "#C9CED8",
    "azul": "#2F6FB2", "celeste": "#E5EEF8", "tinte": "#F3F6FA", "gris_f": "#EEF0F4",
    "verde": "#2F7558", "terra": "#B4532A", "terra_f": "#F6E3DB", "ambar": "#9A6A12", "ambar_f": "#FBF1DC",
}
FUENTE = "'Segoe UI', 'Segoe UI Web (West European)', system-ui, -apple-system, sans-serif"
# Tramos del calendario: demanda neta esperada (P50) sobre la capacidad. Los cortes de 95% (noche de alta demanda,
# U·C) y 100% son los de la tesis. Como en temporada alta casi todas las noches caen entre 90% y 100%, ese rango va
# partido en tres colores bien distintos; el corte de 98% es solo visual.
TRAMOS = [(0.00, 0.90, "Menos de 90%", "#FFFFFF", PALETA["pizarra"]),
          (0.90, 0.95, "90% a 95%", "#E5EEF8", PALETA["pizarra"]),
          (0.95, 0.98, "95% a 98%", "#F6D9A8", PALETA["noche"]),
          (0.98, 1.00, "98% a 100%", "#E08A62", PALETA["noche"]),
          (1.00, 9.00, "100% o más", "#A8432A", "#FFFFFF")]

# ----------------------------------------------------------------------------------------------- textos
HOTELES = {"City": "City Hotel", "Resort": "Resort Hotel"}
CIUDAD = {"City": "Lisboa", "Resort": "Algarve"}
NOMBRE_PERFIL = {"equilibrado": "Equilibrado", "prudente": "Prudente"}
OTRO = {"equilibrado": "prudente", "prudente": "equilibrado"}
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
DIAS_C = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
MESES = {1: "enero", 2: "febrero", 3: "marzo", 4: "abril", 5: "mayo", 6: "junio", 7: "julio", 8: "agosto",
         9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre"}
POL_REGLA = "regla fija (promedio por temporada)"
SLIDERS = {     # los cuatro supuestos que se mueven (celda 6.4): texto, mínimo, máximo, paso
    "k_walk": ("Costo de reubicar a un huésped (veces la tarifa)", 1.0, 4.0, 0.1),
    "cv": ("Costo variable de una habitación ocupada (parte de la tarifa)", 0.05, 0.50, 0.01),
    "DESISTE": ("Clientes que desisten ante un depósito del 25%", 0.0, 0.50, 0.01),
    "DISUASION": ("Baja de las cancelaciones con un depósito del 25%", 0.0, 0.40, 0.01)}
SEGMENTO = {"Online TA": "Agencia online", "Offline TA/TO": "Agencia tradicional", "Groups": "Grupo",
            "Direct": "Directa", "Corporate": "Corporativa", "Complementary": "Cortesía", "Aviation": "Aerolínea",
            "Undefined": "Sin dato"}
CANAL = {"TA/TO": "Agencia", "Direct": "Directo", "Corporate": "Corporativo", "GDS": "GDS", "Undefined": "Sin dato"}
CLIENTE = {"Transient": "Individual", "Transient-Party": "Individual de un grupo", "Contract": "Contrato",
           "Group": "Grupo"}
REGIMEN = {"BB": "Desayuno", "HB": "Media pensión", "FB": "Pensión completa", "SC": "Sin comidas"}
VARIABLE = {
    "lead_time": "Antelación", "total_of_special_requests": "Pedidos especiales", "customer_type": "Tipo de cliente",
    "market_segment": "Segmento", "distribution_channel": "Canal", "meal": "Régimen", "reserved_room_type":
    "Tipo de habitación", "season": "Temporada", "event_type": "Evento en la fecha", "adults": "Adultos",
    "children": "Niños", "babies": "Bebés", "total_guests": "Huéspedes", "total_nights": "Noches",
    "adr": "Tarifa por noche", "total_value": "Valor de la reserva", "previous_cancellations": "Cancelaciones previas",
    "previous_bookings_not_canceled": "Estadías previas cumplidas", "is_repeated_guest": "Cliente que repite",
    "required_car_parking_spaces": "Pide estacionamiento", "adr_outlier": "Tarifa atípica",
    "arrival_month_num": "Mes de llegada", "arrival_dow": "Día de llegada", "arrival_week": "Semana del año",
    "is_weekend_arrival": "Llega en fin de semana", "is_family": "Viaja en familia", "has_agent": "Reserva por agencia",
    "has_company": "Reserva por empresa", "is_holiday": "Feriado", "is_event": "Evento", "is_special_date":
    "Fecha especial", "is_school_holiday": "Vacaciones escolares", "event_scale_ord": "Tamaño del evento",
    "days_to_holiday": "Días al próximo feriado", "days_from_holiday": "Días desde el último feriado",
    "is_bridge": "Puente", "is_long_weekend": "Fin de semana largo", "n_special": "Marcas especiales de la fecha",
    "tam_lote": "Habitaciones del mismo grupo", "frac_lote_cancelada": "Parte del grupo que ya canceló",
    "hist_cancel_agente": "Cancelación histórica de la agencia", "n_hist_agente": "Grupos previos de la agencia",
    "hist_cancel_empresa": "Cancelación histórica de la empresa", "n_hist_empresa": "Grupos previos de la empresa",
    "h": "Días que faltan para la llegada", "dias_vivos": "Días que lleva en pie", "hotel": "Hotel"}


def eur(x):
    """Euros con punto de miles y sin decimales: 12345.6 -> '12.346 €'."""
    x = 0.0 if abs(x) < 0.5 else x
    return f"{x:,.0f}".replace(",", ".").replace("-", "−") + " €"


def eur_signo(x):
    return "0 €" if abs(x) < 0.5 else ("+" if x > 0 else "−") + eur(abs(x))


def num(x, dec=0):
    if round(abs(x), dec) == 0:
        x = 0.0
    return f"{x:,.{dec}f}".replace(",", "@").replace(".", ",").replace("@", ".").replace("-", "−")


def pct(x, dec=0):
    return num(100 * x, dec) + "%"


def fecha_larga(d):
    d = pd.Timestamp(d)
    return f"{DIAS[d.dayofweek].capitalize()} {d.day} de {MESES[d.month]}"


def fecha_corta(d):
    return f"{pd.Timestamp(d):%d/%m/%Y}"


def texto_valor(var, v):
    """El valor de una variable, en palabras."""
    base = var[:-2] if var.endswith("_t") else var
    if v in (None, "") or (isinstance(v, float) and np.isnan(v)):
        return "sin dato"
    if base == "market_segment":
        return SEGMENTO.get(v, v)
    if base == "distribution_channel":
        return CANAL.get(v, v)
    if base == "customer_type":
        return CLIENTE.get(v, v)
    if base == "meal":
        return REGIMEN.get(v, v)
    if base == "event_type":
        return "ninguno" if v == "ninguno" else v
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if base in ("hist_cancel_agente", "hist_cancel_empresa", "frac_lote_cancelada"):
        return pct(x)
    if base.startswith(("is_", "has_")) or base == "adr_outlier":
        return "sí" if x >= 0.5 else "no"
    if base == "required_car_parking_spaces":
        return "sí" if x > 0 else "no"
    if base == "arrival_dow":
        return DIAS[int(x)]
    if base == "arrival_month_num":
        return MESES.get(int(x), num(x))
    if base in ("lead_time", "h", "dias_vivos", "days_to_holiday", "days_from_holiday"):
        return f"{num(x)} días"
    if base in ("adr", "total_value"):
        return eur(x)
    return num(x, 0 if x.is_integer() else 2)


def nombre_variable(var):
    return VARIABLE.get(var[:-2] if var.endswith("_t") else var, var)


# ----------------------------------------------------------------------------------------------- carga
@st.cache_resource(show_spinner=False)
def datos():
    """Lee una sola vez los archivos de datos/ (los arma preparar_demo.py)."""
    lee = lambda f: json.loads((DATOS / f).read_text(encoding="utf-8"))
    cap = lee("capacidad.json")
    # En el JSON las claves de mes son texto; utils_decisiones busca sup["ADR"][hotel][mes] con el mes entero
    adr = {h: {int(m): v for m, v in d.items()} for h, d in lee("adr_por_mes.json").items()}
    SUP0, ETIQ, SENS = cargar_supuestos(str(DATOS / "supuestos.json"), adr)
    DN = pd.read_parquet(DATOS / "demanda_neta.parquet")
    dob = pd.read_parquet(DATOS / "decisiones_sobreventa.parquet")
    OB = dob.drop_duplicates(["hotel", "noche", "H"])[
        ["hotel", "noche", "H", "p10", "p50", "p90", "mu", "sigma", "G_esperado", "C", "real_neto", "real_bruto",
         "rho_temp"]].reset_index(drop=True)
    DEC_DEP = pd.read_parquet(DATOS / "decisiones_deposito.parquet")
    test = DN[DN.particion == "test"]
    hoy = pd.read_parquet(DATOS / "riesgo_hoy.parquet")
    return SimpleNamespace(
        CAP={h: int(cap[h]) for h in HOTELES}, SUP0=SUP0, SENS=SENS, F_LARGA=lee("f_larga.json"),
        DN=DN, OB=OB, DEP=reservas_deposito(DEC_DEP), DEC_ML=pd.read_parquet(DATOS / "decisiones_minlos.parquet"),
        NOCHES=sorted(pd.Timestamp(n) for n in test.noche.unique()),
        HOY={k: g.reset_index(drop=True) for k, g in hoy.groupby(["hotel", "noche", "H"])},
        RES=pd.read_parquet(DATOS / "riesgo_reservar.parquet").set_index("id_reserva"),
        RESERVAS=pd.read_parquet(DATOS / "reservas.parquet").set_index("id_reserva"))


def meses():
    return sorted({n.month for n in datos().NOCHES})


def noches_mes(mes):
    return [n for n in datos().NOCHES if n.month == mes]


# ----------------------------------------------------------------------------------------------- supuestos y caché
def clave(sup):
    return json.dumps({k: v for k, v in sup.items() if k != "ADR"}, sort_keys=True)


def es_por_defecto(sup):
    return clave(sup) == clave(datos().SUP0)


def rango_slider(k):
    _, lo, hi, _ = SLIDERS[k]
    sens = datos().SENS.get(k, [lo, hi])
    return min(lo, min(sens)), max(hi, max(sens))


def _sup(clave_sup):
    return {**json.loads(clave_sup), "ADR": datos().SUP0["ADR"]}


@st.cache_data(show_spinner=False, max_entries=64)
def _backtest(clave_sup):
    """Backtest de la sobreventa noche por noche (backtest_sobreventa), con los supuestos dados."""
    return backtest_sobreventa(datos().OB, _sup(clave_sup))["bt"]


def bt(sup):
    return _backtest(clave(sup))


# ----------------------------------------------------------------------------------------------- demanda neta
def demanda_noche(hotel, noche, H):
    D = datos()
    return D.DN[(D.DN.hotel == hotel) & (D.DN.noche == pd.Timestamp(noche)) & (D.DN.H == H)].iloc[0]


def tramo(x):
    """Tramo de color, con el porcentaje redondeado como se muestra en la casilla (98% va al tramo de 98%)."""
    x = round(100 * x) / 100
    return next(i for i, (lo, hi, *_) in enumerate(TRAMOS) if lo <= x < hi)


# ----------------------------------------------------------------------------------------------- estadía mínima
def eml(hotel, noche, antelacion, sup):
    """La estadía mínima de la noche vista con `antelacion` días: estadia_minima() con la tarifa media del mes.
    Lo que sale de la demanda neta (THETA y las vecinas) no depende de la tarifa de quien pide, así que la regla
    de la tesis se lee como una tarifa mínima: se rechaza la solicitud de 1 noche que pague menos que
    beneficio esperado / (1 − cv). Coincide con `rechaza` de decisiones_minlos (control en los tests)."""
    D = datos()
    tarifa = float(sup["ADR"][hotel][pd.Timestamp(noche).month])
    em = estadia_minima(D.DN, hotel, noche, antelacion, D.CAP[hotel], tarifa, D.F_LARGA, sup)
    out = {"tarifa_media": tarifa}
    for s in PERFILES:
        f = em.loc[s]
        evaluada = f.nota == "evaluada"
        umbral = float(f.beneficio_esperado) / (1 - sup["cv"]) if evaluada else 0.0
        out[s] = {"evaluada": evaluada, "umbral": umbral, "restringe": evaluada and bool(f.rechaza),
                  "P_llenado": f.P_llenado, "f_larga": f.f_larga if evaluada else None, "THETA": f.THETA,
                  "E_huerfanas": f.E_huerfanas, "beneficio": f.beneficio_esperado, "costo": f.costo}
    return out


@st.cache_data(show_spinner=False, max_entries=256)
def _calendario(hotel, mes, antelacion, clave_sup):
    D, sup = datos(), _sup(clave_sup)
    filas = []
    for n in noches_mes(mes):
        r = demanda_noche(hotel, n, antelacion)
        e = eml(hotel, n, antelacion, sup)
        filas.append({"noche": n, "p50": float(r.p50), "p10": float(r.p10), "p90": float(r.p90),
                      "ocup": float(r.p50) / D.CAP[hotel], "real": float(r.real_neto),
                      **{f"restringe_{s}": e[s]["restringe"] for s in PERFILES},
                      **{f"umbral_{s}": e[s]["umbral"] for s in PERFILES}, "tarifa_media": e["tarifa_media"]})
    return pd.DataFrame(filas)


def calendario(hotel, mes, antelacion, sup):
    return _calendario(hotel, mes, antelacion, clave(sup))


def solicitudes_noche(hotel, noche):
    """Las solicitudes reales de 1 noche para esa fecha (decisiones_minlos), cada una evaluada el día que llegó."""
    D = datos()
    g = D.DEC_ML[(D.DEC_ML.hotel == hotel) & (D.DEC_ML.noche == pd.Timestamp(noche)) & (D.DEC_ML.regla == "evaluada")]
    if not len(g):
        return pd.DataFrame()
    t = g.pivot_table(index=["id_reserva", "antelacion", "adr_capped", "is_canceled"], columns="perfil",
                      values="rechaza", aggfunc="first").reset_index()
    return t.sort_values(["antelacion", "id_reserva"], ascending=[False, True])


def resultado_eml(hotel, sup, noche=None, mes=None):
    """€ de la estadía mínima por perfil y de la regla fija común, con resultado_minlos (sobre las solicitudes de
    una noche, de un mes o de toda la temporada)."""
    D = datos()
    dl = D.DEC_ML[D.DEC_ML.hotel == hotel]
    if noche is not None:
        dl = dl[dl.noche == pd.Timestamp(noche)]
    elif mes is not None:
        dl = dl[dl.noche.dt.month == mes]
    if not (dl.regla == "evaluada").any():
        return None
    tab = resultado_minlos(dl, sup)["tab"].loc[hotel]
    regla = resultado_minlos(dl, sup, "promedio")["tab"].loc[hotel]
    return {**{s: {"eur": float(tab.loc[s, "€ neto"]), "rechazadas": int(tab.loc[s, "rechazadas"])} for s in PERFILES},
            "regla": {"eur": float(regla.loc["equilibrado", "€ neto"]),
                      "rechazadas": int(regla.loc["equilibrado", "rechazadas"])}}


# ----------------------------------------------------------------------------------------------- sobreventa
def vista_sobreventa(hotel, noche, H, sup):
    D = datos()
    so = sobreventa(D.DN, hotel, noche, H, sup)
    per = so["perfiles"]
    return {"H": so["H"], "C": int(so["C"]), "real": so["real_neto"], "mu": so["mu"], "p10": so["p10"],
            "p90": so["p90"], **{s: {"L": int(per.loc[s, "L"]), "OB": int(per.loc[s, "OB"])} for s in PERFILES}}


def resultado_sobreventa(hotel, H, sup, noche=None, mes=None):
    """€ frente a no sobrevender y reubicaciones de cada perfil y de la regla fija, con el backtest de la tesis
    (solo noches en que la demanda llegó a completar el hotel). None si no hay noches evaluadas."""
    b = bt(sup)
    b = b[(b.hotel == hotel) & (b.H == H)]
    if noche is not None:
        b = b[b.noche == pd.Timestamp(noche)]
    elif mes is not None:
        b = b[b.noche.dt.month == mes]
    if not len(b):
        return None
    g = b.groupby("politica")[["eur_vs_sin", "walks", "vacias"]].sum()
    return {k: {"eur": float(g.loc[p, "eur_vs_sin"]), "reub": float(g.loc[p, "walks"]), "vacias": float(g.loc[p, "vacias"])}
            for k, p in [("equilibrado", "equilibrado"), ("prudente", "prudente"), ("regla", POL_REGLA),
                         ("sin", "sin sobreventa")]} | {"noches": int(b.noche.nunique())}


# ----------------------------------------------------------------------------------------------- reservas
def cartera(hotel, noche, H, perfil, sup):
    """Las reservas vivas de la noche a H días, con su riesgo hoy (probabilidad residual), su riesgo al reservar
    (el del depósito) y el depósito que se les cobró con el perfil elegido. De mayor a menor riesgo hoy."""
    D = datos()
    h = D.HOY[(hotel, pd.Timestamp(noche), H)]
    r = D.RESERVAS.loc[h.id_reserva]
    al = D.RES.reindex(h.id_reserva)
    t = pd.DataFrame({"id_reserva": h.id_reserva.values, "q": h.q.values, "ya_en_casa": h.ya_en_casa.values,
                      "p_aj": al.p_aj.values, "particion": al.particion.values})
    for c in ["arrival_date", "booking_date", "lead_time", "total_nights", "total_guests", "market_segment",
              "total_value", "adr_capped", "is_canceled", "reservation_status_date", "customer_type",
              "total_of_special_requests"]:
        t[c] = r[c].values
    con = t.particion.isin(["test", "validacion"])
    t["dep_pct"] = np.where(con, porcentaje_deposito(np.nan_to_num(t.p_aj.values), perfil, sup), np.nan)
    t["dep_eur"] = t.dep_pct * t.total_value
    return t.sort_values(["q", "id_reserva"], ascending=[False, True]).reset_index(drop=True)


def resultado_deposito(hotel, sup, mes=None):
    """Depósito de las reservas que llegan en el mes (o en toda la temporada del test del depósito): € neto
    realizado y recupero de cancelaciones de cada perfil y del depósito uniforme del 25%, con politica_deposito."""
    D = datos()
    g = D.DEP[D.DEP.h == hotel]
    if mes is not None:
        g = g[(g.arrival_date.dt.month == mes) & (g.arrival_date.dt.year == 2017)]
    if not len(g):
        return None
    tab = politica_deposito(g, sup)
    y, V, p = g.is_canceled.values, g.total_value.values, g.p_aj.values
    out = {}
    for k, s in [("equilibrado", "equilibrado"), ("prudente", "prudente"), ("uniforme", UNIFORME)]:
        ret = (y * porcentaje_deposito(p, s, sup) * V).sum()
        out[k] = {"eur": float(tab.loc[s, "€ neto realizado"]), "retenido": float(ret),
                  "recupero": float(ret / (y * V).sum()) if (y * V).sum() else 0.0,
                  "desisten": float(tab.loc[s, "clientes que desisten"]), "pct_con": float(tab.loc[s, "% con depósito"])}
    out["n"] = len(g)
    return out


def explicacion(fila, final):
    """Pasos de la explicación en puntos de probabilidad: desde el riesgo medio (base), cada variable en orden de
    importancia, el resto de las variables y el ajuste de nivel. Cierra exacto en `final`."""
    pasos, z = [], float(fila["base"])
    p0 = float(expit(z))
    for k in range(1, 7):
        v = fila.get(f"var{k}")
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        z2 = z + float(fila[f"aporte{k}"])
        pasos.append({"texto": f"{nombre_variable(v)}: {texto_valor(v, fila[f'valor{k}'])}",
                      "delta": float(expit(z2) - expit(z))})
        z = z2
    z2 = z + float(fila["resto"])
    pasos.append({"texto": "Resto de las variables", "delta": float(expit(z2) - expit(z)), "resto": True})
    z = z2
    z2 = z + float(fila["ajuste"])
    pasos.append({"texto": "Ajuste de nivel (comportamiento reciente)", "delta": float(expit(z2) - expit(z)),
                  "resto": True})
    assert abs(expit(z2) - final) < 1e-6
    return p0, pasos, float(final)


def fila_hoy(hotel, noche, H, id_reserva):
    h = datos().HOY[(hotel, pd.Timestamp(noche), H)]
    return h[h.id_reserva == id_reserva].iloc[0]


def fila_al_reservar(id_reserva):
    R = datos().RES
    return R.loc[id_reserva] if id_reserva in R.index else None


def texto_reserva(r):
    plural = lambda n, uno, varios: f"{num(n)} {uno if n == 1 else varios}"
    partes = [SEGMENTO.get(r["market_segment"], r["market_segment"]),
              "reservó el mismo día" if r["lead_time"] == 0 else f"reservó {plural(r['lead_time'], 'día', 'días')} antes",
              plural(r["total_nights"], "noche", "noches"), plural(r["total_guests"], "huésped", "huéspedes")]
    if r["total_of_special_requests"]:
        partes.append(plural(r["total_of_special_requests"], "pedido especial", "pedidos especiales"))
    partes.append(eur(r["total_value"]))
    return ", ".join(partes)


# ----------------------------------------------------------------------------------------------- gráficos
def _layout(fig, alto, **kw):
    fig.update_layout(template="none", height=alto, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FUENTE, size=13, color=PALETA["pizarra"]),
                      hoverlabel=dict(bgcolor=PALETA["blanco"], bordercolor=PALETA["borde"], align="left",
                                      font=dict(family=FUENTE, color=PALETA["noche"], size=13)), **kw)
    return fig


def fig_calendario(cal, perfil, seleccion, aplicadas):
    """El mes en una grilla de semanas (lunes a domingo). Color = tramo de demanda neta sobre la capacidad; borde
    punteado = el perfil propone restringir las estadías de 1 noche; borde lleno = restricción aplicada."""
    n0 = cal.noche.iloc[0]
    primero = pd.Timestamp(n0.year, n0.month, 1)
    lunes0 = primero - pd.Timedelta(days=primero.dayofweek)
    ultimo = primero + pd.offsets.MonthEnd(0)
    nsem = ((ultimo - lunes0).days // 7) + 1
    pos = lambda d: ((d - lunes0).days // 7, d.dayofweek)
    formas, notas, xs, ys, ids, hover = [], [], [], [], [], []
    for d in pd.date_range(primero, ultimo):
        r, c = pos(d)
        x0, y0 = c + 0.06, r + 0.06
        fila = cal[cal.noche == d]
        if not len(fila):                                   # días fuera del test (antes del 26/3)
            formas.append(dict(type="rect", x0=x0, x1=c + 0.94, y0=y0, y1=r + 0.94, line=dict(width=0),
                               fillcolor=PALETA["gris_f"], layer="below"))
            notas.append(dict(x=c + 0.14, y=r + 0.22, text=str(d.day), showarrow=False, xanchor="left",
                              font=dict(size=13, color=PALETA["gris_m"])))
            continue
        f = fila.iloc[0]
        t = TRAMOS[tramo(f.ocup)]
        restringe = bool(f[f"restringe_{perfil}"])
        aplicada = d in aplicadas
        borde = (dict(color=PALETA["noche"], width=3) if aplicada else
                 dict(color=PALETA["noche"], width=2, dash="dot") if restringe else
                 dict(color=PALETA["borde"], width=1))
        formas.append(dict(type="rect", x0=x0, x1=c + 0.94, y0=y0, y1=r + 0.94, line=borde, fillcolor=t[3],
                           layer="below"))
        notas.append(dict(x=c + 0.14, y=r + 0.24, text=f"<b>{d.day}</b>", showarrow=False, xanchor="left",
                          font=dict(size=15, color=t[4])))
        notas.append(dict(x=c + 0.86, y=r + 0.8, text=pct(f.ocup), showarrow=False, xanchor="right",
                          font=dict(size=12, color=t[4])))
        if restringe or aplicada:
            notas.append(dict(x=c + 0.86, y=r + 0.24, text="1N", showarrow=False, xanchor="right",
                              font=dict(size=11, color=t[4])))
        xs.append(c + 0.5); ys.append(r + 0.5); ids.append(f"{d:%Y-%m-%d}")
        txt = f"<b>{fecha_larga(d)}</b><br>Demanda neta esperada: {num(f.p50)} de las habitaciones ({pct(f.ocup)})"
        if aplicada:
            txt += f"<br>Restricción aplicada: 1 noche solo desde {eur(aplicadas[d])}"
        elif restringe:
            txt += f"<br>Propone restringir: 1 noche solo desde {eur(f[f'umbral_{perfil}'])}"
        hover.append(txt)
    if seleccion is not None and primero <= seleccion <= ultimo:
        r, c = pos(seleccion)
        formas.append(dict(type="rect", x0=c + 0.01, x1=c + 0.99, y0=r + 0.01, y1=r + 0.99,
                           line=dict(color=PALETA["azul"], width=3.5), fillcolor="rgba(0,0,0,0)"))
    fig = go.Figure(go.Scatter(x=xs, y=ys, customdata=ids, mode="markers", hovertext=hover,
                               hovertemplate="%{hovertext}<extra></extra>",
                               marker=dict(size=58, symbol="square", color=PALETA["noche"], opacity=0),
                               selected=dict(marker=dict(opacity=0)), unselected=dict(marker=dict(opacity=0))))
    _layout(fig, 70 * nsem + 34, shapes=formas, annotations=notas, dragmode=False, clickmode="event+select",
            showlegend=False)
    fig.update_layout(margin=dict(l=2, r=2, t=30, b=2))
    fig.update_xaxes(range=[0, 7], tickvals=[i + 0.5 for i in range(7)], ticktext=DIAS_C, side="top", showgrid=False,
                     zeroline=False, fixedrange=True, ticks="", tickfont=dict(size=13, color=PALETA["gris"]))
    fig.update_yaxes(range=[nsem, 0], showticklabels=False, showgrid=False, zeroline=False, fixedrange=True)
    return fig


def fig_banda(hotel, noche, C, U):
    """Cómo se fue viendo la noche, de 90 a 1 días: rango P10–P90, demanda neta esperada y la ocupación real."""
    D = datos()
    d = D.DN[(D.DN.hotel == hotel) & (D.DN.noche == pd.Timestamp(noche))].sort_values("H", ascending=False)
    x = list(range(len(d)))
    real = float(d.real_neto.iloc[0])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=d.p90, mode="lines", line=dict(width=0), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=d.p10, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(47,111,178,0.16)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=d.p50, mode="lines+markers", line=dict(color=PALETA["azul"], width=2.5),
                             marker=dict(size=6), customdata=np.c_[d.H, d.p10, d.p90],
                             hovertemplate="A %{customdata[0]} días: %{y:.0f} (entre %{customdata[1]:.0f} y "
                                           "%{customdata[2]:.0f})<extra></extra>"))
    fig.add_trace(go.Scatter(x=[len(d)], y=[real], mode="markers", marker=dict(size=13, color=PALETA["noche"]),
                             hovertemplate="Lo que pasó: %{y:.0f} ocupadas<extra></extra>"))
    lo = min(d.p10.min(), real, U * C) * 0.96
    hi = max(d.p90.max(), real, C) * 1.03
    _layout(fig, 170, showlegend=False,
            shapes=[dict(type="line", x0=-0.3, x1=len(d) + 0.3, y0=C, y1=C, line=dict(color=PALETA["noche"], width=1.4)),
                    dict(type="line", x0=-0.3, x1=len(d) + 0.3, y0=U * C, y1=U * C,
                         line=dict(color=PALETA["gris_m"], width=1, dash="dot"))],
            annotations=[dict(xref="paper", x=1, y=C, text=f"capacidad {C}", showarrow=False, xanchor="right",
                              yanchor="bottom", font=dict(size=11, color=PALETA["noche"]))])
    fig.update_layout(margin=dict(l=36, r=8, t=6, b=26))
    fig.update_xaxes(tickvals=x + [len(d)], ticktext=[str(h) for h in d.H] + ["noche"], showgrid=False,
                     fixedrange=True, tickfont=dict(size=11, color=PALETA["gris"]), range=[-0.4, len(d) + 0.4])
    fig.update_yaxes(range=[lo, hi], gridcolor=PALETA["gris_f"], fixedrange=True, tickfont=dict(size=11),
                     nticks=4)
    return fig


def fig_explicacion(p0, pasos, final):
    """Cascada horizontal: del riesgo medio al riesgo de esta reserva, en puntos de probabilidad."""
    etiquetas = ["Riesgo medio del modelo"] + [p["texto"] for p in pasos] + ["Riesgo de esta reserva"]
    medidas = ["absolute"] + ["relative"] * len(pasos) + ["total"]
    valores = [100 * p0] + [100 * p["delta"] for p in pasos] + [100 * final]
    textos = [pct(p0)] + [("+" if p["delta"] >= 0 else "−") + num(abs(100 * p["delta"]), 1) for p in pasos] + [pct(final)]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=etiquetas, x=valores, measure=medidas, text=textos, textposition="outside",
        cliponaxis=False, connector=dict(line=dict(color=PALETA["borde"], width=1)),
        increasing=dict(marker=dict(color=PALETA["terra"])), decreasing=dict(marker=dict(color=PALETA["azul"])),
        totals=dict(marker=dict(color=PALETA["noche"])), hoverinfo="skip"))
    _layout(fig, 34 * len(etiquetas) + 30, showlegend=False)
    fig.update_layout(margin=dict(l=8, r=46, t=4, b=24))
    fig.update_yaxes(autorange="reversed", fixedrange=True, automargin=True,
                     tickfont=dict(size=12, color=PALETA["pizarra"]))
    fig.update_xaxes(ticksuffix="%", gridcolor=PALETA["gris_f"], fixedrange=True, zeroline=False,
                     tickfont=dict(size=11, color=PALETA["gris"]))
    return fig
