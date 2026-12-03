# -*- coding: utf-8 -*-
"""Decisiones con dos perfiles (modulo 5) y su reuso en la interfaz (modulo 6).

Todas las funciones leen los parametros economicos de `sup` (el dict SUP de 5.0, guardado en
data_processed/supuestos.json): no tienen constantes economicas adentro. Perfiles:
  equilibrado  la decision que mas deja en valor esperado con los costos que se pueden medir
  prudente     cede parte de ese valor a cambio de menos incidentes con clientes
Cuantil de cada perfil por palanca (CUANTIL):
  sobreventa      equilibrado = punto de equilibrio de costos, Q* = mu + z*sigma con
                  P(demanda > Q*) = m/(m+w) (se mueve con cv y k_walk); prudente = P90
  deposito        porcentaje = TOPE[perfil] x p desde PISO (equilibrado 0,70; prudente 0,30)
  estadia minima  se rechaza si el beneficio esperado (THETA) supera el margen de la noche;
                  equilibrado = P50 (demanda mas probable), prudente = P10 (aun con demanda baja)
Hay una sola version de cada calculo: las celdas del modulo 5 y la interfaz llaman a estas funciones.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from utils_demanda_neta import demanda_neta

PERFILES = ("equilibrado", "prudente")
UNIFORME = "uniforme 25% (referencia)"
CUANTIL = {"sobreventa": {"equilibrado": "equilibrio de costos", "prudente": "p90"},
           "deposito": {"equilibrado": "TOPE 0,70", "prudente": "TOPE 0,30"},
           "minlos": {"equilibrado": "p50", "prudente": "p10"}}
Q_MINLOS = CUANTIL["minlos"]
# Columnas de la matriz de pagos de la sobreventa: lo que después ocurre, en palabras
ESTADOS_OB = {"se cancela más de lo previsto": "p10", "lo previsto": "p50",
              "se cancela menos de lo previsto": "p90"}


# ============================================================================ supuestos
def adr_por_mes(df, fecha_inicio_valid):
    """[VALIDADO] ADR por hotel y mes: adr_capped medio de las reservas no canceladas con llegada
    anterior a la validacion. `df` necesita las columnas h, is_canceled, arrival_date, adr_capped."""
    pre = df[(df.is_canceled == 0) & (df.arrival_date < fecha_inicio_valid)]
    return {h: pre[pre.h == h].groupby(pre.arrival_date.dt.month)["adr_capped"].mean().round(2).to_dict()
            for h in sorted(pre.h.unique())}


def guardar_supuestos(sup, etiqueta, sens, path):
    """Guarda SUP (sin el ADR, que sale de los datos), sus etiquetas y su sensibilidad."""
    datos = {"SUP": {k: v for k, v in sup.items() if k != "ADR"}, "ETIQUETA": etiqueta, "SENS": sens}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)


def cargar_supuestos(path, adr):
    """Lee supuestos.json y le agrega el ADR por hotel y mes (calculado con adr_por_mes)."""
    with open(path, encoding="utf-8") as f:
        datos = json.load(f)
    return {**datos["SUP"], "ADR": adr}, datos["ETIQUETA"], datos["SENS"]


# ============================================================================ sobreventa
POLITICAS_OB = {"sin sobreventa": "L_sin", "regla fija (promedio por temporada)": "L_regla_temp",
                "equilibrado": "L_equilibrado", "prudente": "L_prudente", "óptimo (info perfecta)": "L_optimo"}


def precios(hoteles, noches, sup):
    """Margen m = ADR·(1−cv) y costo de reubicar w = ADR·k_walk, con el ADR del hotel en ese mes."""
    adr = np.array([sup["ADR"][h][n.month] for h, n in zip(hoteles, noches)])
    return adr * (1 - sup["cv"]), adr * sup["k_walk"]


def limite(Q, G, C):
    """rho = fracción esperada de lo reservado que llega; L = límite de reservas (C + OB)."""
    rho = np.minimum(Q / G, 1.0)
    OB = np.maximum(0, np.floor(C / rho) - C)
    return rho, C + OB, OB


def resultado(L, rho, C, m, w):
    """Lo que pasa si se acepta hasta L y llega la fracción rho: € = m·ocupadas − w·walks."""
    llegan = L * rho
    ocupadas = np.minimum(C, llegan); walks = np.maximum(0, llegan - C)
    return ocupadas, walks, C - ocupadas, m * ocupadas - w * walks


def equilibrio_costos(sup):
    """m / (m + w) y el z de la normal que lo equilibra (el ADR se cancela)."""
    frac = (1 - sup["cv"]) / ((1 - sup["cv"]) + sup["k_walk"])
    return frac, norm.ppf(1 - frac)


def percentil_equilibrado(sup):
    """Percentil de la demanda neta hasta el que sobrevende el Equilibrado (P73 con los supuestos por defecto)."""
    return 100 * (1 - equilibrio_costos(sup)[0])


def q_sobreventa(r, perfil, sup):
    """Demanda neta Q con la que decide cada perfil: Equilibrado = mu + z·sigma; Prudente = P90."""
    if perfil == "equilibrado":
        return r["mu"] + equilibrio_costos(sup)[1] * r["sigma"]
    return r["p90"]


def preparar_sobreventa(ob, sup):
    """Agrega a cada noche × H los márgenes y el límite L de cada política.
    `ob` necesita: hotel, noche, H, p10, p50, p90, mu, sigma, G_esperado, C, real_neto, real_bruto y rho_temp
    (regla fija común: promedio de la misma temporada)."""
    ob = ob.copy()
    ob["m"], ob["w"] = precios(ob.hotel, ob.noche, sup)
    ob["rho_real"] = ob.real_neto / ob.real_bruto
    for s in PERFILES:
        ob[f"Q_{s}"] = q_sobreventa(ob, s, sup)
        ob[f"rho_{s}"], ob[f"L_{s}"], ob[f"OB_{s}"] = limite(ob[f"Q_{s}"], ob.G_esperado, ob.C)
        assert (ob[f"OB_{s}"] >= 0).all() and (ob[f"L_{s}"] >= ob.C).all()
        assert ((ob[f"rho_{s}"] > 0) & (ob[f"rho_{s}"] <= 1)).all()
    _, ob["L_regla_temp"], ob["OB_regla_temp"] = limite(ob.rho_temp * ob.G_esperado, ob.G_esperado, ob.C)
    ob["L_sin"], ob["L_optimo"] = ob.C.astype(float), ob.C / ob.rho_real   # cota con información perfecta
    return ob


def backtest_sobreventa(ob, sup):
    """€ frente a no sobrevender, reubicaciones por noche y % del óptimo, por hotel × H × política.
    Se evalúa en las noches con real_bruto ≥ C ([SUPUESTO] demanda no restringida).
    Devuelve {"ob", "ev", "bt", "res"}."""
    ob = preparar_sobreventa(ob, sup)
    ev = ob[ob.real_bruto >= ob.C].copy()
    filas = []
    for pol, col in POLITICAS_OB.items():
        ocu, wk, vac, eur = resultado(ev[col], ev.rho_real, ev.C, ev.m, ev.w)
        filas.append(pd.DataFrame({"hotel": ev.hotel, "noche": ev.noche, "H": ev.H, "politica": pol,
                                   "L": ev[col], "OB": ev[col] - ev.C, "ocupadas": ocu, "walks": wk,
                                   "vacias": vac, "eur": eur}))
    bt = pd.concat(filas, ignore_index=True)
    bt["eur_vs_sin"] = bt.eur - bt.merge(bt[bt.politica == "sin sobreventa"][["hotel", "noche", "H", "eur"]],
                                         on=["hotel", "noche", "H"], suffixes=("", "_sin"))["eur_sin"].values
    assert not bt.isna().any().any()
    res = bt.groupby(["hotel", "H", "politica"], sort=False).agg(
        noches=("noche", "size"), OB_medio=("OB", "mean"),
        noches_con_walks=("walks", lambda x: (x > 1e-9).sum()),
        walks=("walks", "sum"), vacias=("vacias", "sum"), eur=("eur", "sum"), eur_vs_sin=("eur_vs_sin", "sum"))
    res["reubicaciones/noche"] = res.walks / res.noches
    res["% noches con reubicaciones"] = 100 * res.noches_con_walks / res.noches
    opt = res.xs("óptimo (info perfecta)", level="politica")["eur_vs_sin"]
    res["% del óptimo"] = 100 * res.eur_vs_sin / opt.reindex(res.index.droplevel("politica")).values
    return {"ob": ob, "ev": ev, "bt": bt, "res": res}


def sobreventa(dn, hotel, noche, antelacion, sup):
    """OB, L, rho y Q de los dos perfiles y la matriz de pagos de esa noche: filas = perfiles; columnas =
    lo que después ocurre (se cancela más de lo previsto = la fracción que llega según el P10, lo previsto =
    P50, se cancela menos = P90) y, si la noche ya ocurrió, lo que pasó; celda = € frente a no sobrevender.
    `matriz_walks` tiene las reubicaciones de cada celda."""
    r = demanda_neta(dn, hotel, noche, antelacion)
    adr = sup["ADR"][hotel][pd.Timestamp(noche).month]
    m, w = adr * (1 - sup["cv"]), adr * sup["k_walk"]
    C, G = float(r["C"]), float(r["G_esperado"])
    per, rhos = {}, {}
    for s in PERFILES:
        Q = float(q_sobreventa(r, s, sup))
        rho, L, OB = limite(Q, G, C)
        per[s] = {"Q": Q, "rho": float(rho), "L": float(L), "OB": float(OB)}
    for col, q in ESTADOS_OB.items():
        rhos[col] = float(min(float(r[q]) / G, 1.0))
    fila = dn[(dn.hotel == hotel) & (dn.noche == pd.Timestamp(noche)) & (dn.H == int(r["H"]))].iloc[0]
    if fila.real_bruto > 0:
        rhos["lo que pasó"] = float(fila.real_neto / fila.real_bruto)
    eur, wk = {}, {}
    for col, rc in rhos.items():
        eur[col] = {s: float(resultado(e["L"], rc, C, m, w)[3] - resultado(C, rc, C, m, w)[3]) for s, e in per.items()}
        wk[col] = {s: float(resultado(e["L"], rc, C, m, w)[1]) for s, e in per.items()}
    return {"perfiles": pd.DataFrame(per).T, "matriz": pd.DataFrame(eur), "matriz_walks": pd.DataFrame(wk),
            "H": int(r["H"]), "C": C, "G": G, "mu": float(r["mu"]), "sigma": float(r["sigma"]),
            "p10": float(r["p10"]), "p50": float(r["p50"]), "p90": float(r["p90"]),
            "percentil_equilibrado": percentil_equilibrado(sup),
            "real_neto": float(fila.real_neto), "real_bruto": float(fila.real_bruto)}


# ============================================================================ depósito
def porcentaje_deposito(p, perfil, sup):
    """% de total_value a pedir: min(1, TOPE[perfil]·p) desde PISO (0 por debajo). La uniforme de
    referencia cobra D_REF a todas las reservas, sin piso."""
    p = np.asarray(p, float)
    if perfil == UNIFORME:
        return np.full_like(p, sup["D_REF"])
    return np.where(p >= sup["PISO"], np.minimum(1.0, sup["TOPE"][perfil] * p), 0.0)


def reaccion(d, sup):
    """DISUASION y DESISTE están definidos para un depósito igual a D_REF y se escalan con el monto."""
    r = d / sup["D_REF"]
    return np.minimum(1.0, sup["DISUASION"] * r), np.minimum(1.0, sup["DESISTE"] * r)


def valor_deposito(p, V, d, sup):
    """Estimación EX ANTE por reserva, con la probabilidad ajustada: E0 sin depósito y E1 con depósito."""
    m, D = 1 - sup["cv"], d * V
    dis, lam = reaccion(d, sup)
    p2 = p * (1 - dis)
    E0 = (1 - p) * m * V
    E1 = (1 - lam) * ((1 - p2) * m * V + p2 * D)
    return E0, E1


def componentes_deposito(y, V, d, sup):
    """Resultado REALIZADO por reserva, con y = is_canceled: depósito retenido [VALIDADO salvo λ y δ],
    estadías salvadas por disuasión [PROPOSITIVO] y pérdida por desistimiento [PROPOSITIVO].
    Neto = retenido + salvadas − pérdida = R1 − R0 (0 si d = 0)."""
    m, D = 1 - sup["cv"], d * V
    dis, lam = reaccion(d, sup)
    R0 = (1 - y) * m * V
    R1 = (1 - lam) * ((1 - y) * m * V + y * (dis * m * V + (1 - dis) * D))
    retenido = (1 - lam) * (1 - dis) * y * D
    salvadas = (1 - lam) * dis * y * m * V
    perdida = lam * (1 - y) * m * V
    assert np.allclose(R1 - R0, retenido + salvadas - perdida)
    return retenido, salvadas, perdida


def politica_deposito(g, sup, perfiles=list(PERFILES) + [UNIFORME]):
    """Tabla por perfil para las reservas de `g` (columnas p_aj, total_value, is_canceled)."""
    p, V, y = g.p_aj.values, g.total_value.values, g.is_canceled.values
    filas = []
    for s in perfiles:
        d = porcentaje_deposito(p, s, sup)
        assert ((d >= 0) & (d <= 1)).all()
        if s != UNIFORME:
            assert (d[p < sup["PISO"]] == 0).all(), "una reserva bajo el PISO paga depósito"
        paga = d > 0
        E0, E1 = valor_deposito(p, V, d, sup)
        ret, sal, per = componentes_deposito(y, V, d, sup)
        _, lam = reaccion(d, sup)
        filas.append({"perfil": s, "% con depósito": 100 * paga.mean(),
                      "depósito medio % (las que pagan)": 100 * d[paga].mean() if paga.any() else 0.0,
                      "depósito retenido": ret.sum(), "estadías salvadas": sal.sum(),
                      "pérdida por desistimiento": per.sum(), "€ neto realizado": (ret + sal - per).sum(),
                      "€ neto ex ante": (E1 - E0).sum(), "clientes que desisten": (lam * (1 - y)).sum()})
    return pd.DataFrame(filas).set_index("perfil")


def desiste_equilibrio(dep, sup):
    """DESISTE* por hotel × perfil (para el depósito de referencia): el valor de DESISTE en que el € neto
    realizado del perfil llega a 0. Forma cerrada ΣA_i / Σ r_i(A_i + B_i) y, si algún λ_i se recorta en 1,
    brentq; inf si no hay cambio de signo."""
    def neto(g, s, des):
        return politica_deposito(g, {**sup, "DESISTE": des}, [s]).iloc[0]["€ neto realizado"]
    filas = []
    for h, g in dep.groupby("h"):
        m_ = 1 - sup["cv"]
        for s in PERFILES:
            d = porcentaje_deposito(g.p_aj.values, s, sup)
            dis, _ = reaccion(d, sup)
            y, V, r = g.is_canceled.values, g.total_value.values, d / sup["D_REF"]
            A = y * (dis * m_ * V + (1 - dis) * d * V)
            B = (1 - y) * m_ * V
            den = (r * (A + B)).sum()
            lam_eq = A.sum() / den if den > 0 else np.inf
            if np.isfinite(lam_eq) and lam_eq * r.max() > 1:
                lam_eq = brentq(lambda x: neto(g, s, x), 0, 1) if neto(g, s, 1) < 0 else np.inf
            if np.isfinite(lam_eq):
                assert abs(neto(g, s, lam_eq)) < 1e-6 * (A + B).sum()
            filas.append({"hotel": h, "perfil": s, "DESISTE*": lam_eq})
    return pd.DataFrame(filas).pivot_table(index="perfil", columns="hotel", values="DESISTE*").reindex(list(PERFILES))


def desiste_cruce(dep, sup, paso=0.01):
    """Por hotel, el menor DESISTE (barrido de 0 a 1 de a `paso`, con la DISUASION de `sup`) a partir del cual el
    Prudente deja más € neto realizado que el Equilibrado; NaN si no ocurre en el barrido."""
    grilla = np.round(np.arange(0, 1 + 1e-9, paso), 4)
    m_ = 1 - sup["cv"]
    out = {}
    for h, g in dep.groupby("h"):
        y, V, p = g.is_canceled.values, g.total_value.values, g.p_aj.values
        neto = {}
        for s in PERFILES:
            d = porcentaje_deposito(p, s, sup)
            dis, _ = reaccion(d, sup)
            A = y * (dis * m_ * V + (1 - dis) * d * V)          # lo que deja si el cliente no desiste
            B = (1 - y) * m_ * V                                 # lo que se pierde si desiste
            lam = np.minimum(1.0, grilla[:, None] * (d / sup["D_REF"])[None, :])
            neto[s] = ((1 - lam) * A - lam * B).sum(axis=1)      # = € neto realizado de politica_deposito()
        gana = np.where(neto["prudente"] > neto["equilibrado"])[0]
        out[h] = float(grilla[gana[0]]) if len(gana) else np.nan
    return pd.Series(out, name="DESISTE de cruce")


def resultado_deposito(dep, sup):
    """Retenido, estadías salvadas, pérdida por desistimiento y € neto, por hotel × perfil (más la
    uniforme de referencia), y DESISTE* por perfil. `dep`: una fila por reserva con h, p_aj,
    total_value e is_canceled. Devuelve {"tab", "eq"}."""
    return {"tab": pd.concat({h: politica_deposito(g, sup) for h, g in dep.groupby("h")}),
            "eq": desiste_equilibrio(dep, sup)}


def reservas_deposito(dec_dep):
    """Una fila por reserva a partir de decisiones_deposito.parquet (que tiene una por perfil)."""
    r = dec_dep[dec_dep.perfil == PERFILES[0]]
    return r.rename(columns={"hotel": "h", "p_ajustada": "p_aj"})[
        ["id_reserva", "h", "arrival_date", "p_aj", "total_value", "is_canceled"]].reset_index(drop=True)


def deposito(p_ajustada, total_value, sup):
    """Para los dos perfiles: porcentaje, monto, E0, E1 y neto (valor esperado sin y con depósito).

    Es la estimación EX ANTE con la probabilidad al reservar ajustada (`p_ajustada`): lo que vería el
    hotel al recibir la reserva. El resultado realizado del backtest (5.2) usa el desenlace real.
    DISUASION y DESISTE están definidos para un depósito igual a D_REF y se escalan con el monto.
    """
    filas = {}
    for s in PERFILES:
        pct = float(porcentaje_deposito(p_ajustada, s, sup))
        E0, E1 = valor_deposito(p_ajustada, total_value, pct, sup)
        filas[s] = {"pct": pct, "monto": pct * total_value, "E0": float(E0), "E1": float(E1),
                    "neto": float(E1 - E0)}
    return pd.DataFrame(filas).T


# ============================================================================ estadía mínima
TRAMOS = {"0-7": (0, 7), "8-30": (8, 30), "31-90": (31, 90)}
VARIANTES_MINLOS = {
    "adoptada": "regla económica, llena = U·C",
    "promedio": "regla fija común: ocupación promedio del mes y día ≥ U·C, valuada con THETA_i"}


def _p_supera(Q, sigma, umbral):
    return float(1 - norm.cdf((umbral - Q) / sigma))


def resultado_minlos(dl, sup, variante="adoptada"):
    """Costo, beneficio esperado (THETA del modelo) y € neto por hotel × perfil; THETA* de referencia.

    `dl`: decisiones_minlos (una fila por solicitud × perfil) con regla, is_canceled, huerfanas_reales,
    adr_capped, adr_mes, theta, e_huerfanas y rechaza_promedio. variante: "adoptada" (la regla económica) o
    "promedio" (la regla fija común, valuada con THETA_i). La valuación es igual para los dos perfiles:
    THETA (con Q = P50) × (1 + huérfanas reales) × margen del mes − margen de la noche, sobre las rechazadas
    que se presentaban; el perfil cambia solo la decisión. Devuelve {"tab", "matriz", "rechazadas"}.
    """
    todas = dl.drop_duplicates("id_reserva")
    n_dem = todas.groupby("hotel").size()
    n_inc = todas[(todas.is_canceled == 0) & (todas.huerfanas_reales > 0)].groupby("hotel").size()
    ev = dl[dl.regla == "evaluada"]
    ref = ev[ev.perfil == "equilibrado"].set_index("id_reserva")          # THETA con Q = P50
    filas, matriz, ids = [], {}, {}
    for h in sorted(ev.hotel.unique()):
        for s in PERFILES:
            g = ev[(ev.hotel == h) & (ev.perfil == s)]
            margen_propio = g.adr_capped * (1 - sup["cv"])
            margen_mes = g.adr_mes * (1 - sup["cv"])
            if variante == "adoptada":
                rech = (g.theta * (1 + g.e_huerfanas) * margen_mes > margen_propio).values
            else:
                rech = g.rechaza_promedio.values.astype(bool)
            th = ref.loc[g.id_reserva, "theta"].values
            rp = rech & (g.is_canceled.values == 0)
            recup = (1 + g.huerfanas_reales.values)
            costo = margen_propio.values[rp].sum()
            recuperable = (margen_mes.values * recup)[rp].sum()
            beneficio = (th * margen_mes.values * recup)[rp].sum()
            filas.append({"hotel": h, "perfil": s, "rechazadas": int(rech.sum()),
                          "% de la demanda de 1 noche": 100 * rech.sum() / n_dem[h],
                          "rechazadas que se presentaban": int(rp.sum()),
                          "precisión %": 100 * (g.huerfanas_reales.values[rp] > 0).mean() if rp.any() else np.nan,
                          "cobertura %": 100 * (rp & (g.huerfanas_reales.values > 0)).sum() / n_inc.get(h, np.nan),
                          "costo €": costo, "beneficio €": beneficio, "€ neto": beneficio - costo,
                          "THETA_i medio (rechazadas)": th[rp].mean() if rp.any() else np.nan,
                          "THETA*": costo / recuperable if recuperable > 0 else np.nan})
            matriz[(h, s)] = {"no se vende (THETA = 0)": -costo,
                              "como estima el modelo (THETA_i)": beneficio - costo,
                              "se vende siempre (THETA = 1)": recuperable - costo}
            ids[(h, s)] = set(g.id_reserva.values[rech])
    return {"tab": pd.DataFrame(filas).set_index(["hotel", "perfil"]),
            "matriz": pd.DataFrame(matriz).T.rename_axis(["hotel", "perfil"]), "rechazadas": ids}


def estadia_minima(dn, hotel, noche, antelacion, C, adr_capped, f_larga, sup):
    """Para los dos perfiles: se rechaza la solicitud de 1 noche?

    THETA = P_llenado x f_larga: P_llenado = P(demanda neta de la noche >= U*C + 1), con Q = P50
    (Equilibrado) o P10 (Prudente) y el sigma de 4.4; f_larga = f_larga[hotel][tramo de antelacion].
    Huerfanas esperadas = P(vecina >= U*C) de la noche anterior (a antelacion - 1) y la siguiente (a
    antelacion + 1); una vecina sin pronostico cuenta 0. Se rechaza si
    THETA x (1 + huerfanas esperadas) x margen del mes > adr_capped x (1 - cv).
    THETA* = el THETA a partir del cual conviene rechazar = margen propio / (margen del mes x (1 + huerfanas)).
    Acepta antelacion 0 (pronostico a 1 dia). Con antelacion mayor al ultimo H de la grilla no hay
    pronostico armado con informacion de ese momento: la solicitud se acepta siempre.
    Con tarifa 0 (adr_capped = 0) tambien se acepta siempre: rechazarla no cuesta nada y la regla la
    rechazaria con cualquier beneficio positivo, aunque no haya ingreso en juego.
    """
    noche = pd.Timestamp(noche)
    h_max = int(dn["H"].max())
    costo = adr_capped * (1 - sup["cv"])
    if antelacion > h_max:
        return pd.DataFrame({s: {"P_llenado": None, "THETA": None, "E_huerfanas": None, "THETA*": None,
                                 "beneficio_esperado": None, "costo": costo, "rechaza": False,
                                 "nota": f"se acepta siempre (> {h_max} dias)"} for s in PERFILES}).T
    if adr_capped == 0:
        return pd.DataFrame({s: {"P_llenado": None, "THETA": None, "E_huerfanas": None, "THETA*": None,
                                 "beneficio_esperado": None, "costo": 0.0, "rechaza": False,
                                 "nota": "se acepta siempre (tarifa 0)"} for s in PERFILES}).T
    r = demanda_neta(dn, hotel, noche, antelacion)
    vec = []
    for desp in (-1, 1):
        try:
            vec.append(demanda_neta(dn, hotel, noche + pd.Timedelta(days=desp), antelacion + desp))
        except (KeyError, ValueError):
            vec.append(None)
    tramo = next(t for t, (a, b) in TRAMOS.items() if a <= max(antelacion, 0) <= b)
    fl = f_larga[hotel][tramo]
    margen_mes = sup["ADR"][hotel][noche.month] * (1 - sup["cv"])
    filas = {}
    for s in PERFILES:
        q = Q_MINLOS[s]
        p_ll = _p_supera(float(r[q]), float(r["sigma"]), sup["U"] * C + 1)   # llena = U*C
        theta = p_ll * fl
        e_h = sum(0.0 if v is None else _p_supera(float(v[q]), float(v["sigma"]), sup["U"] * C) for v in vec)
        ben = theta * (1 + e_h) * margen_mes
        filas[s] = {"P_llenado": p_ll, "f_larga": fl, "THETA": theta, "E_huerfanas": e_h,
                    "THETA*": costo / (margen_mes * (1 + e_h)) if margen_mes > 0 else np.nan,
                    "beneficio_esperado": ben, "costo": costo, "rechaza": ben > costo, "nota": "evaluada"}
    return pd.DataFrame(filas).T


# ============================================================================ resumen
INCIDENTE = {"sobreventa": "reubicación", "depósito": "cliente que desiste", "estadía mínima": "solicitud rechazada"}


def resumen_palancas(res_ob, tab_dep, eq_dep, tab_minlos, hoteles):
    """Tabla hotel × palanca × perfil: decisión, € (test), incidentes, contra-métrica y etiqueta."""
    filas = []
    for h in hoteles:
        for H in (7, 30):
            for s in PERFILES:
                r = res_ob.loc[(h, H, s)]
                filas.append({"hotel": h, "palanca": f"sobreventa a {H} días", "perfil": s,
                              "decisión": f"OB medio {r.OB_medio:.1f} hab./noche",
                              "€ (test)": r.eur_vs_sin, "incidentes": r.walks,
                              "contra-métrica": f"{r['reubicaciones/noche']:.2f} reubicaciones/noche; "
                                                f"{r['% noches con reubicaciones']:.0f}% de noches con alguna",
                              "etiqueta": "VALIDADO (costos SUPUESTO)"})
        for s in PERFILES:
            r = tab_dep.loc[(h, s)]
            q = eq_dep.loc[s, h]
            filas.append({"hotel": h, "palanca": "depósito (realizado)", "perfil": s,
                          "decisión": f"{r['% con depósito']:.1f}% de las reservas con depósito; "
                                      f"depósito medio {r['depósito medio % (las que pagan)']:.1f}% del valor",
                          "€ (test)": r["€ neto realizado"], "incidentes": r["clientes que desisten"],
                          "contra-métrica": f"{r['clientes que desisten']:.0f} clientes que desisten; "
                                            + (f"DESISTE* = {q:.2f}" if np.isfinite(q) else "DESISTE* > 1"),
                          "etiqueta": "retenido VALIDADO; disuasión y desistimiento PROPOSITIVO"})
        for s in PERFILES:
            r = tab_minlos.loc[(h, s)]
            cm = f"{int(r['rechazadas que se presentaban'])} se presentaban"
            if np.isfinite(r["precisión %"]):
                cm += f"; precisión {r['precisión %']:.0f}%"
            if np.isfinite(r["THETA_i medio (rechazadas)"]):
                cm += f"; THETA medio {r['THETA_i medio (rechazadas)']:.2f}"
            if np.isfinite(r["THETA*"]):
                cm += f" (THETA* {r['THETA*']:.2f})"
            filas.append({"hotel": h, "palanca": "estadía mínima", "perfil": s,
                          "decisión": f"{int(r.rechazadas)} solicitudes rechazadas ({r['% de la demanda de 1 noche']:.0f}%)",
                          "€ (test)": r["€ neto"], "incidentes": float(r.rechazadas), "contra-métrica": cm,
                          "etiqueta": "costo VALIDADO; beneficio estimado por el modelo"})
    return pd.DataFrame(filas).set_index(["hotel", "palanca", "perfil"])


def mejor_perfil(resumen):
    """Perfil con mayor € (test) por hotel × palanca."""
    return resumen["€ (test)"].unstack("perfil").idxmax(axis=1)


def _palanca_base(p):
    return "sobreventa" if p.startswith("sobreventa") else ("depósito" if p.startswith("depósito") else p)


def precio_tranquilidad(resumen, desiste_cruce=None):
    """Por hotel × palanca (más el total de los dos hoteles, con la sobreventa a 7 y 30 días sumada): Δ€ y Δ
    incidentes (Equilibrado − Prudente), precio = Δ€ / Δ incidentes y la frase que lo lee. `desiste_cruce`
    (Series por hotel, de desiste_cruce()) agrega al depósito el DESISTE a partir del cual conviene el Prudente."""
    t = resumen[["€ (test)", "incidentes"]].copy()
    t = t.rename(index=_palanca_base, level="palanca").groupby(level=["hotel", "palanca", "perfil"], sort=False).sum()
    tot = t.groupby(level=["palanca", "perfil"], sort=False).sum()
    tot.index = pd.MultiIndex.from_tuples([("Total", p, s) for p, s in tot.index], names=t.index.names)
    t = pd.concat([t, tot])
    filas = []
    for (h, p), g in t.groupby(level=["hotel", "palanca"], sort=False):
        e, i = g.xs("equilibrado", level="perfil").iloc[0], g.xs("prudente", level="perfil").iloc[0]
        de, di = e["€ (test)"] - i["€ (test)"], e["incidentes"] - i["incidentes"]
        inc = INCIDENTE[p]
        if de > 0 and di > 0:
            precio = de / di
            frase = (f"El Prudente conviene si cada {inc} le cuesta al hotel, además de lo que ya se cuenta, "
                     f"más de {f'{precio:,.0f}'.replace(',', '.')} €")
        elif de <= 0 and di >= 0:
            precio, frase = np.nan, "El Prudente deja más (o lo mismo) y no tiene más incidentes: conviene siempre"
        elif de > 0 and di <= 0:
            precio, frase = np.nan, "El Equilibrado deja más y no tiene más incidentes: conviene siempre"
        else:
            precio, frase = np.nan, "El Prudente deja más pero tiene más incidentes"
        if p == "depósito" and desiste_cruce is not None:
            dc = desiste_cruce.sum() if h == "Total" else desiste_cruce.get(h, np.nan)
            if h != "Total" and np.isfinite(dc):
                frase += f"; o si desiste ante un depósito del 25% más del {100 * dc:.0f}% de los clientes"
        filas.append({"hotel": h, "palanca": p, "€ Equilibrado": e["€ (test)"], "€ Prudente": i["€ (test)"],
                      "incidentes Equilibrado": e["incidentes"], "incidentes Prudente": i["incidentes"],
                      "Δ€": de, "Δ incidentes": di, "precio (€ por incidente)": precio, "lectura": frase})
    return pd.DataFrame(filas).set_index(["hotel", "palanca"])
