# -*- coding: utf-8 -*-
"""Atalaya: panel de capacidad para el administrador del hotel.

Demo web de la tesis. Se corre con:

    streamlit run app.py

Solo lee datos/ (lo arma preparar_demo.py). Toda decisión se calcula en vistas.py con utils_decisiones.py; acá
solo se dibuja el panel.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DEMO = Path(__file__).resolve().parent
LOGO = DEMO / "logo.png"
st.set_page_config(page_title="Atalaya", page_icon=str(LOGO) if LOGO.exists() else None, layout="wide",
                   initial_sidebar_state="collapsed")

import vistas as V                                                                        # noqa: E402
from vistas import PALETA as P, PERFILES, NOMBRE_PERFIL, HOTELES, eur, eur_signo, num, pct   # noqa: E402

try:
    D = V.datos()
except FileNotFoundError:
    st.error("Faltan los datos de la demo: correr `python demo/preparar_demo.py` con el Python de la tesis.")
    st.stop()

ss = st.session_state
CONFIG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False}
MES0, NOCHE0 = 6, pd.Timestamp("2017-06-30")        # junio en City: noches bajas, picos y las tres decisiones
DEFECTO = {"vista": "Calendario", "hotel": "City", "perfil": "equilibrado", "mes": MES0, "ant": 14, "H_ob": 30,
           "noche": NOCHE0, "aplic_ob": {}, "aplic_eml": {}, **{f"sup_{k}": float(D.SUP0[k]) for k in V.SLIDERS}}
for _k, _v in DEFECTO.items():
    ss.setdefault(_k, _v)


def ligado(nombre):
    """Control cuyo valor vive en ss[nombre] (se conserva aunque el control no se dibuje)."""
    wkey = "_w_" + nombre
    ss[wkey] = ss[nombre]

    def guardar():
        ss[nombre] = ss[wkey]
    return {"key": wkey, "on_change": guardar}


def sup_actual():
    return {**D.SUP0, **{k: round(float(ss[f"sup_{k}"]), 2) for k in V.SLIDERS}}


def volver_a_defecto():
    for k in V.SLIDERS:
        ss[f"sup_{k}"] = float(D.SUP0[k])


# ------------------------------------------------------------------------------------------------ estilo
st.html(f"""<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stHeader"] {{ display: none; }}
.block-container {{ padding: 1.4rem 2rem 3rem 2rem; max-width: 1500px; }}
.marca {{ display: flex; align-items: center; gap: 14px; }}
.marca img {{ width: 44px; height: 44px; }}
.marca .n {{ font-size: 26px; font-weight: 700; color: {P['noche']}; line-height: 1.05; letter-spacing: .2px; }}
.marca .s {{ font-size: 13.5px; color: {P['gris']}; }}
.chip {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12.5px; font-weight: 600; }}
.chip.mod {{ background: {P['ambar_f']}; color: {P['ambar']}; }}
.tarjeta {{ background: {P['blanco']}; border: 1px solid {P['borde']}; border-radius: 14px; padding: 16px 18px; }}
.etq {{ font-size: 11.5px; letter-spacing: .9px; text-transform: uppercase; color: {P['gris']}; font-weight: 600; }}
.titulo {{ font-size: 22px; font-weight: 700; color: {P['noche']}; line-height: 1.2; }}
.sub {{ font-size: 14px; color: {P['pizarra']}; line-height: 1.45; }}
.chico {{ font-size: 12.5px; color: {P['gris']}; line-height: 1.4; }}
.cifra {{ font-size: 30px; font-weight: 700; color: {P['noche']}; line-height: 1.15; }}
.cifra.terra {{ color: {P['terra']}; }} .cifra.verde {{ color: {P['verde']}; }}
.mas {{ color: {P['verde']}; font-weight: 700; }} .menos {{ color: {P['terra']}; font-weight: 700; }}
.res {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 10px; }}
.res > div {{ background: {P['tinte']}; border-radius: 10px; padding: 10px 12px; }}
.res .v {{ font-size: 19px; font-weight: 700; color: {P['noche']}; }}
.cadena {{ display: grid; grid-template-columns: 1fr auto 1fr auto 1fr; gap: 6px; align-items: center; margin: 10px 0 6px 0; }}
.cadena .c {{ background: {P['tinte']}; border-radius: 10px; padding: 8px 10px; text-align: center; }}
.cadena .c b {{ display: block; font-size: 20px; color: {P['noche']}; }}
.cadena .op {{ font-size: 18px; color: {P['gris_m']}; }}
.ley {{ display: flex; flex-wrap: wrap; gap: 14px; align-items: center; font-size: 12.5px; color: {P['pizarra']}; }}
.ley i {{ display: inline-block; width: 16px; height: 16px; border-radius: 4px; vertical-align: -3px; margin-right: 5px;
  border: 1px solid {P['borde']}; }}
.fila-r {{ display: grid; grid-template-columns: 54px 1fr; gap: 10px; align-items: center; padding: 7px 0;
  border-bottom: 1px solid {P['gris_f']}; }}
.fila-r:last-child {{ border-bottom: none; }}
.fila-r .q {{ font-size: 17px; font-weight: 700; text-align: right; }}
.nota {{ font-size: 12px; color: {P['gris']}; font-style: italic; }}
.aplicado {{ display: inline-block; background: {P['celeste']}; color: {P['noche']}; border-radius: 999px;
  padding: 4px 12px; font-size: 13px; font-weight: 600; }}
[data-testid="stPopoverBody"] {{ min-width: 380px; }}
</style>""")


def html(s):
    st.html(s)


def bloque_resultados(titulos, celdas):
    """Tres cajas de resultados: esta noche, en el mes y en la temporada."""
    cajas = "".join(f"<div><div class='etq'>{t}</div>{c}</div>" for t, c in zip(titulos, celdas))
    return f"<div class='res'>{cajas}</div>"


def clase(x):
    return "mas" if x > 0.5 else ("menos" if x < -0.5 else "")


# ------------------------------------------------------------------------------------------------ encabezado
def encabezado(sup):
    c1, c2, c3, c4 = st.columns([3.2, 2.2, 2.2, 1.1], vertical_alignment="center")
    logo = ""
    if LOGO.exists():
        import base64
        logo = f"<img src='data:image/png;base64,{base64.b64encode(LOGO.read_bytes()).decode()}' alt=''>"
    chip = "<span class='chip mod'>Supuestos modificados</span>" if not V.es_por_defecto(sup) else ""
    c1.html(f"<div class='marca'>{logo}<div><div class='n'>Atalaya</div><div class='s'>Panel de capacidad. "
            f"Simulación sobre la temporada 2017 {chip}</div></div></div>")
    c2.segmented_control("Hotel", list(HOTELES), format_func=lambda h: HOTELES[h], required=True,
                         label_visibility="collapsed", **ligado("hotel"))
    c3.segmented_control("Perfil", list(PERFILES), format_func=NOMBRE_PERFIL.get, required=True,
                         label_visibility="collapsed", help="Equilibrado: lo que más deja en valor esperado. "
                         "Prudente: cede algo de valor a cambio de menos incidentes con clientes.", **ligado("perfil"))
    with c4.popover("Supuestos", width="stretch"):
        html("<div class='etq'>Costos y reacción de los clientes</div>")
        for k, (nombre, _, _, paso) in V.SLIDERS.items():
            lo, hi = V.rango_slider(k)
            st.slider(nombre, float(lo), float(hi), step=paso, format="%.1f" if paso >= 0.1 else "%.2f",
                      **ligado(f"sup_{k}"))
        st.button("Volver a los valores por defecto", on_click=volver_a_defecto, width="stretch")
    st.segmented_control("Vista", ["Calendario", "Reservas"], required=True, label_visibility="collapsed",
                         **ligado("vista"))


# ------------------------------------------------------------------------------------------------ calendario
def cambio_mes():
    ss.mes = ss["_w_mes"]
    cal = V.calendario(ss.hotel, ss.mes, ss.ant, sup_actual())
    ss.noche = pd.Timestamp(cal.loc[cal.ocup.idxmax(), "noche"])


def clic_calendario():
    try:
        puntos = ss["cal"]["selection"]["points"]
    except (KeyError, TypeError):
        return
    if puntos:
        dato = puntos[0].get("customdata")
        dato = dato[0] if isinstance(dato, (list, tuple)) else dato
        if dato:
            ss.noche = pd.Timestamp(dato)


def pantalla_calendario(sup):
    hotel, perfil = ss.hotel, ss.perfil
    if ss.noche not in set(V.noches_mes(ss.mes)):
        ss.noche = V.noches_mes(ss.mes)[0]
    c1, c2, c3 = st.columns([3.4, 2.2, 3], vertical_alignment="bottom")
    wkey = "_w_mes"
    ss[wkey] = ss.mes
    c1.segmented_control("Mes", V.meses(), format_func=lambda m: V.MESES[m].capitalize(), required=True,
                         key=wkey, on_change=cambio_mes)
    c2.segmented_control("Cada noche vista a", [7, 14, 30], format_func=lambda a: f"{a} días", required=True,
                         **ligado("ant"), help="Cuántos días antes de cada noche se mira la demanda neta y la "
                         "estadía mínima. La sobreventa se decide a 7 o a 30 días, en su panel.")
    cal = V.calendario(hotel, ss.mes, ss.ant, sup)
    aplicadas = {n: u for (h, n), u in ss.aplic_eml.items() if h == hotel}
    izq, der = st.columns([1.12, 1], gap="large")
    with izq:
        tramos = "".join(f"<span><i style='background:{t[3]}'></i>{t[2]}</span>" for t in V.TRAMOS)
        html(f"<div class='ley'><b>Demanda neta sobre la capacidad</b>{tramos}</div>")
        st.plotly_chart(V.fig_calendario(cal, perfil, ss.noche, aplicadas), key="cal", on_select=clic_calendario,
                        selection_mode="points", config=CONFIG, theme=None)
        n_r = int(cal[f"restringe_{perfil}"].sum())
        html(f"<div class='ley'><span><i style='border:2px dotted {P['noche']}; background:#fff'></i>"
             f"Propone restringir estadías de 1 noche ({n_r} noches con el {NOMBRE_PERFIL[perfil]})</span>"
             f"<span><i style='border:3px solid {P['noche']}; background:#fff'></i>Restricción aplicada</span></div>")
        tarjeta_estadia(hotel, ss.noche, perfil, sup)
    with der:
        panel_noche(hotel, ss.noche, perfil, sup, cal)


def panel_noche(hotel, noche, perfil, sup, cal):
    C = D.CAP[hotel]
    f = cal[cal.noche == noche].iloc[0]
    html(f"<div class='etq'>{HOTELES[hotel]}</div><div class='titulo'>{V.fecha_larga(noche)}</div>"
         f"<div class='sub'>Demanda neta esperada a {ss.ant} días: <b>{num(f.p50)} de {C}</b> habitaciones "
         f"({pct(f.ocup)}), entre {num(f.p10)} y {num(f.p90)}. Ocupación real: {num(f.real)}.</div>")
    st.plotly_chart(V.fig_banda(hotel, noche, C, sup["U"]), config=CONFIG, theme=None, key="banda")
    tarjeta_sobreventa(hotel, noche, perfil, sup)


def aplicar_ob(clave, L):
    ss.aplic_ob = {**ss.aplic_ob, clave: L}


def deshacer(dic, clave):
    ss[dic] = {k: v for k, v in ss[dic].items() if k != clave}


def ir_a_reservas():
    ss.vista = "Reservas"


def tarjeta_sobreventa(hotel, noche, perfil, sup):
    with st.container(border=True):
        a, b = st.columns([2, 1.3], vertical_alignment="center")
        a.html("<div class='etq'>Sobreventa</div><div class='sub'>¿Cuántas reservas acepto para esta noche?</div>")
        b.segmented_control("Decidida a", [7, 30], format_func=lambda h: f"a {h} días", required=True,
                            label_visibility="collapsed", **ligado("H_ob"))
        H = ss.H_ob
        v = V.vista_sobreventa(hotel, noche, H, sup)
        s, o = v[perfil], v[V.OTRO[perfil]]
        html(f"<div class='cifra'>Aceptar hasta {s['L']} reservas</div><div class='sub'>Sobrevender <b>{s['OB']}</b> "
             f"sobre {v['C']} habitaciones. Con el {NOMBRE_PERFIL[V.OTRO[perfil]]}: hasta {o['L']}.</div>")
        clave = (hotel, noche, H)
        if clave in ss.aplic_ob:
            c1, c2 = st.columns([3, 1], vertical_alignment="center")
            c1.html(f"<span class='aplicado'>Límite aplicado: {ss.aplic_ob[clave]} reservas</span>")
            c2.button("Deshacer", key="des_ob", on_click=deshacer, args=("aplic_ob", clave), type="tertiary")
        else:
            st.button(f"Aplicar límite de {s['L']} reservas", type="primary", key="apl_ob", on_click=aplicar_ob,
                      args=(clave, s["L"]))
        celdas = []
        for k in [dict(noche=noche), dict(mes=noche.month), {}]:
            r = V.resultado_sobreventa(hotel, H, sup, **k)
            if r is None:
                celdas.append("<div class='chico'>La demanda no llegó a completar el hotel: el límite no se usó.</div>")
                continue
            e, g = r[perfil], r["regla"]
            celdas.append(f"<div class='v {clase(e['eur'])}'>{eur_signo(e['eur'])}</div>"
                          f"<div class='chico'>frente a no sobrevender, {num(e['reub'], 1 if 'noche' in k else 0)} "
                          f"reubicaciones</div><div class='chico'>Regla fija: <span class='{clase(g['eur'])}'>"
                          f"{eur_signo(g['eur'])}</span>, {num(g['reub'], 1 if 'noche' in k else 0)} reubicaciones</div>")
        html(bloque_resultados(["Resultado esta noche", f"En {V.MESES[noche.month]}", "En la temporada"], celdas))
        # Las reservas que se espera que se cancelen (riesgo hoy, a H días)
        t = V.cartera(hotel, noche, H, perfil, sup)
        html(f"<div class='etq' style='margin-top:14px'>Reservas que se espera que se cancelen</div>"
             f"<div class='sub'>De las {len(t)} reservas ya hechas, se espera que se cancelen <b>{num(t.q.sum())}</b>. "
             f"Estas son las de más riesgo hoy:</div>")
        filas = ""
        for _, r in t.head(4).iterrows():
            fila = V.fila_hoy(hotel, noche, H, r.id_reserva)
            sube = [f"{V.nombre_variable(fila[f'var{k}'])}: {V.texto_valor(fila[f'var{k}'], fila[f'valor{k}'])}"
                    for k in range(1, 7) if not pd.isna(fila.get(f"var{k}")) and fila[f"aporte{k}"] > 0][:2]
            baja = [f"{V.nombre_variable(fila[f'var{k}'])}: {V.texto_valor(fila[f'var{k}'], fila[f'valor{k}'])}"
                    for k in range(1, 7) if not pd.isna(fila.get(f"var{k}")) and fila[f"aporte{k}"] < 0][:1]
            filas += (f"<div class='fila-r'><div class='q' style='color:{P['terra']}'>{pct(r.q)}</div><div>"
                      f"<div class='sub'>Reserva {r.id_reserva}: {V.SEGMENTO.get(r.market_segment, r.market_segment)}, "
                      f"{num(r.total_nights)} noches, {eur(r.total_value)}</div><div class='chico'>Sube: "
                      f"{', '.join(sube) or 'nada en particular'}" + (f". Baja: {', '.join(baja)}" if baja else "")
                      + "</div></div></div>")
        html(filas)
        st.button(f"Ver las {len(t)} reservas y por qué", on_click=ir_a_reservas, key="ver_res")


def aplicar_eml(clave, u):
    ss.aplic_eml = {**ss.aplic_eml, clave: u}


def tarjeta_estadia(hotel, noche, perfil, sup):
    with st.container(border=True):
        e = V.eml(hotel, noche, ss.ant, sup)
        s, o = e[perfil], e[V.OTRO[perfil]]
        html(f"<div class='etq'>Estadía mínima, {V.fecha_larga(noche).lower()}</div><div class='sub'>¿Acepto estadías "
             f"de 1 noche para esta fecha?</div>")
        mes = V.MESES[noche.month]
        if not s["evaluada"]:
            html("<div class='cifra verde'>Se aceptan todas</div>")
            return
        if s["restringe"]:
            html(f"<div class='cifra terra'>1 noche solo desde {eur(s['umbral'])}</div><div class='sub'>Hoy, a "
                 f"{ss.ant} días, se rechazaría la solicitud típica: la tarifa media de {mes} es {eur(e['tarifa_media'])}."
                 f" Con el {NOMBRE_PERFIL[V.OTRO[perfil]]}: desde {eur(o['umbral'])}.</div>")
        elif s["umbral"] < 1:
            html(f"<div class='cifra verde'>Sin restricción</div><div class='sub'>Hoy, a {ss.ant} días, se aceptan "
                 f"todas las estadías de 1 noche: no se espera que la noche se llene.</div>")
        else:
            html(f"<div class='cifra verde'>Sin restricción</div><div class='sub'>Solo se rechazaría una solicitud "
                 f"de 1 noche que pague menos de {eur(s['umbral'])} (la tarifa media de {mes} es "
                 f"{eur(e['tarifa_media'])}). Con el {NOMBRE_PERFIL[V.OTRO[perfil]]}: desde {eur(o['umbral'])}.</div>")
        q = "la demanda más probable" if perfil == "equilibrado" else "una demanda baja"
        html(f"""<div class='cadena'>
            <div class='c'><span class='chico'>La noche se llena</span><b>{pct(s['P_llenado'])}</b></div>
            <div class='op'>×</div>
            <div class='c'><span class='chico'>La ocupa una estadía larga</span><b>{pct(s['f_larga'])}</b></div>
            <div class='op'>=</div>
            <div class='c'><span class='chico'>Chance de revenderla</span><b>{pct(s['THETA'])}</b></div></div>
            <div class='chico'>Calculado con {q}. Además quedarían {num(s['E_huerfanas'], 1)} noches vecinas sueltas.
            Esperar una estadía más larga deja {eur(s['beneficio'])}: conviene rechazar a quien pague menos que eso
            neto de costos, {eur(s['umbral'])} de tarifa. Se vuelve a evaluar cada día.</div>""")
        clave = (hotel, noche)
        if clave in ss.aplic_eml:
            c1, c2 = st.columns([3, 1], vertical_alignment="center")
            c1.html(f"<span class='aplicado'>Restricción aplicada: 1 noche desde {eur(ss.aplic_eml[clave])}</span>")
            c2.button("Deshacer", key="des_eml", on_click=deshacer, args=("aplic_eml", clave), type="tertiary")
        elif s["restringe"]:
            st.button(f"Aplicar hoy: 1 noche solo desde {eur(s['umbral'])}", type="primary", key="apl_eml",
                      on_click=aplicar_eml, args=(clave, s["umbral"]))
        celdas = []
        sol = V.solicitudes_noche(hotel, noche)
        for k in [dict(noche=noche), dict(mes=noche.month), {}]:
            r = V.resultado_eml(hotel, sup, **k)
            if r is None:
                celdas.append("<div class='chico'>No llegaron solicitudes de 1 noche para esta fecha.</div>")
                continue
            x, g = r[perfil], r["regla"]
            celdas.append(f"<div class='v {clase(x['eur'])}'>{eur_signo(x['eur'])}</div><div class='chico'>frente a "
                          f"aceptarlas todas, {num(x['rechazadas'])} rechazadas</div><div class='chico'>Regla fija: "
                          f"<span class='{clase(g['eur'])}'>{eur_signo(g['eur'])}</span></div>")
        html(bloque_resultados(["Resultado esta noche", f"En {mes}", "En la temporada"], celdas))
        if len(sol):
            with st.expander(f"Las {len(sol)} solicitudes reales de 1 noche para esta fecha"):
                html("<div class='chico'>Cada una se evaluó el día que llegó, con la demanda neta de ese momento y su "
                     "tarifa.</div>")
                st.dataframe(pd.DataFrame({
                    "Llegó con": [f"{a} días" for a in sol.antelacion], "Tarifa": [eur(x) for x in sol.adr_capped],
                    NOMBRE_PERFIL[perfil]: np.where(sol[perfil], "Rechazar", "Aceptar"),
                    "¿Se presentaba?": np.where(sol.is_canceled == 0, "sí", "no")}), hide_index=True, width="stretch")


# ------------------------------------------------------------------------------------------------ reservas
def color_riesgo(x):
    if pd.isna(x):
        return f"color: {P['gris_m']}"
    a = min(max((x - 0.1) / 0.6, 0), 1)                       # blanco hasta 10%, terracota pleno desde 70%
    r = int(255 + a * (0xB4 - 255)); g = int(255 + a * (0x53 - 255)); b = int(255 + a * (0x2A - 255))
    return f"background-color: rgb({r},{g},{b}); color: {'#FFFFFF' if a > 0.55 else P['noche']}; font-weight: 600"


def pantalla_reservas(sup):
    hotel, perfil, noche, H = ss.hotel, ss.perfil, ss.noche, ss.H_ob
    c1, c2, c3 = st.columns([3.6, 1.6, 2.6], vertical_alignment="bottom")
    c1.html(f"<div class='etq'>{HOTELES[hotel]}</div><div class='titulo'>Reservas de la noche del "
            f"{V.fecha_corta(noche)}</div><div class='sub'>Las reservas ya hechas que ocupan esa noche, vistas "
            f"{H} días antes. Clic en cualquier dato de una reserva para ver por qué.</div>")
    c2.segmented_control("Vistas a", [7, 30], format_func=lambda h: f"a {h} días", required=True, **ligado("H_ob"))
    c3.selectbox("Noche", D.NOCHES, format_func=lambda n: V.fecha_larga(n) + f" de {n.year}", **ligado("noche"))
    r = V.resultado_deposito(hotel, sup, noche.month)
    if r:
        s, u = r[perfil], r["uniforme"]
        html(f"""<div class='tarjeta' style='margin:6px 0 12px 0'><div class='etq'>Depósito dinámico en
            {V.MESES[noche.month]}, {NOMBRE_PERFIL[perfil]}</div><div style='display:grid;
            grid-template-columns: 1.2fr 1fr 1fr; gap:14px; align-items:end'>
            <div><div class='cifra'>{pct(s['recupero'], 1)}</div><div class='chico'>del valor de las reservas que se
            cancelaron queda retenido (depósito igual del 25%: {pct(u['recupero'], 1)})</div></div>
            <div><div class='v' style='font-size:20px;font-weight:700;color:{P['noche']}'>{eur(s['retenido'])}</div>
            <div class='chico'>retenido en {r['n']} llegadas del mes (igual del 25%: {eur(u['retenido'])})</div></div>
            <div><div class='v' style='font-size:20px;font-weight:700;color:{P['noche']}'>{pct(s['pct_con'] / 100)}
            </div><div class='chico'>de las reservas paga algún depósito; el resto tiene riesgo bajo</div></div></div>
            <div class='nota' style='margin-top:6px'>El depósito es una propuesta: cuántos clientes desistirían o
            dejarían de cancelar es un supuesto (se mueve en Supuestos).</div></div>""")
    t = V.cartera(hotel, noche, H, perfil, sup)
    tabla = pd.DataFrame({
        "Reserva": t.id_reserva.astype(str), "Segmento": [V.SEGMENTO.get(x, x) for x in t.market_segment],
        "Noches": t.total_nights, "Valor": t.total_value, "Reservada": t.booking_date.dt.strftime("%d/%m/%y"),
        "Riesgo al reservar": [("—" if pd.isna(p) or s == "entrenamiento" else pct(p)) for p, s in zip(t.p_aj, t.particion)],
        "Depósito": ["—" if pd.isna(x) else eur(x) for x in t.dep_eur],
        f"Riesgo hoy ({H} días)": np.where(t.ya_en_casa, 0.0, t.q),
        "¿Se canceló?": np.where(t.is_canceled == 1, "sí", "no")})
    p_res = np.where(t.particion == "entrenamiento", np.nan, t.p_aj)
    estilo = (tabla.style
              .map(color_riesgo, subset=[f"Riesgo hoy ({H} días)"])
              .apply(lambda _: [color_riesgo(x) for x in p_res], subset=["Riesgo al reservar"])
              .format({"Valor": eur, f"Riesgo hoy ({H} días)": pct})
              .map(lambda v: f"color: {P['terra']}; font-weight: 600" if v == "sí" else "", subset=["¿Se canceló?"]))
    izq, der = st.columns([1.5, 1], gap="medium")
    with izq:
        ev = st.dataframe(estilo, hide_index=True, width="stretch", height=640, on_select="rerun",
                          selection_mode="single-cell", key=f"tabla_{hotel}_{noche:%Y%m%d}_{H}")
        html(f"<div class='chico'>Riesgo al reservar: el que usa el depósito, calculado el día en que entró la reserva "
             f"(— si se reservó antes del período evaluado, porque el modelo aprendió con ella). "
             f"Riesgo hoy: el que le queda a {H} días de la noche, el que usa la sobreventa. Suman {num(t.q.sum(), 1)} "
             f"cancelaciones esperadas.</div>")
    celdas = ev.selection.cells if ev and ev.selection else []
    i = int(celdas[0][0]) if celdas else 0
    with der:
        detalle_reserva(t.iloc[i], hotel, noche, H, perfil, sup)


def detalle_reserva(r, hotel, noche, H, perfil, sup):
    html(f"<div class='etq'>Reserva {r.id_reserva}</div><div class='titulo' style='font-size:19px'>"
         f"{V.texto_reserva(r)}</div><div class='chico'>Reservada el {V.fecha_corta(r.booking_date)}, llega el "
         f"{V.fecha_corta(r.arrival_date)}. " + (f"Se canceló el {V.fecha_corta(r.reservation_status_date)}."
                                                  if r.is_canceled == 1 else "Se presentó.") + "</div>")
    with st.container(border=True):
        if r.ya_en_casa:
            html(f"<div class='etq'>Riesgo hoy</div><div class='sub'>A {H} días de la noche ya está alojada: no puede "
                 "cancelar esa noche.</div>")
        else:
            html(f"<div class='etq'>Riesgo hoy, a {H} días de la noche</div><div class='cifra terra'>{pct(r.q)}</div>"
                 "<div class='chico'>Lo que usa la sobreventa. Qué lo sube (terracota) y qué lo baja (azul):</div>")
            st.plotly_chart(V.fig_explicacion(*V.explicacion(V.fila_hoy(hotel, noche, H, r.id_reserva), r.q)),
                            config=CONFIG, theme=None, key="exp_hoy")
    with st.container(border=True):
        fila = V.fila_al_reservar(r.id_reserva)
        if fila is None or r.particion == "entrenamiento":
            html("<div class='etq'>Riesgo al reservar y depósito</div><div class='sub'>Se reservó antes del período "
                 "evaluado: el modelo al reservar aprendió con ella, así que no se muestra su riesgo.</div>")
            return
        dep = f"{pct(r.dep_pct)} del valor, {eur(r.dep_eur)}" if r.dep_pct > 0 else "no se pide (riesgo bajo)"
        html(f"<div class='etq'>Riesgo al reservar y depósito ({NOMBRE_PERFIL[perfil]})</div>"
             f"<div class='cifra'>{pct(r.p_aj)} <span style='font-size:17px;color:{P['pizarra']}'>de riesgo, depósito "
             f"{dep}</span></div><div class='chico'>El {NOMBRE_PERFIL[perfil]} pide el "
             f"{num(100 * sup['TOPE'][perfil])}% del riesgo sobre el valor, desde un riesgo del {pct(sup['PISO'])}."
             + (" Esta reserva es de antes del período en que la tesis evalúa el depósito." if r.particion == "validacion"
                else "") + "</div>")
        st.plotly_chart(V.fig_explicacion(*V.explicacion(fila, r.p_aj)), config=CONFIG, theme=None, key="exp_res")
        if r.is_canceled == 1 and r.dep_pct > 0:
            html(f"<div class='sub'>Se canceló: el depósito retenido habría sido <b>{eur(r.dep_eur)}</b>.</div>")


# ------------------------------------------------------------------------------------------------ página
sup = sup_actual()
encabezado(sup)
if ss.vista == "Calendario":
    pantalla_calendario(sup)
else:
    pantalla_reservas(sup)
