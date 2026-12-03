# -*- coding: utf-8 -*-
"""Arma demo/datos/ a partir de data_processed/ y copia los utils de la raíz de la tesis.

Se corre una vez, y cada vez que cambie data_processed/, con el Python de la tesis (el que tiene xgboost,
scikit-learn, shap y joblib; el entorno de la demo no los necesita):

    python demo/preparar_demo.py

Qué hace:
1. Copia los utils sin modificar (y verifica con un hash que son idénticos) y los entregables que lee la app.
2. Calcula el ADR por hotel y mes con utils_decisiones.adr_por_mes (igual que la celda 6.1).
3. Precalcula, para que la app no tenga que cargar ningún modelo:
   - el riesgo AL RESERVAR de cada reserva que aparece en alguna noche del test (el que usa el depósito), con el
     modelo final de cada hotel, y su explicación por variable (SHAP);
   - el riesgo HOY (probabilidad residual) de cada reserva viva de cada noche del test, a 7 y a 30 días, con
     utils_residual.q_residual (el que usan la demanda neta, la sobreventa y la estadía mínima), y su explicación.
   Controla que reproducen exactamente los entregables: el riesgo al reservar = cancel_pred_test / valid y
   p_ajustada de decisiones_deposito; la suma del riesgo hoy de cada noche = cancel_esperadas de demanda_neta.
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEMO = Path(__file__).resolve().parent
RAIZ = DEMO.parent
ORIGEN = RAIZ / "data_processed"
DATOS = DEMO / "datos"
sys.path.insert(0, str(RAIZ))          # utils originales (y utils_ensamble, para leer los modelos residuales)

UTILS = ["utils_decisiones.py", "utils_demanda_neta.py", "utils_noches.py", "utils_residual.py", "utils_lotes.py"]
COPIAS = ["demanda_neta.parquet", "decisiones_sobreventa.parquet", "decisiones_deposito.parquet",
          "decisiones_minlos.parquet", "bootstrap_decisiones.csv", "supuestos.json", "capacidad.json",
          "f_larga.json", "cortes_temporales.json"]
HOTEL_CORTO = {"City Hotel": "City", "Resort Hotel": "Resort"}
H_DEMO = (7, 30)                       # antelaciones de la sobreventa (las de la tesis)
TOP = 6                                # variables que se guardan por reserva en cada explicación
COLS_RESERVA = ["id_reserva", "hotel", "arrival_date", "booking_date", "lead_time", "total_nights", "total_guests",
                "market_segment", "distribution_channel", "customer_type", "agent", "total_of_special_requests",
                "adr_capped", "total_value", "is_canceled", "reservation_status_date"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def copiar():
    for u in UTILS:
        shutil.copyfile(RAIZ / u, DEMO / u)
        assert sha256(RAIZ / u) == sha256(DEMO / u), f"{u}: la copia no es idéntica al original"
    DATOS.mkdir(exist_ok=True)
    for f in COPIAS:
        shutil.copyfile(ORIGEN / f, DATOS / f)
    logo = RAIZ / "presentacion" / "recursos" / "logo.png"
    if logo.exists():
        shutil.copyfile(logo, DEMO / "logo.png")
    print(f"Copiados: {len(UTILS)} utils (idénticos a los de la raíz), {len(COPIAS)} entregables y el logo.")


def texto_valor(v):
    """El valor de una variable como texto, para mostrarlo junto a su aporte."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (float, np.floating)):
        return f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}"
    return str(v)


def explicar(pipes, X, cat):
    """Aporte de cada variable original al log-odds del modelo (SHAP), sumando las columnas de una misma variable
    categórica. Con varios modelos (promedio de 5) se promedian sus aportes. Devuelve (base, aportes, variables)."""
    import shap
    bases, aportes = [], []
    for p in pipes:
        pre, clf = p.named_steps["pre"], p.named_steps["clf"]
        Xt = pre.transform(X)
        nombres = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
        var = []
        for n in nombres:
            v = next((c for c in sorted(cat, key=len, reverse=True) if n.startswith(c + "_")), None)
            var.append(v if v else n)
        ex = shap.TreeExplainer(clf)
        sv = np.asarray(ex.shap_values(Xt))
        df = pd.DataFrame(sv, columns=var).T.groupby(level=0, sort=False).sum().T
        bases.append(float(np.ravel(ex.expected_value)[0]))
        aportes.append(df)
    variables = list(aportes[0].columns)
    return np.mean(bases), np.mean([a[variables].to_numpy() for a in aportes], axis=0), variables


def tabla_explicacion(ids, X, base, aportes, variables, logit_final, delta, extra):
    """Las TOP variables de mayor aporte (en valor absoluto) por fila, el resto, la base y el ajuste de nivel.
    base + Σ aportes guardados + resto + ajuste = log-odds del riesgo final, exacto."""
    orden = np.argsort(-np.abs(aportes), axis=1)[:, :TOP]
    filas = np.arange(len(ids))[:, None]
    sel = aportes[filas, orden]
    out = pd.DataFrame({"id_reserva": ids, **extra, "base": base, "ajuste": delta})
    for k in range(TOP):
        vk = np.array(variables)[orden[:, k]]
        out[f"var{k + 1}"] = vk
        out[f"valor{k + 1}"] = [texto_valor(X.iloc[i][v]) for i, v in enumerate(vk)]
        out[f"aporte{k + 1}"] = sel[:, k]
    out["resto"] = logit_final - delta - base - sel.sum(axis=1)
    return out


def main():
    t0 = time.time()
    copiar()
    import joblib
    from scipy.special import expit, logit
    import utils_ensamble  # noqa: F401  (los modelos residuales de City son PromedioModelos)
    from utils_decisiones import adr_por_mes
    from utils_lotes import (definir_lotes, indice_historial, agregar_historial, eventos_cancelacion,
                             frac_lote_cancelada, VARIABLES_LOTE, VARIABLES_HIST)
    from utils_noches import reservas_vivas_noche
    from utils_residual import q_residual, horizonte_modelo, origen_de, HORIZONTES, CAT_R

    # --- Reservas: id_reserva sobre el parquet leído tal cual, sin reordenar (regla del proyecto) ---
    df = pd.read_parquet(ORIGEN / "bookings_clean.parquet")
    df["booking_date"] = pd.to_datetime(df["booking_date"])
    df["id_reserva"] = np.arange(len(df))
    df["h"] = df.hotel.map(HOTEL_CORTO)

    cortes = json.loads((DATOS / "cortes_temporales.json").read_text(encoding="utf-8"))
    rango = pd.date_range(cortes["fecha_ini"], cortes["fecha_fin"], freq="D")
    adr = adr_por_mes(df, rango[cortes["I_VA"]])
    (DATOS / "adr_por_mes.json").write_text(
        json.dumps({h: {str(m): float(v) for m, v in d.items()} for h, d in adr.items()}, indent=2), encoding="utf-8")

    # Variables de lote e historial, como en 2.1.2, 2.1.3 y el módulo 4
    df["id_lote"], df["tam_lote"] = definir_lotes(df, restringir=True)
    base = df.copy()                                   # la que recibe q_residual (sin el historial al reservar)
    eventos, indice = eventos_cancelacion(base), indice_historial(base)
    dfr = df.copy()
    dfr["event_type"] = dfr["event_type"].replace("", "ninguno")
    agregar_historial(dfr, indice, dfr["booking_date"])  # historial con d = fecha de la reserva

    dn = pd.read_parquet(DATOS / "demanda_neta.parquet")
    test = dn[dn.particion == "test"]
    modelos = joblib.load(ORIGEN / "modelos_residual.joblib")
    print(f"Modelos residuales: {len(modelos)} | {time.time() - t0:.0f} s")

    # --- 1. Riesgo hoy: cada reserva viva de cada noche del test, a 7 y a 30 días ---
    partes, ids_cartera = [], set()
    for hotel in ("City", "Resort"):
        filas_x = {}                                   # (origen, H_res) -> lista de (X, meta)
        for N in sorted(test[test.hotel == hotel].noche.unique()):
            N = pd.Timestamp(N)
            for H in H_DEMO:
                t = N - pd.Timedelta(days=H)
                viv = reservas_vivas_noche(base, hotel, N, H)
                H_res = horizonte_modelo(H, HORIZONTES)
                q = q_residual(hotel, viv, t, N, H_res, modelos, rango, cortes["I_VA"], cortes["PASO"], base=base)
                ref = test[(test.hotel == hotel) & (test.noche == N) & (test.H == H)].iloc[0]
                assert len(viv) == ref.cartera_viva and abs(q.sum() - ref.cancel_esperadas) < 1e-9, (hotel, N, H)
                ids_cartera |= set(viv.id_reserva)
                # Las mismas variables que arma q_residual (se controla abajo que dan la misma probabilidad)
                a = viv.copy()
                a["h"] = (a["arrival_date"] - t).dt.days
                ya = a[a.h <= 0]
                if len(ya):
                    partes.append(pd.DataFrame({"id_reserva": ya.id_reserva.values, "hotel": hotel, "noche": N, "H": H,
                                                "q": 0.0, "ya_en_casa": True}))
                a = a[a.h > 0].copy()
                if not len(a):
                    continue
                a["dias_vivos"] = a["lead_time"] - a["h"]
                a["event_type"] = a["event_type"].replace("", "ninguno")
                a["frac_lote_cancelada"] = frac_lote_cancelada(a["id_lote"], a["tam_lote"], t, a["is_canceled"],
                                                               a["reservation_status_date"], eventos)
                agregar_historial(a, indice, t, sufijo="_t")
                a["q"] = q.loc[a.id_reserva.values].values
                o = origen_de(N, rango, cortes["I_VA"], cortes["PASO"])
                filas_x.setdefault((o, H_res), []).append(a.assign(noche=N, H=H))
        for (o, H_res), lista in filas_x.items():
            M = modelos[(hotel, o, H_res)]
            a = pd.concat(lista, ignore_index=True)
            cols = list(M["modelo"].feature_names_in_)
            X = a[cols]
            pipes = getattr(M["modelo"], "modelos", [M["modelo"]])
            p = M["modelo"].predict_proba(X)[:, 1]
            delta = float(M.get("delta") or 0.0)
            qf = expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) + delta) if delta else p
            assert np.allclose(qf, a.q.values, atol=1e-12), (hotel, o, H_res)
            b, ap, var = explicar(pipes, X, CAT_R)
            partes.append(tabla_explicacion(a.id_reserva.values, X.reset_index(drop=True), b, ap, var,
                                            logit(np.clip(a.q.values, 1e-9, 1 - 1e-9)), delta,
                                            {"hotel": hotel, "noche": a.noche.values, "H": a.H.values,
                                             "q": a.q.values, "ya_en_casa": False}))
        print(f"Riesgo hoy {hotel}: listo | {time.time() - t0:.0f} s")
    hoy = pd.concat(partes, ignore_index=True)
    hoy.to_parquet(DATOS / "riesgo_hoy.parquet", index=False)

    # --- 2. Riesgo al reservar de esas reservas (el del depósito) ---
    pred = pd.concat([pd.read_parquet(ORIGEN / "cancel_pred_test.parquet").assign(particion="test"),
                      pd.read_parquet(ORIGEN / "cancel_pred_valid.parquet").assign(particion="validacion")])
    dep = pd.read_parquet(DATOS / "decisiones_deposito.parquet")
    dep = dep[dep.perfil == "equilibrado"].set_index("id_reserva")
    partes = []
    for hotel, hf in (("City", "City Hotel"), ("Resort", "Resort Hotel")):
        m = joblib.load(ORIGEN / f"modelo_cancel_{hotel}.joblib")
        cols = list(m.feature_names_in_)
        ids = np.array(sorted(i for i in ids_cartera if df.hotel.iat[i] == hf))
        X = dfr.set_index("id_reserva").loc[ids, cols].reset_index(drop=True)
        p = m.predict_proba(X)[:, 1]
        pr = pred[pred.hotel == hf].set_index("id_reserva")
        dentro = np.isin(ids, pr.index)
        assert np.allclose(p[dentro], pr.loc[ids[dentro], "prob_cancel"].values, atol=1e-6)
        d = dep[dep.hotel == hotel]
        delta = float(np.unique(np.round(logit(d.p_ajustada.values) - logit(d.prob_cancel.values.astype(float)), 9))[0])
        p_aj = expit(logit(np.clip(p, 1e-9, 1 - 1e-9)) + delta)
        en_dep = np.isin(ids, d.index)
        assert np.allclose(p_aj[en_dep], d.loc[ids[en_dep], "p_ajustada"].values, atol=1e-6)
        b, ap, var = explicar([m], X, [c for c in cols if X[c].dtype == object])
        t = tabla_explicacion(ids, X, b, ap, var, logit(np.clip(p, 1e-9, 1 - 1e-9)) + delta, delta,
                              {"hotel": hotel, "p_modelo": p, "p_aj": p_aj})
        t["particion"] = np.where(en_dep, "test", np.where(dentro, "validacion", "entrenamiento"))
        partes.append(t)
        print(f"Riesgo al reservar {hotel}: {len(ids):,} reservas ({int(en_dep.sum()):,} del test del depósito, "
              f"{int((dentro & ~en_dep).sum()):,} de validación, {int((~dentro).sum()):,} de entrenamiento) | "
              f"ajuste de nivel {delta:+.4f}")
    al_reservar = pd.concat(partes, ignore_index=True)
    al_reservar.to_parquet(DATOS / "riesgo_reservar.parquet", index=False)

    r = df[df.id_reserva.isin(ids_cartera)][COLS_RESERVA].copy()
    r["hotel"] = r.hotel.map(HOTEL_CORTO)
    r["reservation_status_date"] = pd.to_datetime(r.reservation_status_date)
    r.to_parquet(DATOS / "reservas.parquet", index=False)

    total = sum(f.stat().st_size for f in DATOS.iterdir())
    print(f"\nListo en {time.time() - t0:.0f} s: datos/ tiene {len(list(DATOS.iterdir()))} archivos, {total / 1e6:.1f} MB.")


if __name__ == "__main__":
    main()
