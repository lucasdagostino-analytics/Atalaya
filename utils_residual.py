import numpy as np
import pandas as pd
from scipy.special import logit, expit
from utils_lotes import (VARIABLES_LOTE, VARIABLES_HIST, eventos_cancelacion, frac_lote_cancelada,
                         indice_historial, agregar_historial)

CAT_R = ["meal", "market_segment", "distribution_channel", "customer_type",
         "reserved_room_type", "season", "event_type"]
NUM_R = ["lead_time", "adults", "children", "babies", "total_guests", "total_nights", "adr",
         "total_value", "previous_cancellations", "previous_bookings_not_canceled",
         "is_repeated_guest", "required_car_parking_spaces", "total_of_special_requests",
         "adr_outlier", "arrival_month_num", "arrival_dow", "arrival_week",
         "is_weekend_arrival", "is_family", "has_agent", "has_company", "is_holiday",
         "is_event", "is_special_date", "is_school_holiday", "event_scale_ord",
         "days_to_holiday", "days_from_holiday", "is_bridge", "is_long_weekend",
         "n_special", "h", "dias_vivos"]
HORIZONTES = (7, 30, 60, 90)


def horizonte_modelo(dias, horizontes=HORIZONTES):
    """Menor horizonte de `horizontes` que cubre una decision tomada `dias` antes de la noche.

    Sirve para cualquier grilla: HORIZONTES elige el modelo residual y H_GRID, el pronostico
    por noche (utils_noches). Falla con ValueError mas alla del mayor horizonte.
    """
    for H in sorted(horizontes):
        if H >= dias:
            return H
    raise ValueError(
        f"antelacion de {dias} dias: no hay modelo entrenado mas alla de {max(horizontes)}. "
        "Para decisiones mas tempranas ver el diseno de la estadia minima en CLAUDE.md.")


def origen_de(fecha, rango, I_VA, PASO):
    """Indice del origen de reentrenamiento cuyo bloque [o, o+PASO) contiene la fecha."""
    i = rango.get_loc(pd.Timestamp(fecha))
    # También noches anteriores a I_VA (validación anual); el bloque sigue siendo [o, o + PASO)
    return I_VA + ((i - I_VA) // PASO) * PASO


_EVENTOS = {}


def _eventos(base):
    """Cancelaciones por lote de `base` (se calculan una vez por tabla)."""
    clave = (id(base), len(base))
    if clave not in _EVENTOS:
        _EVENTOS.clear()
        _EVENTOS[clave] = eventos_cancelacion(base)
    return _EVENTOS[clave]


_HIST = {}


def _historial(base):
    """Índice del historial de agencia y empresa de `base` (se calcula una vez por tabla)."""
    clave = (id(base), len(base))
    if clave not in _HIST:
        _HIST.clear()
        _HIST[clave] = indice_historial(base)
    return _HIST[clave]


def q_residual(hotel, reservas, fecha_decision, noche, H, modelos, rango, I_VA, PASO, base=None):
    """Probabilidad de que cada reserva viva se cancele despues de `fecha_decision`.

    hotel          : "City" o "Resort".
    reservas       : filas del parquet limpio (con id_reserva) vivas en fecha_decision.
    fecha_decision : momento en que se decide (N - antelacion).
    noche          : la noche N sobre la que se decide; fija el origen del modelo.
    H              : horizonte entrenado a usar, normalmente horizonte_modelo(antelacion).
    modelos        : dict {(hotel, origen, H): {"modelo", "delta",
                     "corte_llegada", "metodo"}}.

    base           : parquet limpio completo con id_reserva, id_lote y tam_lote (utils_lotes.definir_lotes).
                     Solo hace falta si el modelo usa variables de lote o historial: con ella se calcula
                     frac_lote_cancelada en fecha_decision, solo con cancelaciones ya ocurridas, y
                     el historial de la agencia y la empresa, solo con lotes llegados antes de fecha_decision.
    Con una antelación por reserva el modelo es un promedio de 5 (utils_ensamble.PromedioModelos).

    Si la llegada ya ocurrio (antelacion <= 0) la reserva no puede cancelarse: q = 0.
    Devuelve una Serie de probabilidades indexada por id_reserva.
    """
    fecha_decision = pd.Timestamp(fecha_decision)
    o = origen_de(noche, rango, I_VA, PASO)
    if (hotel, o, H) not in modelos:
        raise KeyError(f"no hay modelo residual para ({hotel}, origen {rango[o]:%Y-%m-%d}, H={H})")
    M = modelos[(hotel, o, H)]

    # El modelo solo puede estar entrenado con llegadas ya resueltas al momento de decidir...
    assert M["corte_llegada"] <= fecha_decision, (
        f"el modelo ({hotel}, {o}, H={H}) se entreno con llegadas hasta "
        f"{M['corte_llegada']:%Y-%m-%d}, posterior a la decision del {fecha_decision:%Y-%m-%d}")
    # ...y el horizonte elegido tiene que cubrir la antelacion real.
    antelacion = (pd.Timestamp(noche) - fecha_decision).days
    assert H >= antelacion, (f"H={H} no cubre una antelacion de {antelacion} dias; "
                             f"usar horizonte_modelo({antelacion})")

    r = reservas.copy()
    r["h"] = (r["arrival_date"] - fecha_decision).dt.days
    q = pd.Series(0.0, index=r["id_reserva"].values)
    activas = r["h"] > 0
    if not activas.any():
        return q

    a = r.loc[activas].copy()
    a["dias_vivos"] = a["lead_time"] - a["h"]
    a["event_type"] = a["event_type"].replace("", "ninguno")

    cols = list(getattr(M["modelo"], "feature_names_in_", CAT_R + NUM_R))
    if any(c in cols for c in VARIABLES_LOTE):
        if base is None or "id_lote" not in base:
            raise ValueError("el modelo usa variables de lote: pasar base= con id_lote y tam_lote")
        b = base.set_index("id_reserva")
        a["id_lote"] = b.loc[a["id_reserva"].values, "id_lote"].values
        a["tam_lote"] = b.loc[a["id_reserva"].values, "tam_lote"].values
        a["frac_lote_cancelada"] = frac_lote_cancelada(
            a["id_lote"], a["tam_lote"], fecha_decision, a["is_canceled"], a["reservation_status_date"],
            _eventos(base))
    if any(c.endswith("_t") and c[:-2] in VARIABLES_HIST for c in cols):
        if base is None or "id_lote" not in base:
            raise ValueError("el modelo usa el historial de agencia y empresa: pasar base= con id_lote")
        agregar_historial(a, _historial(base), fecha_decision, sufijo="_t")
    p = M["modelo"].predict_proba(a[cols])[:, 1]
    if M.get("delta"):
        p = expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) + M["delta"])
    q.loc[a["id_reserva"].values] = p
    return q
