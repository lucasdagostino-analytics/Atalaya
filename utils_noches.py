# -*- coding: utf-8 -*-
"""Vista por noche, para los modulos 4 y 5.

La capacidad se consume por noche: una reserva ocupa una habitacion en cada noche N con
arrival_date <= N < arrival_date + total_nights. Para decidir sobre N con d dias de antelacion
se usa H = horizonte_modelo(d, H_GRID), y la cartera y el pronostico se miden en el MISMO
momento, N - H. Mezclar la cartera de hoy con un pronostico hecho antes contaria dos veces las
reservas que entraron en el medio.

Las reservas son las filas del parquet limpio con
id_reserva = np.arange(len(df)) sobre el parquet sin reordenar (misma regla que los modulos 2 y 3).
"""
import pandas as pd
from utils_residual import horizonte_modelo   # misma regla para HORIZONTES y para H_GRID

HOTEL_NOMBRE = {"City": "City Hotel", "Resort": "Resort Hotel"}
COLS_PRONOSTICO = ["cartera_viva", "ya_en_casa", "pickup_neto_esp", "pickup_bruto_esp",
                   "banda80_lo", "banda80_hi", "banda90_lo", "banda90_hi",
                   "bruto_banda80_lo", "bruto_banda80_hi", "bruto_banda90_lo", "bruto_banda90_hi"]


def reservas_vivas_noche(reservas, hotel, noche, H):
    """Filas del parquet limpio (con id_reserva) vivas en noche - H cuya estadia cubre `noche`.

    Viva en t = noche - H: reservada hasta t y sin una cancelacion registrada hasta t.
    Es exactamente la cartera_viva del panel por noche (seccion 3.6).
    """
    assert "id_reserva" in reservas, "falta id_reserva: crearlo con np.arange(len(df))"
    noche = pd.Timestamp(noche)
    t = noche - pd.Timedelta(days=H)
    r = reservas[reservas["hotel"] == HOTEL_NOMBRE.get(hotel, hotel)]
    fin = r["arrival_date"] + pd.to_timedelta(r["total_nights"], unit="D")
    cubre = (r["arrival_date"] <= noche) & (noche < fin)
    hecha = r["booking_date"] <= t
    muerta = (r["is_canceled"] == 1) & (pd.to_datetime(r["reservation_status_date"]) <= t)
    return r[cubre & hecha & ~muerta]


def pronostico_noche(pred_noches, hotel, noche, H):
    """pickup_neto y pickup_bruto esperados para `noche` a horizonte H, con su banda 80% y 90%.

    pred_noches: data_processed/noches_pred.parquet. Las columnas banda80/90_lo/hi son del
    pickup neto; bruto_banda80/90_lo/hi, del pickup bruto. Devuelve una Serie.
    """
    noche = pd.Timestamp(noche)
    m = ((pred_noches["hotel"] == hotel) & (pred_noches["noche"] == noche)
         & (pred_noches["H"] == H))
    if not m.any():
        grilla = sorted(pred_noches["H"].unique())
        if H not in grilla:
            raise KeyError(f"H={H} no esta en la grilla {grilla}; usar "
                           f"horizonte_modelo(antelacion, {grilla})")
        raise KeyError(f"sin pronostico para {hotel} el {noche:%Y-%m-%d} (fuera de valid/test)")
    return pred_noches.loc[m, COLS_PRONOSTICO].iloc[0]
