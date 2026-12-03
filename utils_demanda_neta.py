# -*- coding: utf-8 -*-
"""Demanda neta por noche (modulo 4), para el modulo 5.

Lee data_processed/demanda_neta.parquet: una fila por hotel x noche x H (validacion y test) con
la ocupacion neta esperada (mu) y su rango P10 / P50 / P90, calculados en forma directa:
mu = suma de (1 - q) sobre la cartera viva + pickup neto esperado, y sigma combina la varianza
de las cancelaciones (suma de q(1-q), supuesto de independencia) con la banda del pickup.
"""
import pandas as pd
from utils_noches import horizonte_modelo   # misma regla de horizonte que 3.6

COLS_DEMANDA_NETA = ["mu", "sigma", "p10", "p50", "p90", "G_esperado", "C",
                     "cartera_viva", "ya_en_casa", "H"]


def demanda_neta(dn, hotel, noche, antelacion):
    """Ocupacion neta prevista para `noche` decidiendo `antelacion` dias antes.
    Usa H = horizonte_modelo(antelacion, H_GRID) y devuelve mu, sigma, p10, p50, p90,
    G_esperado, C, cartera_viva, ya_en_casa y H."""
    grilla = sorted(dn["H"].unique())                # la H_GRID con que se armo el entregable
    H = horizonte_modelo(max(int(antelacion), 1), grilla)
    noche = pd.Timestamp(noche)
    m = (dn["hotel"] == hotel) & (dn["noche"] == noche) & (dn["H"] == H)
    if not m.any():
        raise KeyError(f"sin demanda neta para {hotel} el {noche:%Y-%m-%d} (fuera de valid/test)")
    return dn.loc[m, COLS_DEMANDA_NETA].iloc[0]
