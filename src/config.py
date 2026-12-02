"""Constantes y tamaño del espacio de búsqueda sintético."""

from math import prod
from typing import Iterable

CATEGORIAS = ["rol", "estrategia", "formato", "verificacion", "recordatorio"]
K_POR_DEFECTO = (4, 4, 4, 6, 10)
TEMPERATURAS = (0.0, 0.3, 0.7)
N_BUSQUEDA = 150
N_PRUEBA = 300
SEMILLA_GLOBAL = 2026


def tamano_espacio(k: Iterable[int], con_temperatura: bool = False) -> int:
    """Devuelve el producto de las cardinalidades, incluyendo temperaturas si se solicita."""
    return prod(k) * (len(TEMPERATURAS) if con_temperatura else 1)
