"""Selección progresiva de configuraciones mediante successive halving."""

from itertools import product
from math import prod
from time import perf_counter

import numpy as np

from ..simulador import Catalogo, Oraculo
from .backtracking import Resultado, _validar_entrada


def costo_teorico_sh(C: int, n0: int, n: int | None = None) -> tuple[int, int]:
    """Calcula consultas sin caché y con caché vacía y muestras anidadas.

    Si ``n`` se proporciona, limita el tamaño de cada muestra. Para una sola
    configuración se incluye una evaluación inicial para conocer su precisión.
    """
    if C < 1 or n0 < 1 or (n is not None and n < 1):
        raise ValueError("C, n0 y, si se proporciona, n deben ser positivos.")
    candidatos = C
    muestra_anterior = 0
    ronda = 0
    sin_cache = 0
    con_cache = 0
    while True:
        muestra = n0 * 2**ronda
        if n is not None:
            muestra = min(muestra, n)
        sin_cache += candidatos * muestra
        con_cache += candidatos * (muestra - muestra_anterior)
        if candidatos == 1:
            break
        candidatos = (candidatos + 1) // 2
        if candidatos == 1:
            break
        muestra_anterior = muestra
        ronda += 1
    return sin_cache, con_cache


def successive_halving(
    oraculo: Oraculo,
    catalogo: Catalogo,
    ids_instancias: list[int],
    n0: int = 2,
    temperatura: float = 0.0,
    semilla: int = 0,
    tope_n: bool = True,
) -> Resultado:
    """Reduce candidatos a la mitad con muestras anidadas y desempate lexicográfico.

    Sin tope se exige que haya suficientes instancias para todas las rondas.
    La precisión devuelta corresponde a la muestra de la última ronda.
    """
    _validar_entrada(catalogo, ids_instancias, temperatura)
    if n0 < 1:
        raise ValueError("n0 debe ser positivo.")
    cantidad = prod(catalogo.k)
    rondas = max(1, (cantidad - 1).bit_length())
    if not tope_n and n0 * 2 ** (rondas - 1) > len(ids_instancias):
        raise ValueError("No hay suficientes instancias para las rondas sin tope.")

    inicio = perf_counter()
    consultas_iniciales = oraculo.consultas
    rng = np.random.default_rng(semilla)
    mezcla = [ids_instancias[int(i)] for i in rng.permutation(len(ids_instancias))]
    candidatos = list(product(*(range(k) for k in catalogo.k)))
    historial: list[dict[str, int]] = []
    operaciones = 0
    ronda = 0

    while True:
        n_r = n0 * 2**ronda
        if tope_n:
            n_r = min(n_r, len(mezcla))
        muestra = mezcla[:n_r]
        consultas_antes = oraculo.consultas
        puntuados = []
        for indices in candidatos:
            precision = oraculo.evaluar((indices, temperatura), muestra)
            operaciones += 1
            puntuados.append((indices, precision))
        puntuados.sort(key=lambda elemento: (-elemento[1], elemento[0]))
        seleccionados = max(1, (len(candidatos) + 1) // 2)
        historial.append({
            "r": ronda,
            "sobrevivientes": len(candidatos),
            "seleccionados": seleccionados,
            "n_r": n_r,
            "consultas_nuevas": oraculo.consultas - consultas_antes,
            "consultas_sin_cache": len(candidatos) * n_r,
        })
        if seleccionados == 1:
            mejor_indices, mejor_precision = puntuados[0]
            break
        candidatos = [indices for indices, _ in puntuados[:seleccionados]]
        ronda += 1

    return Resultado(
        (mejor_indices, temperatura), mejor_precision,
        oraculo.consultas - consultas_iniciales, [], [], operaciones,
        perf_counter() - inicio, {"rondas": historial},
    )
