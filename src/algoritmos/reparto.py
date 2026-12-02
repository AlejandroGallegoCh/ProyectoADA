"""Reparto uniforme y UCB1 de consultas entre configuraciones."""

from itertools import product
from math import isfinite
from time import perf_counter

import numpy as np

from ..simulador import Catalogo, Oraculo
from .backtracking import Resultado, _validar_entrada


def _preparar(
    catalogo: Catalogo, ids_instancias: list[int], presupuesto: int
) -> list[tuple[int, ...]]:
    """Valida las entradas y enumera los brazos en orden lexicográfico."""
    _validar_entrada(catalogo, ids_instancias, 0.0)
    if len(set(ids_instancias)) != len(ids_instancias):
        raise ValueError("Los identificadores de instancia deben ser distintos.")
    if not isinstance(presupuesto, int) or isinstance(presupuesto, bool):
        raise ValueError("El presupuesto debe ser un entero.")
    configuraciones = list(product(*(range(k) for k in catalogo.k)))
    if presupuesto < len(configuraciones):
        raise ValueError("B < |C|: el presupuesto no alcanza para todas las configuraciones.")
    return configuraciones


def reparto_uniforme(
    oraculo: Oraculo,
    catalogo: Catalogo,
    ids_instancias: list[int],
    presupuesto: int,
    semilla: int = 0,
) -> Resultado:
    """Evalúa cada configuración con la misma cantidad de instancias distintas."""
    configuraciones = _preparar(catalogo, ids_instancias, presupuesto)
    m = presupuesto // len(configuraciones)
    if m > len(ids_instancias):
        raise ValueError("No hay suficientes instancias distintas para el reparto uniforme.")
    inicio = perf_counter()
    consultas_iniciales = oraculo.consultas
    rng = np.random.default_rng(semilla)
    mejor_precision = -1.0
    mejor_indices = configuraciones[0]
    estimaciones_cero = 0

    for indices in configuraciones:
        posiciones = rng.choice(len(ids_instancias), size=m, replace=False)
        muestra = [ids_instancias[int(posicion)] for posicion in posiciones]
        precision = oraculo.evaluar((indices, 0.0), muestra)
        estimaciones_cero += int(precision == 0.0)
        if precision > mejor_precision:
            mejor_precision = precision
            mejor_indices = indices

    return Resultado(
        (mejor_indices, 0.0), mejor_precision, oraculo.consultas - consultas_iniciales,
        [], [], len(configuraciones), perf_counter() - inicio,
        {"m": m, "configuraciones_cero": estimaciones_cero},
    )


def reparto_ucb1(
    oraculo: Oraculo,
    catalogo: Catalogo,
    ids_instancias: list[int],
    presupuesto: int,
    semilla: int = 0,
    c: float = 2.0,
) -> Resultado:
    """Reparte consultas con UCB1 y muestras sin reemplazo por brazo.

    Cada brazo agotado tiene bono cero y deja de ser elegible para nuevas
    tiradas. La ejecución termina al consumir B consultas nuevas o al agotar
    todos los pares; una respuesta previamente cacheada no consume presupuesto.
    """
    configuraciones = _preparar(catalogo, ids_instancias, presupuesto)
    if not isfinite(c) or c < 0:
        raise ValueError("c debe ser finito y no negativo.")
    inicio = perf_counter()
    consultas_iniciales = oraculo.consultas
    rng = np.random.default_rng(semilla)
    cantidad = len(configuraciones)
    n = len(ids_instancias)
    ordenes = np.stack([rng.permutation(n) for _ in configuraciones])
    tiradas = np.zeros(cantidad, dtype=np.int64)
    sumas = np.zeros(cantidad, dtype=np.float64)
    medias = np.zeros(cantidad, dtype=np.float64)
    total_tiradas = 0
    calculos_ucb = 0

    def tirar(brazo: int) -> None:
        nonlocal total_tiradas
        posicion = int(ordenes[brazo, tiradas[brazo]])
        acierto = oraculo.evaluar((configuraciones[brazo], 0.0), [ids_instancias[posicion]])
        tiradas[brazo] += 1
        sumas[brazo] += acierto
        medias[brazo] = sumas[brazo] / tiradas[brazo]
        total_tiradas += 1

    for brazo in range(cantidad):
        tirar(brazo)
    while oraculo.consultas - consultas_iniciales < presupuesto:
        disponibles = tiradas < n
        if not np.any(disponibles):
            break
        bonos = np.sqrt(c * np.log(total_tiradas) / tiradas)
        bonos[~disponibles] = 0.0
        puntuaciones = medias + bonos
        puntuaciones[~disponibles] = -np.inf
        calculos_ucb += cantidad
        tirar(int(np.argmax(puntuaciones)))

    candidatos = np.flatnonzero(medias == medias.max())
    mejor = int(candidatos[np.argmax(tiradas[candidatos])])
    return Resultado(
        (configuraciones[mejor], 0.0), float(medias[mejor]),
        oraculo.consultas - consultas_iniciales, [], [], total_tiradas,
        perf_counter() - inicio,
        {
            "tiradas_por_brazo": tiradas.tolist(),
            "brazos_mas_de_10": int(np.count_nonzero(tiradas > 10)),
            "operaciones_ucb": total_tiradas + calculos_ucb,
        },
    )
