"""Búsqueda exhaustiva y backtracking con cotas del oráculo."""

from dataclasses import dataclass, field
from itertools import product
from math import isfinite, prod
from time import perf_counter

from ..simulador import Catalogo, Configuracion, Oraculo


@dataclass
class Resultado:
    """Resultado y métricas de una búsqueda.

    Los nodos se cuentan por categoría, incluida la hoja o rama podada. Las
    operaciones de backtracking cuentan asignaciones de opciones en los bucles,
    llamadas al oráculo y comparaciones de poda, no las operaciones internas
    del oráculo. Las heurísticas cuentan únicamente llamadas al oráculo y
    registran sus métricas específicas en ``metricas``.
    """

    mejor_config: Configuracion
    mejor_precision: float
    consultas: int
    nodos_visitados_por_nivel: list[int]
    nodos_podados_por_nivel: list[int]
    operaciones: int
    tiempo_s: float
    metricas: dict[str, object] = field(default_factory=dict)


def _validar_entrada(catalogo: Catalogo, ids_instancias: list[int], temperatura: float) -> None:
    """Rechaza búsquedas vacías y temperaturas fuera del dominio del simulador."""
    if not catalogo.k or any(k <= 0 for k in catalogo.k):
        raise ValueError("El catálogo debe tener categorías con opciones.")
    if not ids_instancias:
        raise ValueError("Se necesita al menos una instancia.")
    if not isfinite(temperatura) or not 0 <= temperatura <= 1:
        raise ValueError("La temperatura debe estar entre 0 y 1.")


def fuerza_bruta(
    oraculo: Oraculo,
    catalogo: Catalogo,
    ids_instancias: list[int],
    temperatura: float = 0.0,
) -> Resultado:
    """Evalúa todas las configuraciones y cuenta cada prefijo distinto una vez."""
    _validar_entrada(catalogo, ids_instancias, temperatura)
    inicio = perf_counter()
    consultas_iniciales = oraculo.consultas
    visitados = [0] * len(catalogo.k)
    podados = [0] * len(catalogo.k)
    mejor_config: Configuracion | None = None
    mejor_precision = -1.0
    operaciones = 0
    anterior: tuple[int, ...] | None = None

    for indices in product(*(range(k) for k in catalogo.k)):
        operaciones += 1  # Asignación de la configuración del bucle.
        for nivel in range(len(catalogo.k)):
            if anterior is None or indices[:nivel + 1] != anterior[:nivel + 1]:
                visitados[nivel] += 1
        anterior = indices
        configuracion = (indices, temperatura)
        precision = oraculo.evaluar(configuracion, ids_instancias)
        operaciones += 1
        if precision > mejor_precision:
            mejor_config = configuracion
            mejor_precision = precision

    if mejor_config is None:
        raise ValueError("El catálogo no contiene configuraciones.")
    return Resultado(
        mejor_config, mejor_precision, oraculo.consultas - consultas_iniciales,
        visitados, podados, operaciones, perf_counter() - inicio,
    )


def backtracking(
    oraculo: Oraculo,
    catalogo: Catalogo,
    ids_instancias: list[int],
    temperatura: float = 0.0,
    usar_poda: bool = True,
    ordenar_por_cota: bool = True,
) -> Resultado:
    """Busca por niveles; la poda solo es admisible a temperatura cero."""
    _validar_entrada(catalogo, ids_instancias, temperatura)
    if usar_poda and temperatura != 0:
        raise ValueError("La poda solo es admisible a temperatura 0.")

    inicio = perf_counter()
    consultas_iniciales = oraculo.consultas
    niveles = len(catalogo.k)
    parcial: list[int | None] = [None] * niveles
    visitados = [0] * niveles
    podados = [0] * niveles
    mejor_config: Configuracion | None = None
    mejor_precision = -1.0
    operaciones = 0
    cotas_calculadas = 0
    instancias_cota_evaluadas = 0

    def recorrer(nivel: int) -> None:
        nonlocal mejor_config, mejor_precision, operaciones
        nonlocal cotas_calculadas, instancias_cota_evaluadas

        if nivel == niveles - 1:
            for indice in range(catalogo.k[nivel]):
                parcial[nivel] = indice
                operaciones += 1
                visitados[nivel] += 1
                indices = tuple(valor for valor in parcial if valor is not None)
                configuracion = (indices, temperatura)
                precision = oraculo.evaluar(configuracion, ids_instancias)
                operaciones += 1
                if precision > mejor_precision:
                    mejor_config = configuracion
                    mejor_precision = precision
            parcial[nivel] = None
            return

        hijos: list[tuple[int, float | None]] = []

        for indice in range(catalogo.k[nivel]):
            parcial[nivel] = indice
            operaciones += 1
            visitados[nivel] += 1

            cota = None

            if usar_poda:
                cota = oraculo.cota_superior(tuple(parcial), ids_instancias)

                cotas_calculadas += 1
                instancias_cota_evaluadas += len(ids_instancias)
                operaciones += 1

            hijos.append((indice, cota))

        if usar_poda and ordenar_por_cota:
            hijos.sort(key=lambda hijo: hijo[1], reverse=True)

        for indice, cota in hijos:
            if usar_poda and cota is not None:
                operaciones += 1

                if cota <= mejor_precision:
                    podados[nivel] += 1
                    continue

            parcial[nivel] = indice
            operaciones += 1
            recorrer(nivel + 1)
        parcial[nivel] = None

    recorrer(0)
    if mejor_config is None:
        raise ValueError("El catálogo no contiene configuraciones.")
    return Resultado(
    mejor_config,
    mejor_precision,
    oraculo.consultas - consultas_iniciales,
    visitados,
    podados,
    operaciones,
    perf_counter() - inicio,
    {
        "cotas_calculadas": cotas_calculadas,
        "instancias_cota_evaluadas": instancias_cota_evaluadas,
    },
    )


def peor_caso_teorico(k: tuple[int, ...], n: int) -> int:
    """Cuenta consultas de configuraciones completas sin poda ni caché."""
    if n < 0 or any(tamano < 0 for tamano in k):
        raise ValueError("Las cardinalidades y n deben ser no negativos.")

    return n * prod(k)


def cotas_peor_caso_teorico(k: tuple[int, ...], n: int) -> int:
    """Cuenta instancias procesadas al calcular todas las cotas internas."""
    if n < 0 or any(tamano < 0 for tamano in k):
        raise ValueError("Las cardinalidades y n deben ser no negativos.")

    return n * sum(
        prod(k[:profundidad])
        for profundidad in range(1, len(k))
    )
