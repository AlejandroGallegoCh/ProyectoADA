"""Búsqueda local por coordenadas, con o sin reinicios."""

from time import perf_counter
from typing import Protocol

import numpy as np

from ..simulador import Catalogo, Configuracion, Indices, Oraculo
from .backtracking import Resultado, _validar_entrada


class _OraculoCoordenadas(Protocol):
    """Interfaz mínima necesaria para el descenso."""

    @property
    def consultas(self) -> int: ...

    def evaluar(
        self, config: Configuracion, ids_instancias: list[int], semilla: int = 1
    ) -> float: ...


def descenso_coordenadas(
    oraculo: _OraculoCoordenadas,
    catalogo: Catalogo,
    ids_instancias: list[int],
    inicial: Indices | None = None,
    n0: int | None = None,
    max_pasadas: int = 50,
    temperatura: float = 0.0,
    semilla: int = 0,
) -> Resultado:
    """Optimiza cada coordenada con una muestra fija y cambios estrictos.

    La configuración inicial se evalúa dentro de la primera categoría,
    evitando una evaluación redundante antes de comenzar las pasadas.
    """
    _validar_entrada(catalogo, ids_instancias, temperatura)
    if n0 is not None and not 1 <= n0 <= len(ids_instancias):
        raise ValueError("n0 debe estar entre 1 y el número de instancias.")
    if max_pasadas < 1:
        raise ValueError("max_pasadas debe ser positivo.")
    if inicial is not None and (
        len(inicial) != len(catalogo.k)
        or any(
            not isinstance(indice, int) or isinstance(indice, bool) or not 0 <= indice < k
            for indice, k in zip(inicial, catalogo.k)
        )
    ):
        raise ValueError("La configuración inicial no es válida para el catálogo.")

    inicio = perf_counter()
    consultas_iniciales = oraculo.consultas
    rng = np.random.default_rng(semilla)
    actual = list(inicial) if inicial is not None else [
        int(rng.integers(k)) for k in catalogo.k
    ]
    if n0 is None:
        muestra = list(ids_instancias)
    else:
        muestra = [ids_instancias[int(i)] for i in rng.permutation(len(ids_instancias))[:n0]]

    inicio_pasada = perf_counter()
    precision = -1.0
    operaciones = 0
    operaciones_antes = 0
    historial: list[dict[str, object]] = []
    consultas_antes = consultas_iniciales

    for pasada in range(1, max_pasadas + 1):
        cambio = False

        for categoria, k in enumerate(catalogo.k):
            mejor_indice = actual[categoria]
            mejor_precision = precision

            opciones = list(range(k))

            if pasada == 1 and categoria == 0:
                opciones.remove(mejor_indice)
                opciones.insert(0, mejor_indice)

            for indice in opciones:
                candidato = actual.copy()
                candidato[categoria] = indice

                evaluacion = oraculo.evaluar(
                    (tuple(candidato), temperatura), muestra
                )

                operaciones += 1

                if evaluacion > mejor_precision:
                    mejor_indice = indice
                    mejor_precision = evaluacion

            if mejor_indice != actual[categoria]:
                actual[categoria] = mejor_indice
                cambio = True

            precision = mejor_precision
        historial.append({
            "pasada": pasada,
            "configuracion": (tuple(actual), temperatura),
            "precision": precision,
            "consultas": oraculo.consultas - consultas_antes,
            "operaciones": operaciones - operaciones_antes,
            "tiempo_s": perf_counter() - inicio_pasada,
        })
        consultas_antes = oraculo.consultas
        operaciones_antes = operaciones
        if not cambio:
            break
        inicio_pasada = perf_counter()

    return Resultado(
        (tuple(actual), temperatura), precision, oraculo.consultas - consultas_iniciales,
        [], [], operaciones, perf_counter() - inicio,
        {"pasadas": len(historial), "historial": historial},
    )


def con_reinicios(
    oraculo: Oraculo,
    catalogo: Catalogo,
    ids: list[int],
    num_reinicios: int,
    semilla: int,
) -> Resultado:
    """Ejecuta descensos desde puntos aleatorios y devuelve el mejor resultado.

    Las consultas, operaciones y tiempo abarcan todos los descensos. Comparten
    el oráculo y su caché. Los empates conservan el primer mejor resultado.
    """
    if num_reinicios < 1:
        raise ValueError("num_reinicios debe ser positivo.")
    inicio = perf_counter()
    consultas_iniciales = oraculo.consultas
    rng = np.random.default_rng(semilla)
    resultados = [
        descenso_coordenadas(
            oraculo, catalogo, ids, semilla=int(rng.integers(0, 2**63))
        )
        for _ in range(num_reinicios)
    ]
    mejor_reinicio = max(
        range(len(resultados)), key=lambda indice: resultados[indice].mejor_precision
    )
    mejor = resultados[mejor_reinicio]
    return Resultado(
        mejor.mejor_config, mejor.mejor_precision, oraculo.consultas - consultas_iniciales,
        [], [], sum(resultado.operaciones for resultado in resultados), perf_counter() - inicio,
        {
            "reinicios": num_reinicios,
            "mejor_reinicio": mejor_reinicio,
            "pasadas": mejor.metricas["pasadas"],
            "historial": mejor.metricas["historial"],
            "resultados": resultados,
        },
    )
