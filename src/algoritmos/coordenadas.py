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
    regla: int | None = None,
) -> Resultado:
    """Optimiza cada coordenada con una muestra fija y cambios estrictos.

    La configuración inicial se evalúa dentro de la primera categoría,
    evitando una evaluación redundante antes de comenzar las pasadas.
    """
    _validar_entrada(catalogo, ids_instancias, temperatura)
    if regla not in (None, 1, 2, 3):
        raise ValueError("Regla no válida.")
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

    if regla is not None:

        operaciones = 0
        historial = []
        base = tuple(actual)

        def evaluar(config):
            nonlocal operaciones

            operaciones += 1

            return oraculo.evaluar(
                (config, temperatura),
                ids_instancias
            )

        def vecinos(config, categoria):

            for indice in range(catalogo.k[categoria]):

                candidato = list(config)
                candidato[categoria] = indice

                yield tuple(candidato)

        def buscar(categorias, mejora_extra=False):

            config = base
            precision = evaluar(config)

            for pasada in range(1, max_pasadas + 1):

                anterior = config

                for categoria in categorias:

                    for candidato in vecinos(config, categoria):

                        valor = evaluar(candidato)

                        if valor > precision:
                            config = candidato
                            precision = valor

                if mejora_extra:

                    origen = config

                    for categoria in range(len(catalogo.k)):

                        for candidato in vecinos(origen, categoria):

                            valor = evaluar(candidato)

                            if valor > precision:
                                config = candidato
                                precision = valor

                historial.append({
                    "pasada": pasada,
                    "configuracion": (config, temperatura),
                    "precision": precision
                })

                if config == anterior:
                    break

            return config, precision

        categorias = list(range(len(catalogo.k)))

        # Regla 1 mejoramiento después de la pasada

        if regla == 1:

            config, precision = buscar(
                categorias,
                mejora_extra=True
            )

        # Regla 2 seguir los dos mejores caminos

        elif regla == 2:

            caminos = [base]

            for pasada in range(1, max_pasadas + 1):

                anteriores = caminos.copy()

                for categoria in categorias:

                    candidatos = {
                        c
                        for camino in caminos
                        for c in vecinos(camino, categoria)
                    }

                    puntuados = [
                        (c, evaluar(c))
                        for c in candidatos
                    ]

                    puntuados.sort(
                        key=lambda x: (-x[1], x[0])
                    )

                    caminos = [
                        c for c, _ in puntuados[:2]
                    ]

                config, precision = puntuados[0]

                historial.append({
                    "pasada": pasada,
                    "configuracion": (config, temperatura),
                    "precision": precision,
                    "caminos": caminos.copy()
                })

                if caminos == anteriores:
                    break

        # Regla 3 dividir las categorías

        else:

            mitad = (len(categorias) + 1) // 2

            a = buscar(categorias[:mitad])
            b = buscar(categorias[mitad:])

            config, precision = max(
                (a, b),
                key=lambda x: x[1]
            )

        return Resultado(
            (config, temperatura),
            precision,
            oraculo.consultas - consultas_iniciales,
            [],
            [],
            operaciones,
            perf_counter() - inicio,
            {
                "regla": regla,
                "pasadas": len(historial),
                "historial": historial
            },
        )    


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
