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
    regla: int | None = None,
) -> Resultado:
    """Reduce candidatos a la mitad con muestras anidadas y desempate lexicográfico.

    Sin tope se exige que haya suficientes instancias para todas las rondas.
    La precisión devuelta corresponde a la muestra de la última ronda.
    """
    _validar_entrada(catalogo, ids_instancias, temperatura)
    if regla not in (None, 1, 2, 3):
        raise ValueError("Regla no válida.")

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


    def evaluar(indices, muestra):
        nonlocal operaciones
        operaciones += 1
        return oraculo.evaluar(
            (indices, temperatura), muestra
        )

    def eliminar(lista):
        ronda = 0

        while True:
            n_r = n0 * 2**ronda

            if tope_n:
                n_r = min(n_r, len(mezcla))

            muestra = mezcla[:n_r]
            consultas_antes = oraculo.consultas

            puntuados = [
                (indices, evaluar(indices, muestra))
                for indices in lista
            ]

            puntuados.sort(
                key=lambda x: (-x[1], x[0])
            )

            seleccionados = max(
                1, (len(lista) + 1) // 2
            )

            historial.append({
                "r": ronda,
                "sobrevivientes": len(lista),
                "seleccionados": seleccionados,
                "n_r": len(muestra),
                "consultas_nuevas":
                    oraculo.consultas - consultas_antes,
                "consultas_sin_cache":
                    len(lista) * len(muestra),
            })

            if seleccionados == 1:
                return puntuados[:2]

            lista = [
                indices
                for indices, _ in puntuados[:seleccionados]
            ]

            ronda += 1

    def comparar_completo(lista):
        puntuados = [
            (indices, evaluar(indices, ids_instancias))
            for indices in lista
        ]

        return min(
            puntuados,
            key=lambda x: (-x[1], x[0])
        )

    # Regla 3: dividir las configuraciones

    if regla == 3:
        mitad = (len(candidatos) + 1) // 2

        grupos = [
            candidatos[:mitad],
            candidatos[mitad:]
        ]

        ganadores = [
            eliminar(g)[0][0]
            for g in grupos if g
        ]

        mejor_indices, mejor_precision = (
            comparar_completo(ganadores)
        )

    else:
        finalistas = eliminar(candidatos)

        mejor_indices, mejor_precision = finalistas[0]

        # Regla 2: comparar los dos finalistas

        if regla == 2:
            mejor_indices, mejor_precision = (
                comparar_completo([
                    indices
                    for indices, _ in finalistas
                ])
            )

        # Regla 1: mejorar la configuración ganadora

        elif regla == 1:
            mejor_precision = evaluar(
                mejor_indices, ids_instancias
            )

            while True:
                anterior = mejor_indices

                for categoria, k in enumerate(catalogo.k):

                    for indice in range(k):

                        if indice == anterior[categoria]:
                            continue

                        candidato = list(anterior)
                        candidato[categoria] = indice
                        candidato = tuple(candidato)

                        precision = evaluar(
                            candidato, ids_instancias
                        )

                        if precision > mejor_precision:
                            mejor_indices = candidato
                            mejor_precision = precision

                if mejor_indices == anterior:
                    break

    return Resultado(
        (mejor_indices, temperatura), mejor_precision,
        oraculo.consultas - consultas_iniciales, [], [], operaciones,
        perf_counter() - inicio, {"rondas": historial},
    )
