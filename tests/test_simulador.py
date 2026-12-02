"""Pruebas del catálogo, el oráculo y la búsqueda de referencia."""

from itertools import combinations, product

import numpy as np
import pytest

from src.config import CATEGORIAS, K_POR_DEFECTO, tamano_espacio
from src.simulador import (
    Catalogo,
    Instancia,
    Opcion,
    Oraculo,
    PresupuestoAgotado,
    generar_catalogo,
    generar_instancias,
    optimo_real,
    precision_real,
)


def test_generacion_reproducible_y_restricciones() -> None:
    """Comprueba la generación, incluidas las interacciones no limpias."""
    catalogo = generar_catalogo(semilla=42)
    assert catalogo == generar_catalogo(semilla=42)
    assert generar_instancias(100, semilla=42) == generar_instancias(100, semilla=42)
    assert catalogo != generar_catalogo(semilla=43)
    assert len(catalogo.conflictos) == len(catalogo.sinergias) == 8
    for categoria, opciones, tamano in zip(CATEGORIAS, catalogo.opciones, catalogo.k):
        assert len(opciones) == tamano
        assert sum(opcion.limpia for opcion in opciones) == 1
        for indice, opcion in enumerate(opciones):
            assert (opcion.categoria, opcion.indice) == (categoria, indice)
            if opcion.limpia:
                assert opcion.rompe == 0
            else:
                assert 1 <= opcion.rompe.bit_count() <= 3
            assert (1 if opcion.limpia else 0) <= opcion.apoya.bit_count() <= 2
    assert sum(
        not catalogo.opciones[a][ia].limpia and not catalogo.opciones[b][ib].limpia
        for a, ia, b, ib in catalogo.sinergias
    ) >= 3
    for a, ia, b, ib in (*catalogo.conflictos, *catalogo.sinergias):
        assert a < b and ia < catalogo.k[a] and ib < catalogo.k[b]
    for instancia in generar_instancias(100, semilla=42):
        assert 1 <= instancia.reglas.bit_count() <= 5
        assert instancia.dificiles & ~instancia.reglas == 0


def test_distribucion_de_instancias() -> None:
    """Comprueba las proporciones de reglas y el límite de dificultad."""
    instancias = generar_instancias(10000, semilla=21)
    proporciones = [
        sum(instancia.reglas.bit_count() == cantidad for instancia in instancias) / len(instancias)
        for cantidad in range(1, 6)
    ]
    assert proporciones == pytest.approx([0.15, 0.35, 0.30, 0.15, 0.05], abs=0.015)
    assert all(instancia.dificiles == 0 for instancia in generar_instancias(50, prob_dificil=0))
    assert all(
        instancia.dificiles == instancia.reglas
        for instancia in generar_instancias(50, prob_dificil=1)
    )


def test_zonas_con_seis_familias() -> None:
    """Las roturas caben en zonas vecinas con el solapamiento exigido."""
    catalogo = generar_catalogo(num_familias=6, semilla=7)
    posibles = []
    for opciones in catalogo.opciones:
        rotas = 0
        for opcion in opciones:
            rotas |= opcion.rompe
        posibles.append([
            sum(1 << familia for familia in zona)
            for cantidad in (4, 5)
            for zona in combinations(range(6), cantidad)
            if rotas & ~sum(1 << familia for familia in zona) == 0
        ])
    alcanzables = posibles[0]
    for zonas in posibles[1:]:
        alcanzables = [
            zona for zona in zonas
            if any((zona & anterior).bit_count() in (1, 2) for anterior in alcanzables)
        ]
    assert alcanzables


def test_cache_presupuesto_historial_y_reinicio() -> None:
    """Las consultas repetidas no cuestan y las llamadas fallidas son atómicas."""
    catalogo = generar_catalogo(semilla=1)
    instancias = generar_instancias(4, semilla=2)
    oraculo = Oraculo(catalogo, instancias, presupuesto=3)
    config = ((0, 0, 0, 0, 0), 0.0)

    detalle = oraculo.evaluar_detalle(config, [0, 1, 0])
    assert oraculo.consultas == 2

    assert oraculo.evaluar(config, [1, 0]) == float(detalle[:2].mean())
    assert oraculo.consultas == 2

    assert oraculo.cota_superior(config[0], [0, 1]) == float(detalle[:2].mean())
    assert oraculo.consultas == 2

    with pytest.raises(PresupuestoAgotado):
        oraculo.evaluar(config, [2, 3])

    assert oraculo.consultas == 2
    assert len(oraculo.historial) == 2

    oraculo.evaluar(config, [2])

    with pytest.raises(PresupuestoAgotado):
        oraculo.evaluar(config, [0], semilla=2)

    oraculo.reiniciar_contador()
    assert oraculo.consultas == 0 and not oraculo.historial

    oraculo.evaluar(config, [0, 1, 2])
    assert oraculo.consultas == 0

    oraculo.cota_superior((None, 0, 0, 0, 0), [0, 1])
    assert oraculo.consultas == 0

    oraculo.cota_superior((None, 0, 0, 0, 0), [0, 1])
    assert oraculo.consultas == 0

def test_cota_no_consume_presupuesto_ni_consultas() -> None:
    """Las cotas son cálculos internos y no deben consumir presupuesto."""
    catalogo = generar_catalogo(semilla=31)
    instancias = generar_instancias(3, semilla=32)
    ids = [instancia.id for instancia in instancias]

    oraculo = Oraculo(catalogo, instancias, presupuesto=0)

    cota = oraculo.cota_superior((None, 0, 0, 0, 0), ids)

    assert 0.0 <= cota <= 1.0
    assert oraculo.consultas == 0
    assert not oraculo.historial

    oraculo_sin_limite = Oraculo(catalogo, instancias)
    configuracion = ((0, 0, 0, 0, 0), 0.0)

    oraculo_sin_limite.cota_superior(configuracion[0], ids)
    assert oraculo_sin_limite.consultas == 0

    oraculo_sin_limite.evaluar(configuracion, ids)
    assert oraculo_sin_limite.consultas == len(ids)

def test_reglas_y_aleatoriedad() -> None:
    """Comprueba roturas, apoyos, interacciones y muestreo reproducible."""
    opciones = [
        [Opcion("a", 0, 0, 0, True), Opcion("a", 1, 1, 0, False)],
        [Opcion("b", 0, 0, 0, True), Opcion("b", 1, 0, 2, False)],
    ]
    catalogo = Catalogo(opciones, {(0, 1, 1, 1): 4}, {(0, 0, 1, 1): 1}, (2, 2))
    instancias = [Instancia(0, 1, 1), Instancia(1, 2, 2), Instancia(2, 4, 0)]
    oraculo = Oraculo(catalogo, instancias)
    assert oraculo.evaluar_detalle(((0, 1), 0.0), [0, 1, 2]).tolist() == [1, 1, 1]
    assert oraculo.evaluar_detalle(((1, 1), 0.0), [0, 1, 2]).tolist() == [0, 1, 0]
    assert oraculo.evaluar_detalle(((0, 0), 0.0), [0, 1, 2]).tolist() == [0, 0, 1]

    config = ((0, 0), 0.7)
    assert precision_real(catalogo, instancias[:1], config) == pytest.approx(0.35 * 0.895)
    otro = Oraculo(catalogo, instancias)
    for semilla in range(50):
        rng = np.random.default_rng(hash((config, 0, semilla)) % (1 << 64))
        esperado = int(rng.random() < 0.35 and rng.random() >= 0.105)
        assert oraculo.evaluar_detalle(config, [0], semilla).tolist() == [esperado]
        assert otro.evaluar_detalle(config, [0], semilla).tolist() == [esperado]
    varias = [Instancia(9, 3, 3)]
    assert precision_real(catalogo, varias, config) == pytest.approx(0.35**2 * 0.895)
    oraculo_varias = Oraculo(catalogo, varias)
    for semilla in range(50):
        rng = np.random.default_rng(hash((config, 9, semilla)) % (1 << 64))
        pasan = np.all(rng.random(2) < 0.35)
        esperado = int(pasan and rng.random() >= 0.105)
        assert oraculo_varias.evaluar(config, [9], semilla) == esperado


def test_cota_admisible_en_500_parciales() -> None:
    """Compara cada cota con todas sus completaciones a temperatura cero."""
    catalogo = generar_catalogo(k=(2, 2, 2, 2, 2), semilla=11)
    instancias = generar_instancias(15, semilla=12)
    oraculo = Oraculo(catalogo, instancias)
    ids = [instancia.id for instancia in instancias]
    rng = np.random.default_rng(13)
    for _ in range(500):
        parcial = tuple(None if rng.random() < 0.5 else int(rng.integers(2)) for _ in catalogo.k)
        cota = oraculo.cota_superior(parcial, ids)
        candidatos = [range(k) if indice is None else (indice,) for indice, k in zip(parcial, catalogo.k)]
        for indices in product(*candidatos):
            assert precision_real(catalogo, instancias, (indices, 0.0)) <= cota


def test_optimo_vectorizado_y_tamano() -> None:
    """Contrasta el óptimo vectorizado con una búsqueda exhaustiva independiente."""
    assert tamano_espacio(K_POR_DEFECTO) == 3840
    catalogo = generar_catalogo(k=(2, 2, 2, 2, 2), num_familias=70, semilla=5)
    instancias = generar_instancias(20, num_familias=70, semilla=6)
    config, mejor = optimo_real(catalogo, instancias)
    precisiones = [
        precision_real(catalogo, instancias, (indices, 0.0))
        for indices in product(*(range(k) for k in catalogo.k))
    ]
    assert mejor == max(precisiones)
    assert precision_real(catalogo, instancias, config) == mejor


def test_parametros_invalidos() -> None:
    """Rechaza parámetros imposibles y consultas inválidas explícitamente."""
    with pytest.raises(ValueError):
        generar_catalogo(num_familias=5)
    with pytest.raises(ValueError):
        generar_catalogo(num_sinergias=2)
    with pytest.raises(ValueError):
        generar_instancias(1, prob_dificil=1.1)
    catalogo = generar_catalogo()
    instancias = generar_instancias(1)
    with pytest.raises(ValueError):
        Oraculo(catalogo, instancias + instancias)
    oraculo = Oraculo(catalogo, instancias)
    with pytest.raises(ValueError):
        oraculo.evaluar(((0, 0, 0, 0, 0), 0.0), [])
    with pytest.raises(ValueError):
        oraculo.evaluar(((0, 0, 0, 0, 0), 0.0), [99])
    with pytest.raises(ValueError):
        oraculo.evaluar(((0, 0, 0, 0, 0), 1.1), [0])

