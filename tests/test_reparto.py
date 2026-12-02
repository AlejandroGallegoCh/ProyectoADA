"""Pruebas de reparto de consultas, experimentos y gráficas."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import experimentos
from src.algoritmos.reparto import reparto_ucb1, reparto_uniforme
from src.graficas import grafica_reparto
from src.simulador import Catalogo, Configuracion, Instancia, Opcion, Oraculo, generar_catalogo


def _datos() -> tuple[Catalogo, list[Instancia], list[int]]:
    opciones = [
        [Opcion("a", 0, 0, 1, True), Opcion("a", 1, 2, 0, False)],
        [Opcion("b", 0, 0, 1, True), Opcion("b", 1, 4, 0, False)],
    ]
    instancias = [
        Instancia(0, 1, 1), Instancia(1, 2, 0),
        Instancia(2, 4, 0), Instancia(3, 6, 0),
    ]
    return Catalogo(opciones, {}, {}, (2, 2)), instancias, [0, 1, 2, 3]


def test_uniforme_presupuesto_muestras_y_ceros() -> None:
    """Repite las muestras con la misma semilla y respeta el presupuesto."""
    catalogo, instancias, ids = _datos()
    resultado = reparto_uniforme(Oraculo(catalogo, instancias), catalogo, ids, 11, 42)
    repetido = reparto_uniforme(Oraculo(catalogo, instancias), catalogo, ids, 11, 42)
    assert resultado.consultas == 8 <= 11
    assert resultado.metricas["m"] == 2
    assert resultado.mejor_config == repetido.mejor_config
    assert resultado.mejor_precision == repetido.mejor_precision
    assert resultado.metricas == repetido.metricas
    ceros = reparto_uniforme(
        Oraculo(catalogo, [Instancia(0, 1, 1)]), catalogo, [0], 4
    )
    assert ceros.metricas["configuraciones_cero"] == 1


def test_ucb1_presupuesto_y_brazos_agotados() -> None:
    """Cuenta tiradas, respeta B y se detiene cuando no quedan pares."""
    catalogo, instancias, ids = _datos()
    resultado = reparto_ucb1(Oraculo(catalogo, instancias), catalogo, ids, 11, 7)
    tiradas = resultado.metricas["tiradas_por_brazo"]
    assert resultado.consultas == 11
    assert sum(tiradas) == 11
    assert all(1 <= numero <= len(ids) for numero in tiradas)
    assert resultado.metricas["brazos_mas_de_10"] == 0
    repetido = reparto_ucb1(Oraculo(catalogo, instancias), catalogo, ids, 11, 7)
    assert resultado.metricas == repetido.metricas
    assert resultado.mejor_config == repetido.mejor_config
    agotado = reparto_ucb1(Oraculo(catalogo, instancias), catalogo, ids, 100, 7)
    assert agotado.consultas == 16 <= 100
    assert agotado.metricas["tiradas_por_brazo"] == [4, 4, 4, 4]
    assert agotado.mejor_config == ((0, 0), 0.0)


def test_ucb1_cache_previa() -> None:
    """Las tiradas cacheadas no consumen B."""
    catalogo, instancias, ids = _datos()
    oraculo = Oraculo(catalogo, instancias)
    for a in range(2):
        for b in range(2):
            oraculo.evaluar(((a, b), 0.0), ids)
    resultado = reparto_ucb1(oraculo, catalogo, ids, 4, 8)
    assert resultado.consultas == 0
    assert resultado.metricas["tiradas_por_brazo"] == [4, 4, 4, 4]
    assert resultado.mejor_config == ((0, 0), 0.0)


def test_ucb1_contabiliza_brazos_con_mas_de_diez_tiradas() -> None:
    """Un brazo favorable concentra tiradas hasta agotar sus instancias."""
    catalogo, _, _ = _datos()
    instancias = [Instancia(i, 7, 0) for i in range(20)]
    resultado = reparto_ucb1(
        Oraculo(catalogo, instancias), catalogo, list(range(20)), 30, c=0
    )
    assert resultado.metricas["tiradas_por_brazo"] == [20, 8, 1, 1]
    assert resultado.metricas["brazos_mas_de_10"] == 1
    assert resultado.mejor_config == ((0, 0), 0.0)


def test_ucb1_seleccion_y_ganador() -> None:
    """Reconstruye cada decisión UCB1 y la selección por media."""
    catalogo, instancias, ids = _datos()

    class OraculoObservado(Oraculo):
        def __init__(self) -> None:
            super().__init__(catalogo, instancias)
            self.registro: list[tuple[int, int, float]] = []

        def evaluar(
            self, config: Configuracion, ids_instancias: list[int], semilla: int = 1
        ) -> float:
            valor = super().evaluar(config, ids_instancias, semilla)
            brazo = config[0][0] * 2 + config[0][1]
            self.registro.append((brazo, ids_instancias[0], valor))
            return valor

    oraculo = OraculoObservado()
    resultado = reparto_ucb1(oraculo, catalogo, ids, 13, semilla=3)
    tiradas = np.zeros(4, dtype=int)
    sumas = np.zeros(4)
    utilizadas: list[set[int]] = [set() for _ in range(4)]
    for paso, (brazo, identificador, valor) in enumerate(oraculo.registro):
        if paso >= 4:
            puntuaciones = sumas / tiradas + np.sqrt(2 * np.log(paso) / tiradas)
            puntuaciones[tiradas == len(ids)] = -np.inf
            assert brazo == int(np.argmax(puntuaciones))
        assert identificador not in utilizadas[brazo]
        utilizadas[brazo].add(identificador)
        tiradas[brazo] += 1
        sumas[brazo] += valor
    medias = sumas / tiradas
    candidatos = np.flatnonzero(medias == medias.max())
    ganador = int(candidatos[np.argmax(tiradas[candidatos])])
    assert resultado.mejor_config[0] == (ganador // 2, ganador % 2)


def test_repartos_entradas_invalidas() -> None:
    """Rechaza presupuestos insuficientes, duplicados y muestras imposibles."""
    catalogo, instancias, ids = _datos()
    oraculo = Oraculo(catalogo, instancias)
    for metodo in (reparto_uniforme, reparto_ucb1):
        with pytest.raises(ValueError, match=r"B < \|C\|"):
            metodo(oraculo, catalogo, ids, 3)
        with pytest.raises(ValueError, match="distintos"):
            metodo(oraculo, catalogo, [0, 0], 4)
    with pytest.raises(ValueError, match="suficientes"):
        reparto_uniforme(oraculo, catalogo, ids, 20)
    with pytest.raises(ValueError, match="no negativo"):
        reparto_ucb1(oraculo, catalogo, ids, 4, c=-1)
    assert oraculo.consultas == 0


def test_experimento_con_presupuestos_pequenos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ejecuta el flujo real, incluso la omisión de SH y el último reinicio parcial."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        experimentos, "generar_catalogo",
        lambda semilla: generar_catalogo(k=(2, 2, 2, 2, 2), semilla=semilla),
    )
    monkeypatch.setattr(experimentos, "N_BUSQUEDA", 3)
    monkeypatch.setattr(experimentos, "N_PRUEBA", 8)
    with pytest.warns(UserWarning, match="omite successive halving para B=32"):
        experimentos.experimento_reparto((32, 96), repeticiones=1)
    datos = pd.read_csv(tmp_path / "resultados" / "reparto.csv")
    assert len(datos) == 7
    assert set(datos.columns) == {
        "algoritmo", "B", "repeticion", "consultas",
        "precision_busqueda", "precision_prueba", "brecha",
    }
    assert (datos["consultas"] <= datos["B"]).all()
    assert set(datos.loc[datos["B"] == 32, "algoritmo"]) == {"uniforme", "ucb1", "coordenadas"}
    assert set(datos.loc[datos["B"] == 96, "algoritmo"]) == {
        "uniforme", "ucb1", "coordenadas", "successive_halving"
    }
    comparables = datos.loc[
        datos["algoritmo"].isin(["uniforme", "ucb1"])
    ]

    assert (comparables["consultas"] == comparables["B"]).all()
    coordenadas = datos.loc[datos["algoritmo"] == "coordenadas"]
    assert (coordenadas["consultas"] == coordenadas["B"]).all()
    optimos = datos["precision_prueba"] + datos["brecha"]
    assert np.allclose(optimos, optimos.iloc[0])


def test_graficas_reparto(tmp_path: Path) -> None:
    """Genera ambas figuras a partir de los CSV de resultados y tiradas."""
    ruta = tmp_path / "reparto.csv"
    pd.DataFrame([
        {"algoritmo": "ucb1", "B": 30720, "precision_prueba": 0.5, "brecha": 0.3},
        {"algoritmo": "ucb1", "B": 30720, "precision_prueba": 0.6, "brecha": 0.2},
        {"algoritmo": "uniforme", "B": 30720, "precision_prueba": 0.4, "brecha": 0.4},
    ]).to_csv(ruta, index=False)
    pd.DataFrame([
        {"B": 30720, "repeticion": 0, "brazo": 0, "tiradas": 3},
        {"B": 30720, "repeticion": 0, "brazo": 1, "tiradas": 8},
    ]).to_csv(tmp_path / "reparto_tiradas.csv", index=False)
    grafica_reparto(ruta)
    assert (tmp_path / "reparto.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (tmp_path / "reparto_ucb1_histograma.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
