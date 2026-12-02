"""Pruebas de predicciones, mediciones y figuras experimentales."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import K_POR_DEFECTO
from src.experimentos import (
    _casos_experimentales,
    _Caso,
    _medir_caso,
    _resumen_ajustes,
    t_backtracking_peor,
    t_coordenadas_pasada,
    t_sh,
    t_ucb1_ops,
)
from src.graficas import generar_graficas
from src.simulador import Catalogo, Instancia, Opcion, Oraculo, generar_catalogo, precision_real


def test_formulas_teoricas() -> None:
    """Evalúa las funciones pedidas sin factores de ajuste."""
    assert t_backtracking_peor(K_POR_DEFECTO, 150) == 576000
    assert t_sh(3840, 2) == 93696
    assert t_sh(3840, 2, con_cache=True) == 50688
    assert t_sh(3840, 2, 150) == 62610
    assert t_sh(3840, 2, 150, con_cache=True) == 31380
    assert t_coordenadas_pasada((4, 4, 4, 6, 10), 25) == 700
    assert t_ucb1_ops(4000, 3840) == 15360000


def test_catalogos_con_numero_variable_de_categorias() -> None:
    """E3 necesita catálogos reproducibles con menos y más de cinco categorías."""
    for m in (3, 5, 7):
        catalogo = generar_catalogo((4,) * m, semilla=15)
        assert catalogo == generar_catalogo((4,) * m, semilla=15)
        assert len(catalogo.opciones) == len(catalogo.k) == m
        assert len({opciones[0].categoria for opciones in catalogo.opciones}) == m
        assert all(sum(opcion.limpia for opcion in opciones) == 1 for opciones in catalogo.opciones)


def test_oraculo_vectorizado_con_mascaras_grandes_y_duplicados() -> None:
    """Conserva resultados, caché y costos con máscaras mayores de 64 bits."""
    grande = 1 << 69
    catalogo = Catalogo(
        [[Opcion("a", 0, 0, grande, True), Opcion("a", 1, grande, 0, False)]],
        {}, {}, (2,),
    )
    instancias = [Instancia(9, grande, grande), Instancia(4, 1, 0)]
    oraculo = Oraculo(catalogo, instancias, presupuesto=2)
    config = ((0,), 0.0)
    detalle = oraculo.evaluar_detalle(config, [9, 4, 9])
    assert detalle.tolist() == [1, 1, 1]
    assert oraculo.consultas == 2
    assert oraculo.evaluar(config, [4, 9]) == precision_real(catalogo, instancias, config)
    assert oraculo.cota_superior((0,), [9, 4]) == 1.0
    assert oraculo.consultas == 2


def test_plan_rapido_y_medicion() -> None:
    """Incluye tres tamaños viables por serie y mide una pasada de coordenadas."""
    casos = _casos_experimentales(True)

    e4_n = [
        caso.valor
        for caso in casos
        if caso.experimento == "E4" and caso.parametro == "n"
    ]

    assert e4_n == [50, 150, 256]

    caso = _Caso(
        "E5", "coordenadas", "n0", 5, (2, 2, 2), 5, 5
    )

    fila = _medir_caso(caso, 33)

    assert fila["prediccion"] == 30
    assert 0 < fila["consultas"] <= 30
    assert fila["tiempo_s"] > 0
    assert fila["operaciones"] == 6

def test_e4_prediccion_con_cache_y_tamanos() -> None:
    """E4 contrasta consultas nuevas y contempla al menos cinco tamaños."""
    casos = _casos_experimentales(False)

    tamanos = [
        caso.valor
        for caso in casos
        if caso.experimento == "E4" and caso.parametro == "n"
    ]

    assert tamanos == [50, 150, 256, 512, 1024, 2048]

    for caso in (
        _Caso(
            "E4", "successive_halving", "n",
            150, K_POR_DEFECTO, 150, 2
        ),
        _Caso(
            "E4", "successive_halving", "C",
            32, (2,) * 5, 64, 2
        ),
    ):
        fila = _medir_caso(caso, 33)

        assert fila["consultas"] == fila["prediccion"]

def test_ajustes_por_serie_y_cocientes() -> None:
    """Ajusta pendientes con medianas y calcula variación entre puntos."""
    filas = []
    for valor in (2, 4, 8):
        for repeticion in (0, 1):
            filas.append({
                "experimento": "E1", "algoritmo": "a", "parametro": "n",
                "valor": valor, "repeticion": repeticion,
                "tiempo_s": float(3 * valor**2), "consultas": 2 * valor,
                "prediccion": valor,
            })
    resumen = _resumen_ajustes(pd.DataFrame(filas))
    assert len(resumen) == 3
    assert np.allclose(resumen["pendiente_tiempo"], 2)
    assert (resumen["metrica"] == "consultas").all()
    assert np.allclose(resumen["pendiente_medicion"], 1)
    assert np.allclose(resumen["pendiente_teorica"], 1)
    assert np.allclose(resumen["cociente_medicion"], 2)
    assert np.allclose(resumen["cv_medicion"], 0)
    assert resumen["cociente_tiempo"].tolist() == [6, 12, 24]

def test_ajustes_e6_utilizan_operaciones() -> None:
    """Comprueba que E6 compara operaciones y no consultas."""
    filas = []

    for valor in (2, 4, 8):
        filas.append({
            "experimento": "E6",
            "algoritmo": "ucb1",
            "parametro": "B",
            "valor": valor,
            "repeticion": 0,
            "tiempo_s": float(valor**2),
            "consultas": valor,
            "operaciones": 3 * valor**2,
            "prediccion": valor**2,
        })

    resumen = _resumen_ajustes(pd.DataFrame(filas))

    assert len(resumen) == 3
    assert (resumen["metrica"] == "operaciones").all()
    assert np.allclose(resumen["pendiente_medicion"], 2)
    assert np.allclose(resumen["pendiente_teorica"], 2)
    assert np.allclose(resumen["cociente_medicion"], 3)
    assert np.allclose(resumen["cv_medicion"], 0)

def test_graficas_y_notebook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Genera los seis PNG y la gráfica de poda a partir de CSV pequeños."""
    monkeypatch.chdir(tmp_path)
    salida = tmp_path / "resultados"
    salida.mkdir()
    filas = []
    for experimento in ("E1", "E2", "E3", "E4", "E5", "E6"):
        for valor in (2, 4, 8):
            filas.append({
                "experimento": experimento, "algoritmo": "a", "parametro": "m",
                "valor": valor, "repeticion": 0, "consultas": valor,
                "operaciones": valor, "tiempo_s": valor / 1000, "prediccion": valor,
            })
    datos = pd.DataFrame(filas)
    for experimento, grupo in datos.groupby("experimento"):
        grupo.to_csv(salida / f"{experimento.lower()}.csv", index=False)
    _resumen_ajustes(datos).to_csv(salida / "resumen_ajustes.csv", index=False)
    pd.DataFrame([{"nivel": 1, "porcentaje": 50}]).to_csv(salida / "poda.csv", index=False)
    generar_graficas()
    for nombre in ("e1", "e2", "e3", "e4", "e5", "e6", "poda"):
        assert (salida / f"{nombre}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    notebook = Path(__file__).resolve().parents[1] / "notebooks" / "resultados.ipynb"
    contenido = json.loads(notebook.read_text(encoding="utf-8"))
    assert contenido["nbformat"] == 4
