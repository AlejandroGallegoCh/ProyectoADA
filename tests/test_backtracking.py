"""Pruebas de búsqueda exhaustiva, poda y contabilidad."""

import pytest

from src.algoritmos.backtracking import backtracking, fuerza_bruta, peor_caso_teorico
from src.config import K_POR_DEFECTO
from src.simulador import (
    Catalogo,
    Configuracion,
    IndicesParciales,
    Oraculo,
    PresupuestoAgotado,
    generar_catalogo,
    generar_instancias,
    optimo_real,
)

from src.algoritmos.backtracking import (
    backtracking,
    cotas_peor_caso_teorico,
    fuerza_bruta,
    peor_caso_teorico,
)

def test_busquedas_coinciden_con_optimo_y_peor_caso() -> None:
    """Compara ambas búsquedas y verifica todos los nodos sin poda."""
    k = (3, 3, 3, 3, 3)
    catalogo = generar_catalogo(k=k, semilla=21)
    instancias = generar_instancias(60, semilla=22)
    ids = [instancia.id for instancia in instancias]
    _, optimo = optimo_real(catalogo, instancias)
    exhaustiva = fuerza_bruta(Oraculo(catalogo, instancias), catalogo, ids)
    sin_poda = backtracking(
        Oraculo(catalogo, instancias), catalogo, ids, usar_poda=False
    )
    con_poda = backtracking(Oraculo(catalogo, instancias), catalogo, ids)

    assert exhaustiva.mejor_precision == sin_poda.mejor_precision == con_poda.mejor_precision == optimo
    assert sin_poda.consultas == peor_caso_teorico(k, len(ids)) == 14580
    assert sin_poda.metricas["cotas_calculadas"] == 0
    assert sin_poda.metricas["instancias_cota_evaluadas"] == 0
    assert con_poda.consultas <= peor_caso_teorico(k, len(ids))
    assert con_poda.metricas["cotas_calculadas"] > 0
    assert con_poda.metricas["instancias_cota_evaluadas"] == (
        con_poda.metricas["cotas_calculadas"] * len(ids)
    )
    assert exhaustiva.nodos_visitados_por_nivel == sin_poda.nodos_visitados_por_nivel == [3, 9, 27, 81, 243]
    assert sin_poda.nodos_podados_por_nivel == [0] * len(k)
    assert exhaustiva.nodos_podados_por_nivel == [0] * len(k)
    assert peor_caso_teorico(K_POR_DEFECTO, 150) == 576000
    assert cotas_peor_caso_teorico(k, len(ids)) == 7200


class OraculoControlado(Oraculo):
    """Oráculo mínimo que expone solamente las operaciones usadas."""

    def __init__(self) -> None:
        self.consultas = 0
        self.cotas = 0

    def cota_superior(self, config_parcial: IndicesParciales, ids: list[int]) -> float:
        self.cotas += 1
        assert config_parcial[1] is None
        indice = config_parcial[0]
        assert indice is not None
        return (0.2, 0.9)[indice]

    def evaluar(
        self, config: Configuracion, ids_instancias: list[int], semilla: int = 1
    ) -> float:
        self.consultas += 1
        return (0.2, 0.9)[config[0][0]]


def test_ordenacion_y_poda_tras_encontrar_mejor() -> None:
    """La cota se compara al visitar cada hijo, no antes de explorar hermanos."""
    catalogo = Catalogo([], {}, {}, (2, 2))
    ordenado = backtracking(OraculoControlado(), catalogo, [0])
    sin_ordenar = backtracking(OraculoControlado(), catalogo, [0], ordenar_por_cota=False)
    assert ordenado.mejor_precision == sin_ordenar.mejor_precision == 0.9
    assert ordenado.mejor_config == ((1, 0), 0.0)
    assert ordenado.nodos_visitados_por_nivel == [2, 2]
    assert ordenado.nodos_podados_por_nivel == [1, 0]
    assert ordenado.consultas == 2
    assert ordenado.metricas["cotas_calculadas"] == 2
    assert ordenado.operaciones == 11
    assert sin_ordenar.consultas == 4
    assert sin_ordenar.metricas["cotas_calculadas"] == 2
    assert sin_ordenar.nodos_podados_por_nivel == [0, 0]


def test_cache_previa_y_consultas_relativas() -> None:
    """Las métricas reflejan solo consultas nuevas, incluso si hay caché previa."""
    catalogo = generar_catalogo(k=(2, 2, 2, 2, 2), semilla=3)
    instancias = generar_instancias(4, semilla=4)
    ids = [instancia.id for instancia in instancias]
    oraculo = Oraculo(catalogo, instancias)
    oraculo.evaluar(((0, 0, 0, 0, 0), 0.0), ids)
    resultado = fuerza_bruta(oraculo, catalogo, ids)
    assert resultado.consultas == (2**5 - 1) * len(ids)
    assert oraculo.consultas == 2**5 * len(ids)
    assert fuerza_bruta(oraculo, catalogo, ids).consultas == 0


def test_temperatura_positiva_y_presupuesto() -> None:
    """Rechaza la poda inadmisible y propaga el presupuesto agotado."""
    catalogo = generar_catalogo(k=(2, 2, 2, 2, 2), semilla=7)
    instancias = generar_instancias(3, semilla=8)
    ids = [instancia.id for instancia in instancias]
    with pytest.raises(ValueError, match="poda"):
        backtracking(Oraculo(catalogo, instancias), catalogo, ids, temperatura=0.7)
    exhaustiva = fuerza_bruta(Oraculo(catalogo, instancias), catalogo, ids, temperatura=0.7)
    sin_poda = backtracking(
        Oraculo(catalogo, instancias), catalogo, ids, temperatura=0.7, usar_poda=False
    )
    assert sin_poda.mejor_precision == exhaustiva.mejor_precision
    assert sin_poda.consultas == peor_caso_teorico(catalogo.k, len(ids))
    assert sin_poda.metricas["cotas_calculadas"] == 0
    with pytest.raises(PresupuestoAgotado):
        backtracking(Oraculo(catalogo, instancias, presupuesto=0), catalogo, ids)
    


def test_entradas_invalidas() -> None:
    """Rechaza búsquedas vacías y temperaturas inválidas."""
    catalogo = generar_catalogo()
    instancias = generar_instancias(1)
    with pytest.raises(ValueError):
        fuerza_bruta(Oraculo(catalogo, instancias), catalogo, [])
    with pytest.raises(ValueError):
        backtracking(Oraculo(catalogo, instancias), catalogo, [0], temperatura=float("nan"))
