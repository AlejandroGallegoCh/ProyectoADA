"""Pruebas de successive halving y descenso por coordenadas."""

import pytest

from src.algoritmos.backtracking import backtracking
from src.algoritmos.coordenadas import con_reinicios, descenso_coordenadas
from src.algoritmos.successive_halving import costo_teorico_sh, successive_halving
from src.simulador import Catalogo, Instancia, Opcion, Oraculo, generar_catalogo, generar_instancias


def test_costos_teoricos_sh() -> None:
    """Comprueba redondeo, tope y el caso de una sola configuración."""
    assert costo_teorico_sh(3840, 2) == (93696, 50688)
    assert costo_teorico_sh(3840, 2, 150) == (62610, 31380)
    assert costo_teorico_sh(3, 2) == (14, 10)
    assert costo_teorico_sh(1, 2, 1) == (1, 1)


def test_successive_halving_y_cache_anidada() -> None:
    """Los costos de las rondas coinciden con el modelo y la caché real."""
    catalogo = generar_catalogo(k=(3, 3, 3, 3, 3), semilla=4)
    instancias = generar_instancias(17, semilla=5)
    ids = [instancia.id for instancia in instancias]
    oraculo = Oraculo(catalogo, instancias)
    resultado = successive_halving(oraculo, catalogo, ids, n0=2, semilla=6)
    rondas = resultado.metricas["rondas"]
    sin_cache, con_cache = costo_teorico_sh(3**5, 2, len(ids))

    assert sum(ronda["consultas_sin_cache"] for ronda in rondas) == sin_cache
    assert sum(ronda["consultas_nuevas"] for ronda in rondas) == con_cache
    assert resultado.consultas == con_cache
    assert all(
        ronda["consultas_sin_cache"] == ronda["sobrevivientes"] * ronda["n_r"]
        for ronda in rondas
    )
    assert [ronda["n_r"] for ronda in rondas] == [2, 4, 8, 16, 17, 17, 17, 17]
    indices, temperatura = resultado.mejor_config
    assert temperatura == 0.0
    assert all(0 <= indice < k for indice, k in zip(indices, catalogo.k))
    assert len(indices) == len(catalogo.k)
    repetido = successive_halving(oraculo, catalogo, ids, n0=2, semilla=6)
    assert repetido.mejor_config == resultado.mejor_config
    assert repetido.mejor_precision == resultado.mejor_precision
    assert repetido.consultas == 0


def test_sh_desempate_y_sin_tope() -> None:
    """Desempata por índices y exige suficientes instancias sin tope."""
    opciones = [[Opcion("a", i, 0, 0, i == 0) for i in range(3)]]
    catalogo = Catalogo(opciones, {}, {}, (3,))
    instancias = [Instancia(i, 1, 0) for i in range(4)]
    ids = [instancia.id for instancia in instancias]
    resultado = successive_halving(
        Oraculo(catalogo, instancias), catalogo, ids, n0=2, tope_n=False
    )
    assert resultado.mejor_config == ((0,), 0.0)
    assert resultado.consultas == costo_teorico_sh(3, 2)[1] == 10
    oraculo = Oraculo(catalogo, instancias)
    with pytest.raises(ValueError, match="suficientes"):
        successive_halving(oraculo, catalogo, ids, n0=3, tope_n=False)
    assert oraculo.consultas == 0
    unico = Catalogo([opciones[0][:1]], {}, {}, (1,))
    resultado_unico = successive_halving(Oraculo(unico, instancias), unico, ids, n0=2)
    assert resultado_unico.mejor_precision == 1.0
    assert resultado_unico.consultas == costo_teorico_sh(1, 2)[1]


def test_coordenadas_converge_y_cuenta_consultas() -> None:
    """Las pasadas no empeoran y cada una respeta su costo máximo."""
    catalogo = generar_catalogo(k=(3, 3, 3, 3, 3), semilla=30)
    instancias = generar_instancias(20, semilla=31)
    ids = [instancia.id for instancia in instancias]
    resultado = descenso_coordenadas(
        Oraculo(catalogo, instancias), catalogo, ids, n0=8, semilla=32
    )
    historial = resultado.metricas["historial"]
    assert len(historial) == resultado.metricas["pasadas"] <= 50
    assert all(
        anterior["precision"] <= siguiente["precision"]
        for anterior, siguiente in zip(historial, historial[1:])
    )
    assert all(pasada["consultas"] <= 8 * sum(catalogo.k) for pasada in historial)
    assert all(
        pasada["operaciones"] == sum(catalogo.k)
        for pasada in historial
    )

    assert resultado.operaciones == len(historial) * sum(catalogo.k)
    assert sum(pasada["consultas"] for pasada in historial) == resultado.consultas
    assert historial[-1]["configuracion"] == resultado.mejor_config
    assert historial[-1]["precision"] == resultado.mejor_precision
    repetido = descenso_coordenadas(
        Oraculo(catalogo, instancias), catalogo, ids, n0=8, semilla=32
    )
    assert resultado.mejor_config == repetido.mejor_config
    assert [
        {clave: valor for clave, valor in pasada.items() if clave != "tiempo_s"}
        for pasada in historial
    ] == [
        {clave: valor for clave, valor in pasada.items() if clave != "tiempo_s"}
        for pasada in repetido.metricas["historial"]
    ]

def test_coordenadas_evalua_inicio_sin_redundancia() -> None:
    """La primera pasada evalúa cada opción una vez y conserva empates."""
    opciones = [
        [Opcion("a", i, 0, 0, i == 0) for i in range(2)],
        [Opcion("b", i, 0, 0, i == 0) for i in range(2)],
    ]

    catalogo = Catalogo(opciones, {}, {}, (2, 2))
    instancias = [Instancia(i, 1, 0) for i in range(2)]

    resultado = descenso_coordenadas(
        Oraculo(catalogo, instancias),
        catalogo,
        [0, 1],
        inicial=(1, 1),
    )

    assert resultado.mejor_config == ((1, 1), 0.0)
    assert resultado.mejor_precision == 1.0
    assert resultado.metricas["pasadas"] == 1

    assert resultado.operaciones == sum(catalogo.k) == 4
    assert resultado.metricas["historial"][0]["operaciones"] == 4
    assert resultado.consultas == 6

def test_optimo_local_de_coordenadas() -> None:
    """Una sinergia conjunta produce una meseta que impide mejoras individuales."""
    opciones = [
        [Opcion("a", 0, 0, 1, True), Opcion("a", 1, 8, 1, False)],
        [Opcion("b", 0, 0, 1, True), Opcion("b", 1, 8, 1, False)],
    ]
    catalogo = Catalogo(opciones, {}, {(0, 1, 1, 1): 6}, (2, 2))
    instancias = [Instancia(0, 6, 6)]
    local = descenso_coordenadas(
        Oraculo(catalogo, instancias), catalogo, [0], inicial=(0, 0)
    )
    optimo = backtracking(Oraculo(catalogo, instancias), catalogo, [0])
    assert local.mejor_config == ((0, 0), 0.0)
    assert local.mejor_precision == 0.0
    assert local.metricas["pasadas"] == 1
    assert optimo.mejor_config == ((1, 1), 0.0)
    assert optimo.mejor_precision == 1.0


def test_reinicios_agregan_costos_y_conservan_mejor() -> None:
    """Suma las ejecuciones y permite consultar la traza de la mejor."""
    catalogo = generar_catalogo(k=(2, 2, 2, 2, 2), semilla=17)
    instancias = generar_instancias(10, semilla=18)
    ids = [instancia.id for instancia in instancias]
    oraculo = Oraculo(catalogo, instancias)
    resultado = con_reinicios(oraculo, catalogo, ids, 4, 19)
    resultados = resultado.metricas["resultados"]
    assert resultado.mejor_precision == max(r.mejor_precision for r in resultados)
    assert resultado.consultas == sum(r.consultas for r in resultados) == oraculo.consultas
    assert resultado.operaciones == sum(r.operaciones for r in resultados)
    assert resultado.metricas["historial"] == resultados[resultado.metricas["mejor_reinicio"]].metricas["historial"]


def test_heuristicas_rechazan_entradas_invalidas() -> None:
    """Evita muestras imposibles y búsquedas sin evaluaciones."""
    catalogo = generar_catalogo()
    instancias = generar_instancias(3)
    oraculo = Oraculo(catalogo, instancias)
    with pytest.raises(ValueError):
        successive_halving(oraculo, catalogo, [0, 1, 2], n0=0)
    with pytest.raises(ValueError):
        descenso_coordenadas(oraculo, catalogo, [0, 1, 2], n0=4)
    with pytest.raises(ValueError):
        descenso_coordenadas(oraculo, catalogo, [0, 1, 2], inicial=(99, 0, 0, 0, 0))
    with pytest.raises(ValueError):
        descenso_coordenadas(oraculo, catalogo, [0, 1, 2], max_pasadas=0)
    with pytest.raises(ValueError):
        con_reinicios(oraculo, catalogo, [0, 1, 2], 0, 0)
