"""Experimentos sintéticos con mediciones de tiempo y número de consultas."""

from itertools import product
from math import prod
from pathlib import Path
from dataclasses import dataclass
from warnings import warn

import numpy as np
import pandas as pd
from tqdm import tqdm

from .algoritmos.backtracking import backtracking, peor_caso_teorico
from .algoritmos.coordenadas import descenso_coordenadas
from .algoritmos.reparto import reparto_ucb1, reparto_uniforme
from .algoritmos.successive_halving import costo_teorico_sh, successive_halving
from .config import K_POR_DEFECTO, N_BUSQUEDA, N_PRUEBA, SEMILLA_GLOBAL
from .simulador import (
    Catalogo,
    Configuracion,
    Oraculo,
    PresupuestoAgotado,
    generar_catalogo,
    generar_instancias,
    optimo_real,
    precision_real,
)


def t_backtracking_peor(k: tuple[int, ...], n: int) -> int:
    """Devuelve el costo sin poda para todos los niveles del árbol."""
    return peor_caso_teorico(k, n)


def t_sh(
    C: int,
    n0: int,
    n: int | None = None,
    *,
    con_cache: bool = False,
) -> int:
    """Devuelve el costo por rondas, con o sin caché y con tope opcional."""
    sin_cache, consultas_nuevas = costo_teorico_sh(C, n0, n)

    return consultas_nuevas if con_cache else sin_cache


def t_coordenadas_pasada(k: tuple[int, ...], n0: int) -> int:
    """Devuelve el costo de una pasada sin reutilización de caché."""
    if n0 < 0 or any(valor < 0 for valor in k):
        raise ValueError("Las cardinalidades y n0 deben ser no negativos.")
    return n0 * sum(k)


def t_ucb1_ops(B: int, C: int) -> int:
    """Devuelve el costo de explorar C brazos durante B pasos."""
    if B < 0 or C < 0:
        raise ValueError("B y C deben ser no negativos.")
    return B * C


@dataclass(frozen=True)
class _Caso:
    experimento: str
    algoritmo: str
    parametro: str
    valor: int
    k: tuple[int, ...]
    n: int
    n0: int = 0
    presupuesto: int = 0


def _casos_experimentales(rapido: bool) -> list[_Caso]:
    """Construye las series experimentales con tamaños crecientes."""
    limite = 3 if rapido else None
    casos: list[_Caso] = []
    for n in (50, 100, 200, 400, 800, 1600)[:limite]:
        for algoritmo in ("backtracking_sin_poda", "backtracking_con_poda"):
            casos.append(_Caso("E1", algoritmo, "n", n, K_POR_DEFECTO, n))
    for k in (2, 3, 4, 5, 6)[:limite]:
        for algoritmo in ("backtracking_sin_poda", "backtracking_con_poda"):
            casos.append(_Caso("E2", algoritmo, "k", k, (k,) * 5, 150))
    for m in (3, 4, 5, 6, 7)[:limite]:
        casos.append(_Caso("E3", "backtracking_sin_poda", "m", m, (4,) * m, 100))
    for k in (2, 3, 4, 5, 6)[:limite]:
        cantidad = k**5
        casos.append(_Caso("E4", "successive_halving", "C", cantidad, (k,) * 5, 2 * cantidad, 2))
    # Sin tope, la última ronda de C=1024 requiere 1024 instancias.
    # Con tope, se estudia el efecto de disponer de menos instancias.
    for n in (50, 150, 256, 512, 1024, 2048)[:limite]:
        casos.append(
            _Caso("E4", "successive_halving", "n", n, (4,) * 5, n, 2)
        )
    for n0 in (25, 50, 100, 200, 400)[:limite]:
        casos.append(_Caso("E5", "coordenadas", "n0", n0, K_POR_DEFECTO, n0, n0))
    for k in (2, 3, 4, 5, 6)[:limite]:
        casos.append(_Caso("E5", "coordenadas", "k", k, (k,) * 5, 100, 100))
    for presupuesto in (4000, 8000, 16000, 32000, 64000)[:limite]:
        casos.append(_Caso("E6", "ucb1", "B", presupuesto, K_POR_DEFECTO, 150, presupuesto=presupuesto))
    return casos


def _medir_caso(caso: _Caso, semilla: int) -> dict[str, str | int | float]:
    """Genera una instancia experimental nueva y mide una ejecución."""
    catalogo = generar_catalogo(k=caso.k, semilla=semilla)
    instancias = generar_instancias(caso.n, semilla=semilla + 1)
    ids = [instancia.id for instancia in instancias]
    oraculo = Oraculo(catalogo, instancias)
    if caso.algoritmo.startswith("backtracking"):
        resultado = backtracking(
            oraculo, catalogo, ids, usar_poda=caso.algoritmo == "backtracking_con_poda"
        )
        consultas = resultado.consultas
        operaciones = resultado.operaciones
        tiempo = resultado.tiempo_s
        prediccion = t_backtracking_peor(caso.k, caso.n)
    elif caso.algoritmo == "successive_halving":
        tope_n = caso.parametro == "n"

        resultado = successive_halving(
            oraculo,
            catalogo,
            ids,
            n0=caso.n0,
            semilla=semilla,
            tope_n=tope_n,
        )

        consultas = resultado.consultas
        operaciones = resultado.operaciones
        tiempo = resultado.tiempo_s

        prediccion = t_sh(
            prod(caso.k),
            caso.n0,
            caso.n if tope_n else None,
            con_cache=True,
        )
    elif caso.algoritmo == "coordenadas":
        resultado = descenso_coordenadas(
            oraculo, catalogo, ids, n0=caso.n0, max_pasadas=1, semilla=semilla
        )
        historial = resultado.metricas["historial"]
        if not isinstance(historial, list) or len(historial) != 1:
            raise RuntimeError("El descenso no registró exactamente una pasada.")
        pasada = historial[0]
        consultas = int(pasada["consultas"])
        operaciones = int(pasada["operaciones"])
        tiempo = float(pasada["tiempo_s"])
        prediccion = t_coordenadas_pasada(caso.k, caso.n0)
    elif caso.algoritmo == "ucb1":
        resultado = reparto_ucb1(oraculo, catalogo, ids, caso.presupuesto, semilla)
        consultas = resultado.consultas
        operaciones = int(resultado.metricas["operaciones_ucb"])
        tiempo = resultado.tiempo_s
        prediccion = t_ucb1_ops(caso.presupuesto, prod(caso.k))
    else:
        raise ValueError(f"Algoritmo experimental desconocido: {caso.algoritmo}")
    return {
        "experimento": caso.experimento, "algoritmo": caso.algoritmo,
        "parametro": caso.parametro, "valor": caso.valor, "repeticion": 0,
        "consultas": consultas, "operaciones": operaciones,
        "tiempo_s": tiempo, "prediccion": prediccion,
    }

def _resumen_ajustes(datos: pd.DataFrame) -> pd.DataFrame:
    """Ajusta pendientes log-log y compara la métrica con su predicción."""
    filas: list[dict[str, str | int | float]] = []

    for (experimento, algoritmo, parametro), grupo in datos.groupby(
        ["experimento", "algoritmo", "parametro"], sort=True
    ):
        metrica = "operaciones" if experimento == "E6" else "consultas"

        puntos = grupo.groupby("valor", as_index=False).agg(
            tiempo_s=("tiempo_s", "median"),
            medicion=(metrica, "median"),
            prediccion=("prediccion", "median"),
        ).sort_values("valor")

        x = puntos["valor"].to_numpy(dtype=float)
        tiempo = puntos["tiempo_s"].to_numpy(dtype=float)
        medicion = puntos["medicion"].to_numpy(dtype=float)
        prediccion = puntos["prediccion"].to_numpy(dtype=float)

        if (
            len(x) < 2
            or np.any(x <= 0)
            or np.any(tiempo <= 0)
            or np.any(medicion <= 0)
            or np.any(prediccion <= 0)
        ):
            raise ValueError(
                "Cada serie necesita al menos dos puntos y valores positivos."
            )

        pendiente_tiempo = float(
            np.polyfit(np.log(x), np.log(tiempo), 1)[0]
        )
        pendiente_medicion = float(
            np.polyfit(np.log(x), np.log(medicion), 1)[0]
        )
        pendiente_teorica = float(
            np.polyfit(np.log(x), np.log(prediccion), 1)[0]
        )

        cocientes_tiempo = tiempo / prediccion
        cocientes_medicion = medicion / prediccion

        cv_tiempo = float(
            np.std(cocientes_tiempo) / np.mean(cocientes_tiempo)
        )
        cv_medicion = float(
            np.std(cocientes_medicion) / np.mean(cocientes_medicion)
        )

        for i, valor in enumerate(x):
            filas.append({
                "experimento": experimento,
                "algoritmo": algoritmo,
                "parametro": parametro,
                "valor": int(valor),
                "metrica": metrica,
                "pendiente_tiempo": pendiente_tiempo,
                "pendiente_medicion": pendiente_medicion,
                "pendiente_teorica": pendiente_teorica,
                "cociente_tiempo": float(cocientes_tiempo[i]),
                "cociente_medicion": float(cocientes_medicion[i]),
                "cv_tiempo": cv_tiempo,
                "cv_medicion": cv_medicion,
            })

    return pd.DataFrame(filas)



def ejecutar_experimentos(rapido: bool = False) -> None:
    """Ejecuta E1–E6 y guarda mediciones, ajustes y datos de poda en resultados/."""
    casos = _casos_experimentales(rapido)
    repeticiones = 2 if rapido else 5
    filas: list[dict[str, str | int | float]] = []
    poda: list[dict[str, int | float]] = []
    with tqdm(total=len(casos) * repeticiones + repeticiones, desc="Experimentos", unit="ejecución") as barra:
        semillas_por_caso = {}

        for caso in casos:
            clave = (caso.experimento, caso.parametro, caso.valor)

            indice = semillas_por_caso.setdefault(
                clave, len(semillas_por_caso)
            )

            for repeticion in range(repeticiones):
                semilla = SEMILLA_GLOBAL + indice * 10007 + repeticion * 1000003
                fila = _medir_caso(caso, semilla)
                fila["repeticion"] = repeticion
                fila["semilla"] = semilla
                filas.append(fila)
                barra.update(1)
        for repeticion in range(repeticiones):
            semilla = SEMILLA_GLOBAL + repeticion * 1000003
            catalogo = generar_catalogo(semilla=semilla)
            instancias = generar_instancias(150, semilla=semilla + 1)
            resultado = backtracking(
                Oraculo(catalogo, instancias), catalogo, [instancia.id for instancia in instancias]
            )
            for nivel, visitados in enumerate(resultado.nodos_visitados_por_nivel):
                peor = prod(catalogo.k[:nivel + 1])
                poda.append({
                    "repeticion": repeticion, "nivel": nivel + 1, "visitados": visitados,
                    "peor_caso": peor, "porcentaje": 100.0 * visitados / peor,
                })
            barra.update(1)

    datos = pd.DataFrame(filas)
    resumen = _resumen_ajustes(datos)
    salida = Path("resultados")
    salida.mkdir(parents=True, exist_ok=True)
    for experimento, grupo in datos.groupby("experimento", sort=True):
        grupo.to_csv(salida / f"{experimento.lower()}.csv", index=False)
    resumen.to_csv(salida / "resumen_ajustes.csv", index=False)
    pd.DataFrame(poda).to_csv(salida / "poda.csv", index=False)


class _OraculoSeguimiento:
    """Registra evaluaciones completas y respeta el presupuesto por instancia."""

    def __init__(self, oraculo: Oraculo) -> None:
        self._oraculo = oraculo
        self.mejor_config: Configuracion | None = None
        self.mejor_precision = -1.0

    @property
    def consultas(self) -> int:
        """Devuelve el contador del oráculo subyacente."""
        return self._oraculo.consultas

    def evaluar(
        self, config: Configuracion, ids_instancias: list[int], semilla: int = 1
    ) -> float:
        """Evalúa por instancia para detenerse exactamente al agotar el presupuesto."""
        resultados = [
            self._oraculo.evaluar(config, [identificador], semilla)
            for identificador in ids_instancias
        ]
        precision = float(np.mean(resultados))
        if precision > self.mejor_precision:
            self.mejor_config = config
            self.mejor_precision = precision
        return precision


def _coordenadas_con_presupuesto(
    catalogo: Catalogo, oraculo: Oraculo, ids: list[int], presupuesto: int, semilla: int
) -> tuple[Configuracion, float]:
    """Reinicia desde puntos distintos hasta gastar B o agotar el espacio."""
    seguimiento = _OraculoSeguimiento(oraculo)
    rng = np.random.default_rng(semilla)
    configuraciones = list(product(*(range(k) for k in catalogo.k)))
    for posicion in rng.permutation(len(configuraciones)):
        if oraculo.consultas >= presupuesto:
            break
        try:
            descenso_coordenadas(
                seguimiento, catalogo, ids, inicial=configuraciones[int(posicion)]
            )
        except PresupuestoAgotado:
            if oraculo.consultas != presupuesto:
                raise
            break
    if seguimiento.mejor_config is None:
        raise ValueError("El presupuesto no permite evaluar una configuración completa.")
    return seguimiento.mejor_config, seguimiento.mejor_precision


def _n0_para_presupuesto(cantidad: int, n: int, presupuesto: int) -> int | None:
    """Devuelve el mayor n0 útil que permite completar successive halving."""
    posibles = [
        n0 for n0 in range(1, n + 1)
        if costo_teorico_sh(cantidad, n0, n)[1] <= presupuesto
    ]
    return max(posibles) if posibles else None


def experimento_reparto(
    presupuestos: tuple[int, ...] = (3840, 7680, 15360, 30720, 61440),
    repeticiones: int = 20,
) -> None:
    """Compara reparto, successive halving y coordenadas; guarda CSV en resultados/.

    Las repeticiones comparten catálogo y conjuntos de búsqueda y prueba, pero
    cada ejecución recibe una caché nueva. Si ningún n0 permite completar
    successive halving, se omite esa combinación de presupuesto con un aviso.
    """
    if repeticiones < 1 or not presupuestos:
        raise ValueError("Se necesita al menos una repetición y un presupuesto.")
    catalogo = generar_catalogo(semilla=SEMILLA_GLOBAL)
    cantidad = prod(catalogo.k)
    if any(not isinstance(b, int) or isinstance(b, bool) or b < cantidad for b in presupuestos):
        raise ValueError("Cada presupuesto debe ser un entero al menos igual a |C|.")
    if any(b % cantidad != 0 for b in presupuestos):
        raise ValueError("Cada presupuesto debe ser múltiplo de |C|.")

    busqueda = generar_instancias(N_BUSQUEDA, semilla=SEMILLA_GLOBAL)
    prueba = generar_instancias(N_PRUEBA, semilla=SEMILLA_GLOBAL + 1)
    ids = [instancia.id for instancia in busqueda]
    if any(b // cantidad > len(ids) for b in presupuestos):
        raise ValueError("El reparto uniforme no dispone de suficientes instancias.")
    _, optimo = optimo_real(catalogo, prueba)
    n0_por_presupuesto = {
        b: _n0_para_presupuesto(cantidad, len(ids), b) for b in presupuestos
    }
    for b, n0 in n0_por_presupuesto.items():
        if n0 is None:
            warn(
                f"Se omite successive halving para B={b}: el costo mínimo es "
                f"{costo_teorico_sh(cantidad, 1, len(ids))[1]}.",
                UserWarning,
                stacklevel=2,
            )

    filas: list[dict[str, str | int | float]] = []
    tiradas: list[dict[str, int]] = []
    for presupuesto in presupuestos:
        for repeticion in tqdm(
            range(repeticiones),
            desc=f"Reparto B={presupuesto}",
            unit="repetición",
        ):
            semilla = SEMILLA_GLOBAL + repeticion
            for algoritmo in ("uniforme", "ucb1", "successive_halving", "coordenadas"):
                if algoritmo == "successive_halving" and n0_por_presupuesto[presupuesto] is None:
                    continue
                oraculo = Oraculo(catalogo, busqueda, presupuesto=presupuesto)
                if algoritmo == "uniforme":
                    resultado = reparto_uniforme(oraculo, catalogo, ids, presupuesto, semilla)
                elif algoritmo == "ucb1":
                    resultado = reparto_ucb1(oraculo, catalogo, ids, presupuesto, semilla)
                    if presupuesto == 30720:
                        conteos = resultado.metricas["tiradas_por_brazo"]
                        if not isinstance(conteos, list):
                            raise TypeError("Las tiradas por brazo deben ser una lista.")
                        for brazo, conteo in enumerate(conteos):
                            tiradas.append({
                                "B": presupuesto, "repeticion": repeticion,
                                "brazo": brazo, "tiradas": conteo,
                            })
                elif algoritmo == "successive_halving":
                    n0 = n0_por_presupuesto[presupuesto]
                    if n0 is None:
                        raise RuntimeError("No hay n0 válido para successive halving.")
                    resultado = successive_halving(oraculo, catalogo, ids, n0=n0, semilla=semilla)
                else:
                    config, precision = _coordenadas_con_presupuesto(
                        catalogo, oraculo, ids, presupuesto, semilla
                    )

                if algoritmo != "coordenadas":
                    config = resultado.mejor_config
                    precision = resultado.mejor_precision
                precision_prueba = precision_real(catalogo, prueba, config)
                filas.append({
                    "algoritmo": algoritmo, "B": presupuesto, "repeticion": repeticion,
                    "consultas": oraculo.consultas, "precision_busqueda": precision,
                    "precision_prueba": precision_prueba, "brecha": optimo - precision_prueba,
                })

    salida = Path("resultados")
    salida.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(salida / "reparto.csv", index=False)
    pd.DataFrame(tiradas, columns=["B", "repeticion", "brazo", "tiradas"]).to_csv(
        salida / "reparto_tiradas.csv", index=False
    )
