"""Interfaz de línea de comandos para el simulador sintético."""

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

from .algoritmos.backtracking import backtracking, fuerza_bruta
from .algoritmos.coordenadas import con_reinicios
from .algoritmos.successive_halving import successive_halving
from .config import N_BUSQUEDA, N_PRUEBA, SEMILLA_GLOBAL
from .experimentos import ejecutar_experimentos, experimento_reparto
from .graficas import generar_graficas, grafica_reparto
from .simulador import Oraculo, generar_catalogo, generar_instancias, precision_real


def ejecutar_demo() -> None:
    """Evalúa una configuración sintética sencilla con el oráculo."""
    catalogo = generar_catalogo(semilla=SEMILLA_GLOBAL)
    instancias = generar_instancias(10, semilla=SEMILLA_GLOBAL)
    oraculo = Oraculo(catalogo, instancias)
    configuracion = (tuple(0 for _ in catalogo.k), 0.0)
    precision = oraculo.evaluar(configuracion, [instancia.id for instancia in instancias])
    print(f"Configuración: {configuracion}")
    print(f"Precisión sintética: {precision:.2%}; consultas: {oraculo.consultas}")


def ejecutar_demo_bt() -> None:
    """Compara fuerza bruta y backtracking con oráculos de caché independiente."""
    catalogo = generar_catalogo(semilla=SEMILLA_GLOBAL)
    instancias = generar_instancias(N_BUSQUEDA, semilla=SEMILLA_GLOBAL)
    ids = [instancia.id for instancia in instancias]
    resultados = (
        ("Fuerza bruta", fuerza_bruta(Oraculo(catalogo, instancias), catalogo, ids)),
        ("Backtracking", backtracking(Oraculo(catalogo, instancias), catalogo, ids)),
    )
    print(f"{'Algoritmo':<14} {'Consultas':>10} {'Visitados por nivel':<28} "
          f"{'Podados por nivel':<20} {'Precisión':>10} {'Tiempo (s)':>10}")
    for nombre, resultado in resultados:
        print(f"{nombre:<14} {resultado.consultas:>10} "
              f"{str(resultado.nodos_visitados_por_nivel):<28} "
              f"{str(resultado.nodos_podados_por_nivel):<20} "
              f"{resultado.mejor_precision:>9.2%} {resultado.tiempo_s:>10.3f}")


def ejecutar_demo_heuristicas() -> None:
    """Compara las búsquedas sobre instancias de entrenamiento y prueba."""
    catalogo = generar_catalogo(semilla=SEMILLA_GLOBAL)
    busqueda = generar_instancias(N_BUSQUEDA, semilla=SEMILLA_GLOBAL)
    prueba = generar_instancias(N_PRUEBA, semilla=SEMILLA_GLOBAL + 1)
    ids = [instancia.id for instancia in busqueda]
    resultados = (
        ("Backtracking", backtracking(Oraculo(catalogo, busqueda), catalogo, ids)),
        ("Successive halving", successive_halving(
            Oraculo(catalogo, busqueda), catalogo, ids, semilla=SEMILLA_GLOBAL
        )),
        ("Coordenadas (1)", con_reinicios(
            Oraculo(catalogo, busqueda), catalogo, ids, 1, SEMILLA_GLOBAL
        )),
        ("Coordenadas (10)", con_reinicios(
            Oraculo(catalogo, busqueda), catalogo, ids, 10, SEMILLA_GLOBAL
        )),
    )
    print(f"{'Algoritmo':<20} {'Consultas':>10} {'Búsqueda':>10} "
          f"{'Prueba':>10} {'Tiempo (s)':>10}")
    for nombre, resultado in resultados:
        prueba_real = precision_real(catalogo, prueba, resultado.mejor_config)
        print(f"{nombre:<20} {resultado.consultas:>10} "
              f"{resultado.mejor_precision:>9.2%} {prueba_real:>9.2%} "
              f"{resultado.tiempo_s:>10.3f}")


def ejecutar_reparto() -> None:
    """Ejecuta el experimento de reparto y guarda sus gráficas."""
    experimento_reparto()
    grafica_reparto(Path("resultados") / "reparto.csv")
    print("Resultados y gráficas guardados en resultados.")


def main(argv: Sequence[str] | None = None) -> int:
    """Procesa el subcomando solicitado y comunica las funciones pendientes."""
    parser = argparse.ArgumentParser(description="Proyecto ADA: simulador sintético.")
    subcomandos = parser.add_subparsers(dest="comando", required=True)
    subcomandos.add_parser("demo", help="Ejecutar una demostración.")
    subcomandos.add_parser("demo-bt", help="Comparar fuerza bruta y backtracking.")
    subcomandos.add_parser("demo-heuristicas", help="Comparar búsqueda exacta y heurísticas.")
    subcomandos.add_parser("reparto", help="Ejecutar el experimento de reparto y sus gráficas.")
    parser_experimentos = subcomandos.add_parser("experimentos", help="Ejecutar los experimentos.")
    parser_experimentos.add_argument(
        "--rapido", action="store_true", help="Usar dos repeticiones y los tres tamaños menores."
    )
    subcomandos.add_parser("graficas", help="Generar las gráficas.")
    argumentos = parser.parse_args(argv)

    acciones: dict[str, Callable[[], None]] = {
        "demo": ejecutar_demo,
        "demo-bt": ejecutar_demo_bt,
        "demo-heuristicas": ejecutar_demo_heuristicas,
        "reparto": ejecutar_reparto,
        "graficas": generar_graficas,
    }
    try:
        if argumentos.comando == "experimentos":
            ejecutar_experimentos(rapido=argumentos.rapido)
        else:
            acciones[argumentos.comando]()
    except NotImplementedError as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
