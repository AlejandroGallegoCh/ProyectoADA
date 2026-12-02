"""Comprueba que todos los módulos de la estructura se pueden importar."""

from importlib import import_module


def test_importar_modulos() -> None:
    """Importa todos los módulos sin ejecutar los stubs."""
    modulos = (
        "src",
        "src.config",
        "src.simulador",
        "src.algoritmos",
        "src.algoritmos.backtracking",
        "src.algoritmos.successive_halving",
        "src.algoritmos.coordenadas",
        "src.algoritmos.reparto",
        "src.algoritmos.recocido",
        "src.experimentos",
        "src.graficas",
        "src.main",
    )
    for modulo in modulos:
        import_module(modulo)
