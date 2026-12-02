"""Reproduce pruebas, demostraciones, experimentos completos y gráficas."""

import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent


def main() -> int:
    """Ejecuta cada etapa en orden y muestra los archivos producidos."""
    python = sys.executable
    etapas = [
        ("Pruebas", [python, "-m", "pytest"]),
        ("Demostración sintética", [python, "-m", "src.main", "demo"]),
        ("Demostración de backtracking", [python, "-m", "src.main", "demo-bt"]),
        ("Demostración de heurísticas", [python, "-m", "src.main", "demo-heuristicas"]),
        (
            "Experimento completo de reparto",
            [python, "-c", "from src.experimentos import experimento_reparto; experimento_reparto()"],
        ),
        ("Experimentos completos E1-E6", [python, "-m", "src.main", "experimentos"]),
        ("Gráficas E1-E6 y poda", [python, "-m", "src.main", "graficas"]),
        (
            "Gráficas de reparto",
            [python, "-c", "from pathlib import Path; from src.graficas import grafica_reparto; "
             "grafica_reparto(Path('resultados') / 'reparto.csv')"],
        ),
    ]
    for descripcion, comando in etapas:
        print(f"\n== {descripcion} ==", flush=True)
        try:
            subprocess.run(comando, cwd=RAIZ, check=True)
        except subprocess.CalledProcessError as error:
            print(f"Falló la etapa «{descripcion}» (código {error.returncode}).", file=sys.stderr)
            return error.returncode if error.returncode > 0 else 1

    nombres = [
        *(f"e{i}.csv" for i in range(1, 7)),
        "resumen_ajustes.csv", "poda.csv",
        *(f"e{i}.png" for i in range(1, 7)),
        "poda.png", "reparto.csv", "reparto_tiradas.csv",
        "reparto.png", "reparto_ucb1_histograma.png",
    ]
    faltantes = [nombre for nombre in nombres if not (RAIZ / "resultados" / nombre).is_file()]
    if faltantes:
        print(f"Faltan archivos esperados: {', '.join(faltantes)}", file=sys.stderr)
        return 1
    print("\nArchivos generados en resultados/:")
    for nombre in nombres:
        print(f"  {nombre}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
