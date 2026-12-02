"""Generación de gráficas de resultados mediante matplotlib."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generar_graficas() -> None:
    """Genera las figuras E1–E6 y la comparación de poda desde los CSV."""
    salida = Path("resultados")
    resumen = pd.read_csv(salida / "resumen_ajustes.csv")
    for experimento in ("E1", "E2", "E3", "E4", "E5", "E6"):
        datos = pd.read_csv(salida / f"{experimento.lower()}.csv")
        metrica = "operaciones" if experimento == "E6" else "consultas"
        figura, (tiempos, cocientes) = plt.subplots(1, 2, figsize=(14, 5))
        etiquetas_pendientes = []
        for (algoritmo, parametro), grupo in datos.groupby(["algoritmo", "parametro"], sort=True):
            puntos = grupo.groupby("valor", as_index=False).agg(
                mediana=("tiempo_s", "median"),
                minimo=("tiempo_s", "min"),
                maximo=("tiempo_s", "max"),
                medicion=(metrica, "median"),
                prediccion=("prediccion", "median"),
            ).sort_values("valor")
            x = puntos["valor"].to_numpy(dtype=float)
            mediana = puntos["mediana"].to_numpy(dtype=float)
            minimo = puntos["minimo"].to_numpy(dtype=float)
            maximo = puntos["maximo"].to_numpy(dtype=float)
            prediccion = puntos["prediccion"].to_numpy(dtype=float)
            if np.any(x <= 0) or np.any(mediana <= 0) or np.any(prediccion <= 0):
                raise ValueError(f"{experimento} contiene valores no positivos para las gráficas.")
            ajuste = resumen[
                (resumen["experimento"] == experimento)
                & (resumen["algoritmo"] == algoritmo)
                & (resumen["parametro"] == parametro)
            ]
            if len(ajuste) != 1 and len(ajuste) != len(puntos):
                raise ValueError(f"No se encontró el ajuste de {experimento}, {algoritmo}, {parametro}.")
            pendiente = float(ajuste["pendiente_tiempo"].iloc[0])
            teorica = float(ajuste["pendiente_teorica"].iloc[0])
            etiqueta = f"{algoritmo} ({parametro})"
            etiquetas_pendientes.append(f"{etiqueta}: medida={pendiente:.2f}, teórica={teorica:.2f}")
            linea = tiempos.errorbar(
                x, mediana, yerr=np.vstack((mediana - minimo, maximo - mediana)),
                fmt="o", capsize=3, label=etiqueta,
            )
            escala = float(np.dot(prediccion, mediana) / np.dot(prediccion, prediccion))
            tiempos.plot(x, escala * prediccion, linestyle=":", color=linea.lines[0].get_color())
            cocientes.plot(
                x,
                puntos["medicion"].to_numpy(dtype=float) / prediccion,
                marker="o",
                label=etiqueta,
            )
        tiempos.set_yscale("log")
        if experimento != "E3":
            tiempos.set_xscale("log")
            cocientes.set_xscale("log")
        tiempos.set_xlabel("Valor del parámetro")
        tiempos.set_ylabel("Tiempo medido (s)")
        tiempos.set_title("Mediana y rango; predicción ajustada")
        cocientes.set_xlabel("Valor del parámetro")
        cocientes.set_ylabel(
            f"{metrica.capitalize()} medidas / predicción T"
        )
        cocientes.set_title("Cociente medido / predicho")
        tiempos.legend()
        cocientes.legend()
        figura.suptitle(f"{experimento}: pendientes log-log\n" + "\n".join(etiquetas_pendientes))
        figura.tight_layout()
        figura.savefig(salida / f"{experimento.lower()}.png", dpi=150)
        plt.close(figura)

    poda = pd.read_csv(salida / "poda.csv")
    if poda.empty or not {"nivel", "porcentaje"}.issubset(poda.columns):
        raise ValueError("El CSV de poda no contiene datos por nivel.")
    por_nivel = poda.groupby("nivel")["porcentaje"].median().sort_index()
    figura, eje = plt.subplots()
    posiciones = np.arange(len(por_nivel))
    eje.bar(posiciones - 0.2, por_nivel.to_numpy(), width=0.4, label="Con poda")
    eje.bar(posiciones + 0.2, np.full(len(por_nivel), 100.0), width=0.4, label="Peor caso")
    eje.set_xticks(posiciones, por_nivel.index)
    eje.set_xlabel("Nivel del árbol")
    eje.set_ylabel("Nodos visitados (% del peor caso)")
    eje.set_title("Backtracking con poda y sin poda, n=150")
    eje.legend()
    figura.tight_layout()
    figura.savefig(salida / "poda.png", dpi=150)
    plt.close(figura)


def grafica_reparto(csv: str | Path) -> None:
    """Guarda la comparación y el histograma de UCB1 junto al CSV de resultados.

    El archivo hermano ``reparto_tiradas.csv`` contiene las tiradas por brazo y
    repetición; el histograma combina las repeticiones con B=30720.
    """
    ruta = Path(csv)
    datos = pd.read_csv(ruta)
    tiradas = pd.read_csv(ruta.parent / "reparto_tiradas.csv")
    columnas = {"algoritmo", "B", "precision_prueba", "brecha"}
    if datos.empty or not columnas.issubset(datos.columns):
        raise ValueError("El CSV de reparto está vacío o no tiene las columnas necesarias.")
    if not {"B", "tiradas"}.issubset(tiradas.columns):
        raise ValueError("El CSV de tiradas no tiene las columnas necesarias.")
    tiradas_30720 = tiradas.loc[tiradas["B"] == 30720, "tiradas"]
    if tiradas_30720.empty:
        raise ValueError("No hay tiradas de UCB1 para B=30720.")
    if (datos["B"] <= 0).any():
        raise ValueError("Los presupuestos deben ser positivos.")
    optimos = datos["precision_prueba"] + datos["brecha"]
    if not np.isfinite(optimos).all() or not np.allclose(optimos, optimos.iloc[0]):
        raise ValueError("El CSV no contiene un único óptimo real válido.")

    figura, eje = plt.subplots()
    for algoritmo, grupo in datos.groupby("algoritmo", sort=True):
        resumen = grupo.groupby("B")["precision_prueba"].agg(
            media="mean", desviacion=lambda valores: valores.std(ddof=0)
        )
        eje.errorbar(
            resumen.index, resumen["media"], yerr=resumen["desviacion"],
            marker="o", capsize=3, label=algoritmo,
        )
    eje.axhline(float(optimos.iloc[0]), color="black", linestyle=":", label="Óptimo real")
    eje.set_xscale("log", base=2)
    eje.set_xlabel("Presupuesto B (consultas)")
    eje.set_ylabel("Precisión media de prueba")
    eje.legend()
    figura.tight_layout()
    figura.savefig(ruta.parent / "reparto.png")
    plt.close(figura)

    figura, eje = plt.subplots()
    eje.hist(tiradas_30720, bins="auto")
    eje.set_xlabel("Tiradas por brazo")
    eje.set_ylabel("Frecuencia")
    eje.set_title("UCB1: B=30720, todas las repeticiones")
    figura.tight_layout()
    figura.savefig(ruta.parent / "reparto_ucb1_histograma.png")
    plt.close(figura)
