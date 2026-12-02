"""Pruebas del orden y los errores de la reproducción completa."""

import subprocess
import sys
from pathlib import Path

import pytest

import reproducir
from src.main import main


def test_reproduccion_ejecuta_etapas_y_lista_archivos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ejecuta las etapas en orden y muestra los archivos esperados."""
    monkeypatch.setattr(reproducir, "RAIZ", tmp_path)
    salida = tmp_path / "resultados"
    salida.mkdir()
    nombres = [
        *(f"e{i}.{extension}" for extension in ("csv", "png") for i in range(1, 7)),
        "resumen_ajustes.csv", "poda.csv", "poda.png", "reparto.csv",
        "reparto_tiradas.csv", "reparto.png", "reparto_ucb1_histograma.png",
    ]
    for nombre in nombres:
        (salida / nombre).touch()
    comandos: list[list[str]] = []

    def ejecutar(comando: list[str], cwd: Path, check: bool) -> None:
        assert cwd == tmp_path
        assert check is True
        comandos.append(comando)

    monkeypatch.setattr(reproducir.subprocess, "run", ejecutar)
    assert reproducir.main() == 0
    assert comandos[:4] == [
        [sys.executable, "-m", "pytest"],
        [sys.executable, "-m", "src.main", "demo"],
        [sys.executable, "-m", "src.main", "demo-bt"],
        [sys.executable, "-m", "src.main", "demo-heuristicas"],
    ]
    assert "experimento_reparto()" in comandos[4][-1]
    assert comandos[5] == [sys.executable, "-m", "src.main", "experimentos"]
    assert comandos[6] == [sys.executable, "-m", "src.main", "graficas"]
    assert "grafica_reparto" in comandos[7][-1]
    texto = capsys.readouterr().out
    assert all(nombre in texto for nombre in nombres)


def test_reproduccion_se_detiene_ante_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No ejecuta etapas posteriores si falla una prueba."""
    monkeypatch.setattr(reproducir, "RAIZ", tmp_path)
    comandos: list[list[str]] = []

    def fallar(comando: list[str], cwd: Path, check: bool) -> None:
        comandos.append(comando)
        raise subprocess.CalledProcessError(2, comando)

    monkeypatch.setattr(reproducir.subprocess, "run", fallar)
    assert reproducir.main() == 2
    assert len(comandos) == 1
    assert "Falló la etapa" in capsys.readouterr().err


def test_reproduccion_informa_archivos_faltantes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No anuncia éxito si faltan archivos después de las etapas."""
    monkeypatch.setattr(reproducir, "RAIZ", tmp_path)

    def ejecutar(comando: list[str], cwd: Path, check: bool) -> None:
        return None

    monkeypatch.setattr(reproducir.subprocess, "run", ejecutar)
    assert reproducir.main() == 1
    assert "Faltan archivos esperados" in capsys.readouterr().err


def test_demo_sintetica(capsys: pytest.CaptureFixture[str]) -> None:
    """La demostración general ejecuta el oráculo y muestra sus consultas."""
    assert main(["demo"]) == 0
    assert "consultas: 10" in capsys.readouterr().out
