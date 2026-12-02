# Proyecto ADA

Proyecto de Análisis y Diseño de Algoritmos en Python 3.11. Compara fuerza
bruta, backtracking, successive halving, descenso por coordenadas, reparto
uniforme y UCB1 sobre un simulador sintético. No usa GPU ni modelos de
lenguaje. Las semillas permiten repetir los datos y las decisiones; los
tiempos reales pueden variar entre ejecuciones y equipos.

## Instalación

Desde este directorio, en Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pytest
```

En macOS o Linux, use `python3.11 -m venv .venv` y sustituya en los comandos
de esta guía `.\.venv\Scripts\python` por `.venv/bin/python`.

## Reproducción completa

```powershell
.\.venv\Scripts\python reproducir.py
```

Ejecuta secuencialmente las pruebas, las tres demostraciones, el experimento
completo de reparto, los experimentos completos E1–E6 y todas sus gráficas.
Se detiene ante un error y, al terminar, enumera los archivos generados en
`resultados/`. Los experimentos completos pueden tardar bastante y consumir
memoria; sobrescriben los CSV y PNG correspondientes de ejecuciones previas.

## Tablas y figuras individuales

Ejecute los siguientes comandos desde este directorio. Las tablas de las
demostraciones se imprimen en la consola; los demás archivos se escriben en
`resultados/`.

| Resultado | Comando exacto |
|---|---|
| Calibración del simulador | `.\.venv\Scripts\python -m src.simulador` |
| Demostración sintética | `.\.venv\Scripts\python -m src.main demo` |
| Tabla de fuerza bruta y backtracking | `.\.venv\Scripts\python -m src.main demo-bt` |
| Tabla de backtracking y heurísticas | `.\.venv\Scripts\python -m src.main demo-heuristicas` |
| `reparto.csv`, `reparto_tiradas.csv`, `reparto.png` y `reparto_ucb1_histograma.png` | `.\.venv\Scripts\python -m src.main reparto` |
| `e1.csv` y `e1.png` | `.\.venv\Scripts\python -m src.main experimentos` y después `.\.venv\Scripts\python -m src.main graficas` |
| `e2.csv` y `e2.png` | `.\.venv\Scripts\python -m src.main experimentos` y después `.\.venv\Scripts\python -m src.main graficas` |
| `e3.csv` y `e3.png` | `.\.venv\Scripts\python -m src.main experimentos` y después `.\.venv\Scripts\python -m src.main graficas` |
| `e4.csv` y `e4.png` | `.\.venv\Scripts\python -m src.main experimentos` y después `.\.venv\Scripts\python -m src.main graficas` |
| `e5.csv` y `e5.png` | `.\.venv\Scripts\python -m src.main experimentos` y después `.\.venv\Scripts\python -m src.main graficas` |
| `e6.csv` y `e6.png` | `.\.venv\Scripts\python -m src.main experimentos` y después `.\.venv\Scripts\python -m src.main graficas` |
| `resumen_ajustes.csv` | `.\.venv\Scripts\python -m src.main experimentos` |
| `poda.csv` y `poda.png` | `.\.venv\Scripts\python -m src.main experimentos` y después `.\.venv\Scripts\python -m src.main graficas` |

El comando `experimentos` genera todos los CSV E1–E6, el resumen y los datos
de poda en una sola ejecución; `graficas` lee esos CSV y crea las siete
figuras. Para una comprobación más corta, sustituya el primer comando por:

```powershell
.\.venv\Scripts\python -m src.main experimentos --rapido
.\.venv\Scripts\python -m src.main graficas
```

El modo rápido usa dos repeticiones y los tres primeros tamaños
de cada serie; el completo usa cinco repeticiones.

E4 estudia el crecimiento de successive halving respecto al número
de configuraciones sin limitar las muestras y respecto al número
de instancias disponibles utilizando tamaños de 50, 150, 256,
512, 1024 y 2048.

La predicción experimental de E4 considera la reutilización de
consultas mediante caché y muestras anidadas.

E5 usa K_POR_DEFECTO al variar n0 y n0=100 al variar k.

El experimento `reparto` usa 20 repeticiones por presupuesto.
Los presupuestos utilizados son 3840, 7680, 15360, 30720 y 61440
consultas, todos múltiplos del número de configuraciones.
Esto permite comparar el reparto uniforme y UCB1 utilizando
exactamente el mismo presupuesto.

Para B=3840, 7680 y 15360 se omite successive halving con un
aviso, debido a que el presupuesto no es suficiente.

UCB1 selecciona la configuración con mayor precisión media
observada y, en caso de empate, prioriza la que tiene más
evaluaciones.

El archivo `reparto_tiradas.csv` conserva los datos del histograma
de UCB1 para B=30720. Las barras de error usan desviación
estándar poblacional.

Abra `notebooks/resultados.ipynb` en un entorno Jupyter compatible después de
generar los archivos: solo carga las tablas y figuras, no recalcula los
experimentos. La interfaz y el kernel de Jupyter no están incluidos en
`requirements.txt`.

## Interpretación de las mediciones

Una configuración es `((indice_0, ..., indice_menos_1), temperatura)`; una
parcial es la tupla de índices con `None` en las categorías libres. El oráculo
cuenta consultas nuevas por configuración, instancia y semilla; las respuestas
en caché no cuestan. Reiniciar el contador conserva la caché. El catálogo y
las instancias no deben modificarse mientras se usa un oráculo. La semilla
del constructor está reservada y no afecta las evaluaciones; estas usan la
semilla indicada en cada llamada.

La poda de backtracking solo es admisible a temperatura cero. Sus nodos
visitados incluyen los podados. La predicción de peor caso supone caché vacía
e instancias distintas. La fórmula de una pasada de coordenadas y la de
reparto uniforme representan evaluaciones sin reutilización: las consultas
reales pueden ser menores por caché. El reparto uniforme también deja sin
utilizar el resto de dividir B por el tamaño del espacio.

Successive halving emplea muestras anidadas; devuelve la precisión del ganador
en la muestra de la última ronda. Sus costos teóricos distinguen consultas
sin caché y con caché vacía inicialmente. Con `tope_n=False` se necesitan
suficientes instancias para todas las rondas. UCB1 deja de tirar un brazo
agotado y se detiene si todos se agotan.

Los reinicios de coordenadas del experimento de reparto comparten caché y se
interrumpen al agotar B; se conserva la mejor configuración cuya evaluación
se completó. Una evaluación parcial puede haber gastado las últimas consultas.
Las pendientes de E1–E6 se ajustan a medianas en escala log-log; el
coeficiente de variación se calcula entre los cocientes de esas medianas.
E3 muestra el tiempo en semilog. Los experimentos E1–E5 comparan
las consultas medidas con sus respectivas predicciones teóricas.
El experimento E6 compara las operaciones computacionales de UCB1
con la predicción B * |C|.

El archivo resumen_ajustes.csv identifica la métrica utilizada
en cada experimento y registra sus pendientes, cocientes y
coeficientes de variación. Los contadores de operaciones no son
comparables directamente entre algoritmos.En E4, aunque las consultas no dependen de n
cuando hay suficientes instancias, el tiempo y la memoria pueden depender
de n por la mezcla de instancias y las estructuras de caché.

Los algoritmos de búsqueda no llaman a `precision_real` ni a `optimo_real`.
Fuera de los experimentos, la demostración de heurísticas utiliza
`precision_real` después de la búsqueda para informar la precisión de prueba;
la calibración del simulador también usa la verdad para presentar resultados.

Para 3840 configuraciones y una muestra inicial de 2 instancias,
successive halving realiza 93696 evaluaciones sin caché y sin
tope de instancias, considerando el redondeo hacia arriba del
número de candidatos sobrevivientes.

Al utilizar caché y limitar las muestras a las 150 instancias
del problema original, el algoritmo realiza 31380 consultas
nuevas. Este costo se calcula exactamente mediante la suma
de las consultas nuevas de cada ronda.

En el descenso por coordenadas, la configuración inicial se evalúa
dentro del recorrido de la primera categoría. Cada pasada realiza
exactamente la suma de las cardinalidades de las categorías en
llamadas de evaluación.

El costo máximo sin reutilización es n0 * sum(k), donde n0 es
el tamaño de la muestra y k contiene las cardinalidades de las
categorías. Las consultas reales pueden ser menores debido a
la reutilización de resultados mediante caché.

## Estructura y módulos

```text
proyecto_ada/
  README.md
  requirements.txt
  reproducir.py
  src/
    __init__.py
    config.py
    simulador.py
    experimentos.py
    graficas.py
    main.py
    algoritmos/
      __init__.py
      backtracking.py
      successive_halving.py
      coordenadas.py
      reparto.py
      recocido.py
  tests/
    test_estructura.py
    test_simulador.py
    test_backtracking.py
    test_heuristicas.py
    test_reparto.py
    test_experimentos.py
    test_reproducir.py
  notebooks/resultados.ipynb
  resultados/
```

- `reproducir.py`: coordina la reproducción completa y comprueba sus archivos.
- `src/config.py`: categorías, tamaños, semillas y tamaño del espacio.
- `src/simulador.py`: catálogos, instancias, oráculo con presupuesto y caché,
  y funciones de verdad para evaluación experimental.
- `src/algoritmos/backtracking.py`: fuerza bruta, backtracking, cotas y
  dataclass común de resultados.
- `src/algoritmos/successive_halving.py`: selección por rondas y costo teórico.
- `src/algoritmos/coordenadas.py`: descenso por coordenadas y reinicios.
- `src/algoritmos/reparto.py`: asignación uniforme y UCB1.
- `src/algoritmos/recocido.py`: stub opcional, aún no implementado.
- `src/experimentos.py`: experimentos de reparto y crecimiento, predicciones
  y ajustes estadísticos.
- `src/graficas.py`: figuras de reparto, E1–E6 y poda a partir de CSV.
- `src/main.py`: interfaz con subcomandos y demostraciones.
- `tests/`: pruebas de estructura, simulador, algoritmos, experimentos,
  gráficas y reproducción.
- `notebooks/resultados.ipynb`: presentación de resultados existentes.
- `resultados/`: CSV y figuras generados; `.gitkeep` conserva el directorio.
