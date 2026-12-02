"""Catálogos, instancias y oráculo sintéticos basados en máscaras de bits.

Una configuración es ``((indice_0, ..., indice_menos_1), temperatura)``. Una
configuración parcial es solo la tupla de índices, con ``None`` para las
categorías libres; su cota se calcula siempre a temperatura cero.
"""

from dataclasses import dataclass
from itertools import combinations, product
from math import isfinite
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from .config import CATEGORIAS, K_POR_DEFECTO, N_BUSQUEDA, SEMILLA_GLOBAL, tamano_espacio

Indices: TypeAlias = tuple[int, ...]
IndicesParciales: TypeAlias = tuple[int | None, ...]
Configuracion: TypeAlias = tuple[Indices, float]
ParOpciones: TypeAlias = tuple[int, int, int, int]
Detalle: TypeAlias = NDArray[np.int64]


@dataclass(frozen=True)
class Opcion:
    """Opción de una categoría con sus máscaras de rotura y apoyo."""

    categoria: str
    indice: int
    rompe: int
    apoya: int
    limpia: bool


@dataclass(frozen=True)
class Instancia:
    """Conjunto de reglas y subconjunto de reglas difíciles."""

    id: int
    reglas: int
    dificiles: int


@dataclass
class Catalogo:
    """Opciones e interacciones; las claves de pares usan índices de categoría."""

    opciones: list[list[Opcion]]
    conflictos: dict[ParOpciones, int]
    sinergias: dict[ParOpciones, int]
    k: tuple[int, ...]


class PresupuestoAgotado(RuntimeError):
    """No quedan consultas suficientes para completar la evaluación."""


def _mascara(familias: NDArray[np.integer]) -> int:
    """Combina los índices de familia en una máscara."""
    resultado = 0
    for familia in familias:
        resultado |= 1 << int(familia)
    return resultado


def generar_catalogo(
    k: tuple[int, ...] = K_POR_DEFECTO,
    num_familias: int = 12,
    num_conflictos: int = 8,
    num_sinergias: int = 8,
    semilla: int = SEMILLA_GLOBAL,
) -> Catalogo:
    """Genera un catálogo reproducible con zonas solapadas e interacciones."""
    if len(k) < 3 or any(tamano < 2 for tamano in k):
        raise ValueError("k debe contener al menos 3 categorías con 2 opciones cada una.")
    if num_familias < 6:
        raise ValueError("Se necesitan al menos 6 familias para construir las zonas.")
    if num_conflictos < 0 or num_sinergias < 3:
        raise ValueError("Se necesitan al menos 3 sinergias y cero o más conflictos.")

    rng = np.random.default_rng(semilla)
    familias = np.arange(num_familias)
    zonas: list[NDArray[np.int64]] = []
    for _ in k:
        if not zonas:
            tamanos = [tamano for tamano in (4, 5) if num_familias - tamano >= 2]
            zona = rng.choice(familias, size=int(rng.choice(tamanos)), replace=False)
        else:
            anterior = zonas[-1]
            fuera = np.setdiff1d(familias, anterior)
            posibilidades = [
                (tamano, solapamiento)
                for tamano in (4, 5)
                for solapamiento in (1, 2)
                if tamano - solapamiento <= len(fuera)
            ]
            tamano, solapamiento = posibilidades[int(rng.integers(len(posibilidades)))]
            zona = np.concatenate(
                (
                    rng.choice(anterior, size=solapamiento, replace=False),
                    rng.choice(fuera, size=tamano - solapamiento, replace=False),
                )
            )
        zonas.append(zona)

    opciones: list[list[Opcion]] = []
    categorias = [
        CATEGORIAS[i] if i < len(CATEGORIAS) else f"categoria_{i}"
        for i in range(len(k))
    ]
    for categoria, tamano, zona in zip(categorias, k, zonas):
        limpia = int(rng.integers(tamano))
        opciones_categoria = []
        for indice in range(tamano):
            es_limpia = indice == limpia
            num_rotas = 0 if es_limpia else int(rng.integers(1, 4))
            num_apoyos = int(rng.integers(1 if es_limpia else 0, 3))
            opciones_categoria.append(
                Opcion(
                    categoria=categoria,
                    indice=indice,
                    rompe=_mascara(rng.choice(zona, size=num_rotas, replace=False)),
                    apoya=_mascara(rng.choice(familias, size=num_apoyos, replace=False)),
                    limpia=es_limpia,
                )
            )
        opciones.append(opciones_categoria)

    pares = [
        (a, ia, b, ib)
        for a, b in combinations(range(len(k)), 2)
        for ia in range(k[a])
        for ib in range(k[b])
    ]
    pares_no_limpios = [
        par for par in pares
        if not opciones[par[0]][par[1]].limpia and not opciones[par[2]][par[3]].limpia
    ]
    if num_conflictos > len(pares) or num_sinergias > len(pares):
        raise ValueError("Hay más interacciones solicitadas que pares de opciones.")

    def elegir_pares(candidatos: list[ParOpciones], cantidad: int) -> list[ParOpciones]:
        indices = rng.choice(len(candidatos), size=cantidad, replace=False)
        return [candidatos[int(indice)] for indice in indices]

    conflictos = {
        par: _mascara(rng.choice(familias, size=1, replace=False))
        for par in elegir_pares(pares, num_conflictos)
    }
    elegidos = elegir_pares(pares_no_limpios, 3)
    conjunto_elegidos = set(elegidos)
    restantes = [par for par in pares if par not in conjunto_elegidos]
    elegidos.extend(elegir_pares(restantes, num_sinergias - 3))
    sinergias = {
        par: _mascara(rng.choice(familias, size=1, replace=False))
        for par in elegidos
    }
    return Catalogo(opciones, conflictos, sinergias, tuple(k))


def generar_instancias(
    n: int,
    num_familias: int = 12,
    prob_dificil: float = 0.35,
    semilla: int = SEMILLA_GLOBAL,
) -> list[Instancia]:
    """Genera instancias independientes según la distribución de reglas indicada."""
    if n < 0 or num_familias < 5:
        raise ValueError("n debe ser no negativo y debe haber al menos 5 familias.")
    if not 0 <= prob_dificil <= 1:
        raise ValueError("prob_dificil debe estar entre 0 y 1.")
    rng = np.random.default_rng(semilla)
    instancias = []
    for identificador in range(n):
        cantidad = int(rng.choice(np.arange(1, 6), p=(0.15, 0.35, 0.30, 0.15, 0.05)))
        reglas = rng.choice(num_familias, size=cantidad, replace=False)
        dificiles = reglas[rng.random(cantidad) < prob_dificil]
        instancias.append(Instancia(identificador, _mascara(reglas), _mascara(dificiles)))
    return instancias


def _validar_indices(catalogo: Catalogo, indices: IndicesParciales, parcial: bool) -> None:
    """Comprueba que los índices correspondan a las categorías del catálogo."""
    if len(indices) != len(catalogo.k):
        raise ValueError("La configuración debe tener un índice por categoría.")
    for indice, tamano in zip(indices, catalogo.k):
        if indice is None and parcial:
            continue
        if not isinstance(indice, int) or isinstance(indice, bool) or not 0 <= indice < tamano:
            raise ValueError("Índice de opción inválido.")


def _validar_temperatura(temperatura: float) -> None:
    """Comprueba que la temperatura sea una probabilidad normalizada."""
    if not isfinite(temperatura) or not 0 <= temperatura <= 1:
        raise ValueError("La temperatura debe estar entre 0 y 1.")


def _mascaras(
    catalogo: Catalogo, indices: IndicesParciales, optimista: bool = False
) -> tuple[int, int]:
    """Calcula roturas y apoyos activos u optimistas para una configuración."""
    rotas = 0
    apoyadas = 0
    for categoria, indice in enumerate(indices):
        if indice is None:
            if optimista:
                for opcion in catalogo.opciones[categoria]:
                    apoyadas |= opcion.apoya
        else:
            opcion = catalogo.opciones[categoria][indice]
            rotas |= opcion.rompe
            apoyadas |= opcion.apoya
    for (a, ia, b, ib), mascara in catalogo.conflictos.items():
        if indices[a] == ia and indices[b] == ib:
            rotas |= mascara
    for (a, ia, b, ib), mascara in catalogo.sinergias.items():
        if (indices[a] == ia or (optimista and indices[a] is None)) and (
            indices[b] == ib or (optimista and indices[b] is None)
        ):
            apoyadas |= mascara
    return rotas, apoyadas


def _probabilidad(instancia: Instancia, rotas: int, apoyadas: int, temperatura: float) -> float:
    """Calcula la probabilidad exacta de acierto para una instancia."""
    if instancia.reglas & rotas:
        return 0.0
    sin_apoyo = (instancia.dificiles & ~apoyadas).bit_count()
    return (1.0 - 0.15 * temperatura) * (0.5 * temperatura) ** sin_apoyo


class Oraculo:
    """Evalúa configuraciones y cotas con caché y presupuesto de consultas.

    No se deben modificar el catálogo ni las instancias durante su uso. Reiniciar
    el contador conserva la caché; el presupuesto se aplica al contador actual.
    La semilla del constructor queda reservada; las evaluaciones aleatorias
    utilizan exclusivamente la semilla proporcionada en cada llamada.
    """

    def __init__(
        self,
        catalogo: Catalogo,
        instancias: list[Instancia],
        presupuesto: int | None = None,
        semilla: int = 0,
    ) -> None:
        if presupuesto is not None and presupuesto < 0:
            raise ValueError("El presupuesto no puede ser negativo.")
        if len({instancia.id for instancia in instancias}) != len(instancias):
            raise ValueError("Los identificadores de instancia deben ser únicos.")
        self.catalogo = catalogo
        self.instancias = {instancia.id: instancia for instancia in instancias}
        self._lista_instancias = list(instancias)
        self._posiciones = {instancia.id: posicion for posicion, instancia in enumerate(instancias)}
        self._mascaras_64 = all(
            0 <= mascara < 2**64
            for instancia in instancias for mascara in (instancia.reglas, instancia.dificiles)
        )
        tipo_mascara = np.uint64 if self._mascaras_64 else object
        self._reglas = np.asarray([instancia.reglas for instancia in instancias], dtype=tipo_mascara)
        self._dificiles = np.asarray([instancia.dificiles for instancia in instancias], dtype=tipo_mascara)
        self.presupuesto = presupuesto
        self.semilla = semilla
        self.consultas = 0
        self.historial: list[tuple[int, float]] = []
        self._cache: dict[tuple[IndicesParciales, float, int], NDArray[np.int8]] = {}

    def _evaluar(
        self, indices: IndicesParciales, temperatura: float, ids: list[int],
        semilla: int, optimista: bool,
    ) -> Detalle:
        _validar_indices(self.catalogo, indices, parcial=optimista)
        _validar_temperatura(temperatura)
        if not ids:
            raise ValueError("Se necesita al menos una instancia.")
        try:
            posiciones = np.fromiter(
                (self._posiciones[identificador] for identificador in ids),
                dtype=np.intp, count=len(ids),
            )
        except KeyError as error:
            raise ValueError("Se ha solicitado una instancia desconocida.") from error
        clave = (indices, temperatura, semilla)
        cache = self._cache.get(clave)
        if cache is None:
            faltantes = np.unique(posiciones)
        else:
            faltantes = np.unique(posiciones[cache[posiciones] == -1])
        if self.presupuesto is not None and self.consultas + len(faltantes) > self.presupuesto:
            raise PresupuestoAgotado("El presupuesto no alcanza para esta evaluación.")

        if cache is None:
            cache = np.full(len(self._lista_instancias), -1, dtype=np.int8)
            self._cache[clave] = cache
        if len(faltantes):
            rotas, apoyadas = _mascaras(self.catalogo, indices, optimista)
            if temperatura == 0 and len(faltantes) > 1:
                reglas = self._reglas[faltantes]
                dificiles = self._dificiles[faltantes]
                if self._mascaras_64:
                    rotas_np = np.uint64(rotas & (2**64 - 1))
                    apoyadas_np = np.uint64(apoyadas & (2**64 - 1))
                else:
                    rotas_np = rotas
                    apoyadas_np = apoyadas
                cache[faltantes] = ((reglas & rotas_np) == 0) & (
                    (dificiles & apoyadas_np) == dificiles
                )
            else:
                for posicion in faltantes:
                    instancia = self._lista_instancias[int(posicion)]
                    if temperatura == 0:
                        cache[posicion] = int(_probabilidad(instancia, rotas, apoyadas, 0.0))
                        continue
                    if instancia.reglas & rotas:
                        cache[posicion] = 0
                        continue
                    rng = np.random.default_rng(
                        hash(((indices, temperatura), instancia.id, semilla))
                        % (1 << 64)
                    )
                    cantidad = (instancia.dificiles & ~apoyadas).bit_count()
                    pasan_dificiles = np.all(rng.random(cantidad) < 0.5 * temperatura)
                    falla_aleatoria = rng.random() < 0.15 * temperatura
                    cache[posicion] = int(pasan_dificiles and not falla_aleatoria)
            self.consultas += len(faltantes)
        detalle = cache[posiciones].astype(np.int64)
        self.historial.append((self.consultas, float(np.mean(detalle))))
        return detalle

    def evaluar(
        self, config: Configuracion, ids_instancias: list[int], semilla: int = 1
    ) -> float:
        """Devuelve la precisión observada y cobra solo las consultas no cacheadas."""
        return float(np.mean(self.evaluar_detalle(config, ids_instancias, semilla)))

    def evaluar_detalle(
        self, config: Configuracion, ids: list[int], semilla: int = 1
    ) -> Detalle:
        """Devuelve un acierto binario por instancia, en el orden solicitado."""
        indices, temperatura = config
        return self._evaluar(indices, temperatura, ids, semilla, optimista=False)

    def cota_superior(self, config_parcial: IndicesParciales, ids: list[int]) -> float:
        """Calcula una cota optimista sin consumir consultas ni presupuesto."""
        _validar_indices(self.catalogo, config_parcial, parcial=True)

        if not ids:
            raise ValueError("Se necesita al menos una instancia.")

        try:
            instancias = [self.instancias[identificador] for identificador in ids]
        except KeyError as error:
            raise ValueError("Se ha solicitado una instancia desconocida.") from error

        rotas, apoyadas = _mascaras(
            self.catalogo, config_parcial, optimista=True
        )

        aciertos = [
            not (instancia.reglas & rotas)
            and (instancia.dificiles & apoyadas) == instancia.dificiles
            for instancia in instancias
        ]
        
        return float(np.mean(aciertos))

    def reiniciar_contador(self) -> None:
        """Reinicia el contador y el historial, conservando las respuestas cacheadas."""
        self.consultas = 0
        self.historial.clear()


def precision_real(
    catalogo: Catalogo, instancias: list[Instancia], config: Configuracion
) -> float:
    """Devuelve la precisión esperada exacta sin consumir consultas del oráculo."""
    if not instancias:
        raise ValueError("Se necesita al menos una instancia.")
    indices, temperatura = config
    _validar_indices(catalogo, indices, parcial=False)
    _validar_temperatura(temperatura)
    rotas, apoyadas = _mascaras(catalogo, indices)
    return float(np.mean([
        _probabilidad(instancia, rotas, apoyadas, temperatura) for instancia in instancias
    ]))


def _precisiones_configuraciones(
    catalogo: Catalogo, instancias: list[Instancia]
) -> tuple[list[Indices], NDArray[np.float64]]:
    """Evalúa vectorizadamente todo el espacio a temperatura cero."""
    if not instancias:
        raise ValueError("Se necesita al menos una instancia.")
    configuraciones = list(product(*(range(tamano) for tamano in catalogo.k)))
    mascaras = [_mascaras(catalogo, indices) for indices in configuraciones]
    # Los enteros de Python permiten máscaras de más de 64 familias.
    rotas = np.asarray([par[0] for par in mascaras], dtype=object)[:, np.newaxis]
    apoyadas = np.asarray([par[1] for par in mascaras], dtype=object)[:, np.newaxis]
    reglas = np.asarray([instancia.reglas for instancia in instancias], dtype=object)
    dificiles = np.asarray([instancia.dificiles for instancia in instancias], dtype=object)
    aciertos = ((reglas & rotas) == 0) & ((dificiles & apoyadas) == dificiles)
    return configuraciones, np.asarray(np.mean(aciertos, axis=1), dtype=np.float64)


def optimo_real(
    catalogo: Catalogo, instancias: list[Instancia]
) -> tuple[Configuracion, float]:
    """Busca el óptimo exacto del espacio de opciones a temperatura cero."""
    configuraciones, precisiones = _precisiones_configuraciones(catalogo, instancias)
    mejor = int(np.argmax(precisiones))
    return (configuraciones[mejor], 0.0), float(precisiones[mejor])


def _calibracion() -> None:
    """Imprime las estadísticas de calibración del catálogo predeterminado."""
    catalogo = generar_catalogo(semilla=SEMILLA_GLOBAL)
    instancias = generar_instancias(N_BUSQUEDA, semilla=SEMILLA_GLOBAL)
    configuraciones, precisiones = _precisiones_configuraciones(catalogo, instancias)
    mejor = int(np.argmax(precisiones))
    limpias = tuple(next(op.indice for op in categoria if op.limpia) for categoria in catalogo.opciones)
    print(f"|C|: {tamano_espacio(catalogo.k)}")
    print(f"Mediana: {np.median(precisiones):.2%}")
    print(f"Percentil 90: {np.percentile(precisiones, 90):.2%}")
    print(f"Óptimo: {(configuraciones[mejor], 0.0)}; precisión: {precisiones[mejor]:.2%}")
    print(f"Todas limpias: {(limpias, 0.0)}; precisión: {precision_real(catalogo, instancias, (limpias, 0.0)):.2%}")


if __name__ == "__main__":
    _calibracion()
