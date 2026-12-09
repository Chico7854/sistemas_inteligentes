# A* para achar o caminho mais barato entre duas celulas do mapa conhecido.
# Usado pelos exploradores (para voltar para a base) e pelos socorristas.
#
# g(n) = soma do custo de cada passo, que e o custo do movimento
#        (reto ou diagonal) vezes a dificuldade da celula onde o agente entra.
# h(n) = distancia em linha reta ate o objetivo vezes a menor dificuldade
#        do mapa. Assim a heuristica nunca passa do custo real.

import heapq
import math

from vs.constants import VS

# mesma ordem das direcoes do check_walls_and_lim
DIRECOES = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)]


def menor_dificuldade(mapa):
    menor = VS.OBST_WALL
    for dificuldade, vitima, acoes in mapa.values():
        if dificuldade < menor:
            menor = dificuldade
    return menor


def astar(mapa, inicio, objetivo, custo_reto, custo_diag, menor_dif=None):
    """ Recebe o dicionario do mapa, (x, y) -> (dificuldade, vitima, acoes).
    Retorna a lista de passos (dx, dy) e o custo total.
    Se nao tiver caminho, retorna None e infinito. """
    if inicio == objetivo:
        return [], 0.0
    if objetivo not in mapa:
        return None, math.inf
    if menor_dif is None:
        menor_dif = menor_dificuldade(mapa)

    def heuristica(celula):
        distancia = math.hypot(celula[0] - objetivo[0], celula[1] - objetivo[1])
        return distancia * menor_dif

    custo = {inicio: 0.0}
    veio_de = {inicio: None}   # celula -> (celula anterior, passo dado)
    abertos = [(heuristica(inicio), inicio)]
    fechados = set()

    while abertos:
        f, atual = heapq.heappop(abertos)
        if atual == objetivo:
            break
        if atual in fechados:
            continue
        fechados.add(atual)

        acoes = mapa[atual][2]
        for i in range(8):
            if acoes[i] != VS.CLEAR:
                continue
            dx, dy = DIRECOES[i]
            vizinho = (atual[0] + dx, atual[1] + dy)
            # so anda por celulas que ja estao no mapa
            if vizinho not in mapa or vizinho in fechados:
                continue
            dificuldade = mapa[vizinho][0]
            if dificuldade >= VS.OBST_WALL:
                continue

            if dx == 0 or dy == 0:
                passo = custo_reto
            else:
                passo = custo_diag
            novo_custo = custo[atual] + passo * dificuldade

            if vizinho not in custo or novo_custo < custo[vizinho]:
                custo[vizinho] = novo_custo
                veio_de[vizinho] = (atual, (dx, dy))
                heapq.heappush(abertos, (novo_custo + heuristica(vizinho), vizinho))

    if objetivo not in veio_de:
        return None, math.inf

    # monta o caminho de tras pra frente
    caminho = []
    celula = objetivo
    while veio_de[celula] is not None:
        anterior, passo = veio_de[celula]
        caminho.append(passo)
        celula = anterior
    caminho.reverse()
    return caminho, custo[objetivo]
