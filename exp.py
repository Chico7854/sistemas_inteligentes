# EXPLORER AGENT
# Base: Tacla, UTFPR
#
# Estrategia de exploracao: online DFS por faixas verticais.
# O mapa e dividido em 5 faixas verticais e a EXP_i fica com a faixa i.
# Primeiro a exploradora vai ate o canto da faixa que fica na ponta
# (cima ou baixo) mais perto da base. Depois ela varre a faixa em
# zigue-zague, uma linha por vez, ate a outra ponta.
# Se uma parede cortar a faixa, ela sai da faixa so para contornar e volta.
# Ela so le os sinais vitais das vitimas da propria faixa.
# Antes de cada passo ela confere se ainda da tempo de voltar para a base.

import math
from collections import deque

from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map
from astar import astar

NUM_FAIXAS = 5
DIFICULDADE_MAX = 3.0
MIN_REGIAO = 3          # regioes desconhecidas menores que isso sao ignoradas


class Explorer(AbstAgent):
    def __init__(self, env, config_file, resc, num_faixas=NUM_FAIXAS):
        """
        @param env: a reference to the environment
        @param config_file: the absolute path to the explorer's config file
        @param resc: a reference to the rescuer agent to invoke when exploration finishes
        @param num_faixas: total number of vertical strips (number of explorers)
        """
        super().__init__(env, config_file)
        self.set_state(VS.ACTIVE)
        self.resc = resc
        self.num_faixas = max(1, int(num_faixas))
        self.x = 0                 # posicao atual, relativa a base
        self.y = 0
        self.map = Map()
        self.victims = {}          # seq: ((x, y), [sinais vitais])

        self.visitadas = []        # celulas na ordem em que foram visitadas
        self.paredes = set()       # paredes que ela ja viu
        self.custo_volta = {(0, 0): 0.0}   # custo maximo para voltar de cada celula
        self.caminho = []          # passos que ela ainda vai dar (vindos do A*)
        self.voltando = False

        self.calcula_faixa()
        self.visita_celula((0, 0), 1.0)

        # comeca indo ate o canto da faixa
        self.modo = "ida"
        self.alvo = None
        self.escolhe_alvo()

    def calcula_faixa(self):
        """ Calcula os limites da faixa desta exploradora.
        Tudo fica em coordenadas relativas a base, que e (0, 0). """
        config = self.get_env().dic
        largura_mapa = config["GRID_WIDTH"]
        altura_mapa = config["GRID_HEIGHT"]
        base_x, base_y = config["BASE"]

        # EXP_1 fica com a faixa 0, EXP_2 com a faixa 1, ...
        num = int(self.NAME.split("_")[1]) - 1
        largura = max(1, largura_mapa // self.num_faixas)
        inicio = min(num * largura, largura_mapa - 1)
        fim = min(inicio + largura - 1, largura_mapa - 1)
        if num == self.num_faixas - 1:
            fim = largura_mapa - 1   # a ultima faixa fica com o que sobrar

        self.faixa_min = inicio - base_x
        self.faixa_max = fim - base_x
        self.mapa_xmin = -base_x
        self.mapa_xmax = largura_mapa - 1 - base_x
        self.mapa_ymin = -base_y
        self.mapa_ymax = altura_mapa - 1 - base_y

        # comeca pela ponta mais perto da base
        # (lembrando que y cresce para baixo)
        if self.mapa_ymax <= base_y:
            self.linha_inicial = self.mapa_ymax   # varre de baixo pra cima
            self.avanco = -1
        else:
            self.linha_inicial = self.mapa_ymin   # varre de cima pra baixo
            self.avanco = 1

        # coluna da faixa mais perto da base
        self.coluna_inicial = min(max(0, self.faixa_min), self.faixa_max)

        # sentido do zigue-zague no comeco: se afastando da base
        if self.coluna_inicial == self.faixa_max and self.faixa_min < 0:
            self.sentido_inicial = -1
        else:
            self.sentido_inicial = 1
        self.sentido = self.sentido_inicial

    def na_faixa(self, celula):
        return self.faixa_min <= celula[0] <= self.faixa_max

    def no_mapa(self, celula):
        x, y = celula
        return self.mapa_xmin <= x <= self.mapa_xmax and self.mapa_ymin <= y <= self.mapa_ymax

    def custo_passo(self, dx, dy):
        if dx == 0 or dy == 0:
            return self.COST_LINE
        return self.COST_DIAG

    def visita_celula(self, celula, dificuldade):
        """ Guarda a celula no mapa na primeira vez que passa por ela.
        Se tiver vitima e a celula for da faixa, le os sinais vitais. """
        acoes = self.check_walls_and_lim()
        for i in range(8):
            if acoes[i] == VS.WALL:
                dx, dy = Explorer.AC_INCR[i]
                self.paredes.add((celula[0] + dx, celula[1] + dy))

        seq = self.check_for_victim()
        if seq != VS.NO_VICTIM and self.na_faixa(celula) and seq not in self.victims:
            sinais = self.read_vital_signals()
            if sinais != VS.TIME_EXCEEDED:
                self.victims[seq] = (celula, sinais)

        self.map.add(celula, dificuldade, seq, acoes)
        self.visitadas.append(celula)

    def vizinhos_novos(self, celula, so_faixa):
        """ Retorna os passos (dx, dy) para os vizinhos livres que ainda
        nao foram visitados. """
        acoes = self.map.get(celula)[2]
        passos = []
        for i in range(8):
            dx, dy = Explorer.AC_INCR[i]
            vizinho = (celula[0] + dx, celula[1] + dy)
            if acoes[i] != VS.CLEAR or self.map.in_map(vizinho):
                continue
            if so_faixa and not self.na_faixa(vizinho):
                continue
            passos.append((dx, dy))
        return passos

    def proximo_varredura(self):
        """ Proximo passo da varredura dentro da faixa.
        Retorna uma lista de passos, ou None se acabou a faixa. """
        atual = (self.x, self.y)
        livres = self.vizinhos_novos(atual, so_faixa=True)

        # ordem do DFS: primeiro continua na linha, depois troca de linha,
        # e as diagonais ficam por ultimo
        s = self.sentido
        a = self.avanco
        ordem = [(s, 0), (-s, 0), (0, a), (0, -a), (s, a), (-s, a), (s, -a), (-s, -a)]
        for passo in ordem:
            if passo in livres:
                return [passo]

        # beco sem saida: volta (pelo A*) para a ultima celula visitada
        # que ainda tem vizinho novo na faixa
        for celula in reversed(self.visitadas):
            if self.na_faixa(celula) and self.vizinhos_novos(celula, True):
                caminho, custo = astar(self.map.map_data, atual, celula,
                                       self.COST_LINE, self.COST_DIAG)
                if caminho:
                    return caminho
        return None

    def proximo_guiado(self):
        """ DFS guiado: vai para o vizinho novo mais perto do alvo.
        Se o melhor vizinho novo for de outra celula ja visitada,
        vai ate ela pelo A* antes. """
        atual = (self.x, self.y)
        melhor_passo = None
        melhor_celula = None
        menor_dist = None

        for celula in reversed(self.visitadas):
            for dx, dy in self.vizinhos_novos(celula, so_faixa=False):
                vizinho = (celula[0] + dx, celula[1] + dy)
                dist = math.hypot(vizinho[0] - self.alvo[0], vizinho[1] - self.alvo[1])
                # no empate prefere a celula atual e o passo reto
                if celula != atual:
                    dist += 0.5
                if dx != 0 and dy != 0:
                    dist += 0.01
                if menor_dist is None or dist < menor_dist:
                    menor_dist = dist
                    melhor_passo = (dx, dy)
                    melhor_celula = celula

        if melhor_passo is None:
            return None
        if melhor_celula == atual:
            return [melhor_passo]
        caminho, custo = astar(self.map.map_data, atual, melhor_celula,
                               self.COST_LINE, self.COST_DIAG)
        if caminho is None:
            return None
        return caminho + [melhor_passo]

    def escolhe_alvo(self):
        """ Na ida, o alvo e o canto da faixa.
        No contorno, o alvo e a celula da faixa ainda nao visitada mais perto,
        desde que ela nao esteja fechada por paredes que ja foram vistas. """
        if self.modo == "ida":
            linha = []
            for x in range(self.faixa_min, self.faixa_max + 1):
                if (x, self.linha_inicial) not in self.paredes:
                    linha.append((x, self.linha_inicial))
            linha.sort(key=lambda c: abs(c[0] - self.coluna_inicial))
            if linha:
                self.alvo = linha[0]
            else:
                self.alvo = None
            return

        # guarda quantas paredes ela conhecia quando escolheu o alvo
        self.paredes_no_alvo = len(self.paredes)

        # busca em largura saindo das celulas visitadas e passando por tudo
        # que nao e parede conhecida
        vistas = set(self.visitadas)
        fila = deque(self.visitadas)
        candidatas = []
        while fila:
            celula = fila.popleft()
            for i in range(8):
                dx, dy = Explorer.AC_INCR[i]
                vizinho = (celula[0] + dx, celula[1] + dy)
                if vizinho in vistas or vizinho in self.paredes or not self.no_mapa(vizinho):
                    continue
                vistas.add(vizinho)
                fila.append(vizinho)
                if self.na_faixa(vizinho):
                    candidatas.append(vizinho)

        # junta as candidatas em regioes. Regiao pequena normalmente e o
        # meio de uma parede grossa, entao vai primeiro para a maior regiao
        regioes = self.separa_regioes(candidatas)
        regioes = [r for r in regioes if len(r) >= MIN_REGIAO]
        if not regioes:
            self.alvo = None
            return
        maior = max(regioes, key=len)
        maior.sort(key=lambda c: math.hypot(c[0] - self.x, c[1] - self.y))
        self.alvo = maior[0]

    def separa_regioes(self, celulas):
        """ Separa as celulas em grupos de celulas vizinhas. """
        restantes = set(celulas)
        regioes = []
        while restantes:
            primeira = restantes.pop()
            regiao = [primeira]
            fila = deque([primeira])
            while fila:
                celula = fila.popleft()
                for dx, dy in Explorer.AC_INCR.values():
                    vizinho = (celula[0] + dx, celula[1] + dy)
                    if vizinho in restantes:
                        restantes.remove(vizinho)
                        regiao.append(vizinho)
                        fila.append(vizinho)
            regioes.append(regiao)
        return regioes

    def planeja(self):
        """ Retorna os proximos passos da exploracao,
        ou None se nao tem mais nada para explorar. """
        atual = (self.x, self.y)
        while True:
            if self.modo == "ida":
                chegou = self.na_faixa(atual) and atual[1] == self.linha_inicial
                if self.alvo is None or chegou:
                    self.modo = "varredura"
                    self.sentido = self.sentido_inicial
                    continue
                if self.alvo in self.paredes:
                    self.escolhe_alvo()
                    continue
                passos = self.proximo_guiado()
                if passos is None:
                    # nao achou caminho ate o canto, entao varre daqui mesmo
                    self.modo = "varredura"
                    self.sentido = self.sentido_inicial
                    continue
                return passos

            if self.modo == "varredura":
                passos = self.proximo_varredura()
                if passos is not None:
                    return passos
                # acabou o que dava pra alcancar por dentro da faixa
                self.modo = "contorno"
                self.escolhe_alvo()
                continue

            # modo contorno: se achou parte nova da faixa, volta a varrer
            passos = self.proximo_varredura()
            if passos is not None:
                self.modo = "varredura"
                return passos
            if self.alvo is None:
                return None
            # se apareceu parede nova, o alvo pode ter ficado fechado
            # (sem caminho ate ele), entao escolhe de novo
            if (self.alvo in self.paredes or self.map.in_map(self.alvo) or
                    len(self.paredes) != self.paredes_no_alvo):
                self.escolhe_alvo()
                continue
            return self.proximo_guiado()

    def calcula_volta(self, celula):
        """ Custo exato para voltar da celula ate a base, usando o A*. """
        caminho, custo = astar(self.map.map_data, celula, (0, 0),
                               self.COST_LINE, self.COST_DIAG)
        self.custo_volta[celula] = custo
        return custo

    def da_tempo(self):
        """ So continua explorando se o tempo cobre o pior proximo passo,
        uma leitura de vitima, voltar para a celula atual e a volta pelo A*. """
        atual = (self.x, self.y)
        dificuldade_atual = self.map.get(atual)[0]
        margem = (self.COST_DIAG * DIFICULDADE_MAX + self.COST_READ +
                  self.COST_DIAG * dificuldade_atual)
        tempo = self.get_rtime()

        # custo_volta e um valor maximo; se ja cabe, nem precisa rodar o A*
        if tempo - margem >= self.custo_volta[atual]:
            return True
        return tempo - margem >= self.calcula_volta(atual)

    def comeca_volta(self):
        self.voltando = True
        self.caminho, custo = astar(self.map.map_data, (self.x, self.y), (0, 0),
                                    self.COST_LINE, self.COST_DIAG)

    def anda(self, dx, dy):
        """ Da um passo e atualiza o mapa. """
        anterior = (self.x, self.y)
        tempo_antes = self.get_rtime()
        resultado = self.walk(dx, dy)
        tempo_depois = self.get_rtime()

        if resultado == VS.BUMPED:
            self.paredes.add((anterior[0] + dx, anterior[1] + dy))
            self.caminho = []
            return
        if resultado != VS.EXECUTED:
            return

        self.x += dx
        self.y += dy
        atual = (self.x, self.y)
        passo = self.custo_passo(dx, dy)

        if not self.map.in_map(atual):
            dificuldade = (tempo_antes - tempo_depois) / passo
            self.visita_celula(atual, dificuldade)
            if dy == 0:
                self.sentido = dx

        # atualiza o custo maximo de volta: da pra voltar pela celula anterior
        volta = self.custo_volta[anterior] + passo * self.map.get(anterior)[0]
        if volta < self.custo_volta.get(atual, math.inf):
            self.custo_volta[atual] = volta
        volta = self.custo_volta[atual] + passo * self.map.get(atual)[0]
        if volta < self.custo_volta[anterior]:
            self.custo_volta[anterior] = volta

    def deliberate(self) -> bool:
        """ O simulador chama este metodo a cada ciclo. Da um passo por vez. """
        if self.voltando:
            if not self.caminho:
                print(f"{self.NAME}: tempo restante {self.get_rtime():.1f}, "
                      f"{len(self.victims)} vítimas, invocando o socorrista MESTRE")
                self.resc.merge_maps(self.NAME, self.map, self.victims)
                return False
            dx, dy = self.caminho.pop(0)
            self.anda(dx, dy)
            return True

        if not self.da_tempo():
            self.comeca_volta()
            return True

        if not self.caminho:
            passos = self.planeja()
            if passos is None:
                print(f"{self.NAME}: faixa terminada")
                self.comeca_volta()
                return True
            self.caminho = passos

        dx, dy = self.caminho.pop(0)
        self.anda(dx, dy)
        return True
