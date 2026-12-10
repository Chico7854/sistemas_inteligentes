# SEQUENCIAMENTO E ATRIBUIÇÃO DE CLUSTERS (TAREFA 4)
#
# Estratégia em duas partes:
# Parte 1 (Escolha e atribuição dos clusters entre os socorristas):
#   - Primeiro cluster de cada socorrista: escolhe o cluster elegível ainda não
#     atribuído com o maior valor médio de probabilidade de sobrevivência (sobr).
#     Socorristas aptos a todas as idades (SOC_1 e SOC_2) priorizam clusters que
#     contenham crianças (idade <= 12); socorristas restritos (SOC_3, SOC_4,
#     SOC_5) recebem exclusivamente clusters com vítimas maiores de 12 anos.
#   - Clusters subsequentes: escolhe-se o cluster elegível ainda não atribuído
#     mais próximo (menor custo de trajeto no mapa conhecido a partir da posição
#     final do cluster anterior), mantendo balanceamento de carga entre agentes
#     e minimizando a distância total percorrida.
#
# Parte 2 (Sequenciamento dentro de cada cluster):
#   - Faz uma varredura puramente voltada à minimização da distância sem repetir
#     ou cruzar trajetos, usando a matriz exata de custos de caminho mínimo no
#     mapa conhecido (mesma função de custo do A*):
#       1) Construção gulosa por Vizinho Mais Próximo (Nearest Neighbor) a partir
#          do ponto de entrada do agente no cluster.
#       2) Refinamento local 2-opt (caminho aberto com avaliação assimétrica
#          exata) para eliminar cruzamentos e desvios redundantes.

import heapq
import math
import os

from vs.constants import VS
from astar import DIRECOES


def dijkstra_para_alvos(mapa, origem, alvos, custo_reto, custo_diag):
    """Calcula o custo exato de caminho mínimo no mapa conhecido (mesmo custo
    de transição do A*) a partir de `origem` até cada célula em `alvos`.

    Retorna um dicionário {alvo: custo}. Alvos inalcançáveis recebem math.inf.
    """
    alvos_set = set(alvos)
    resultados = {a: math.inf for a in alvos_set}
    if not alvos_set:
        return resultados
    if origem not in mapa:
        return resultados

    restantes = set(alvos_set)
    if origem in restantes:
        resultados[origem] = 0.0
        restantes.remove(origem)
        if not restantes:
            return resultados

    dist = {origem: 0.0}
    heap = [(0.0, origem)]
    fechados = set()

    while heap and restantes:
        c_atual, atual = heapq.heappop(heap)
        if atual in fechados:
            continue
        fechados.add(atual)

        if atual in restantes:
            resultados[atual] = c_atual
            restantes.remove(atual)
            if not restantes:
                break

        acoes = mapa[atual][2]
        for i in range(8):
            if acoes[i] != VS.CLEAR:
                continue
            dx, dy = DIRECOES[i]
            viz = (atual[0] + dx, atual[1] + dy)
            if viz not in mapa or viz in fechados:
                continue
            dif = mapa[viz][0]
            if dif >= VS.OBST_WALL:
                continue
            passo = custo_reto if (dx == 0 or dy == 0) else custo_diag
            novo_custo = c_atual + passo * dif
            if novo_custo < dist.get(viz, math.inf):
                dist[viz] = novo_custo
                heapq.heappush(heap, (novo_custo, viz))

    return resultados


def _dist_euclidiana(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _custo_rota_aberta(ordem, custo_entrada, matriz_dist):
    """Custo total de uma sequência aberta: entrada -> ordem[0] -> ... -> ordem[-1]."""
    if not ordem:
        return 0.0
    total = custo_entrada[ordem[0]]
    for k in range(len(ordem) - 1):
        total += matriz_dist[ordem[k]][ordem[k + 1]]
    return total


def sequenciar_dentro_cluster(mapa, cluster_ids, id_para_pos, ponto_entrada,
                              custo_reto, custo_diag):
    """Parte 2: ordena as vítimas de um cluster minimizando a distância percorrida
    e evitando repetição/cruzamento de trajetos (Vizinho Mais Próximo + 2-opt).

    @param mapa: dicionário mapa.map_data {(x, y): (dif, vid, acoes)}
    @param cluster_ids: lista de IDs das vítimas do cluster
    @param id_para_pos: dicionário {vid: (x_rel, y_rel)}
    @param ponto_entrada: coordenada (x_rel, y_rel) de onde o socorrista parte
    @param custo_reto: COST_LINE do agente
    @param custo_diag: COST_DIAG do agente
    @return: (ids_ordenados, custo_entrada_mais_interno, pos_final)
    """
    n = len(cluster_ids)
    if n == 0:
        return [], 0.0, ponto_entrada

    posicoes = [id_para_pos[vid] for vid in cluster_ids]
    alvos_unicos = set(posicoes)

    # Custo exato do ponto de entrada para cada vítima do cluster
    dist_entrada_pos = dijkstra_para_alvos(
        mapa, ponto_entrada, alvos_unicos, custo_reto, custo_diag
    )
    custo_entrada = []
    for pos in posicoes:
        c = dist_entrada_pos.get(pos, math.inf)
        if math.isinf(c):
            c = _dist_euclidiana(ponto_entrada, pos) * 1000.0
        custo_entrada.append(c)

    if n == 1:
        return [cluster_ids[0]], custo_entrada[0], posicoes[0]

    # Matriz de custos exatos entre todos os pares de vítimas do cluster
    cache_dijkstra = {}
    matriz_dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        pi = posicoes[i]
        if pi not in cache_dijkstra:
            cache_dijkstra[pi] = dijkstra_para_alvos(
                mapa, pi, alvos_unicos, custo_reto, custo_diag
            )
        d_map = cache_dijkstra[pi]
        for j in range(n):
            if i == j:
                matriz_dist[i][j] = 0.0
            else:
                pj = posicoes[j]
                c = d_map.get(pj, math.inf)
                if math.isinf(c):
                    c = _dist_euclidiana(pi, pj) * 1000.0
                matriz_dist[i][j] = c

    # 1) Varredura gulosa: Vizinho Mais Próximo (Nearest Neighbor)
    nao_visitados = set(range(n))
    primeiro = min(nao_visitados, key=lambda idx: custo_entrada[idx])
    ordem = [primeiro]
    nao_visitados.remove(primeiro)

    while nao_visitados:
        atual = ordem[-1]
        proximo = min(nao_visitados, key=lambda idx: matriz_dist[atual][idx])
        ordem.append(proximo)
        nao_visitados.remove(proximo)

    # 2) Refinamento 2-opt em caminho aberto (com custo assimétrico exato)
    melhor_custo = _custo_rota_aberta(ordem, custo_entrada, matriz_dist)
    melhorou = True
    while melhorou:
        melhorou = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                candidata = ordem[:i] + ordem[i:j + 1][::-1] + ordem[j + 1:]
                c_cand = _custo_rota_aberta(candidata, custo_entrada, matriz_dist)
                if c_cand + 1e-9 < melhor_custo:
                    ordem = candidata
                    melhor_custo = c_cand
                    melhorou = True

    ids_ordenados = [cluster_ids[idx] for idx in ordem]
    pos_final = posicoes[ordem[-1]]
    return ids_ordenados, melhor_custo, pos_final


def salvar_clusters_ordenados(clusters_ordenados, output_dir="clusters"):
    """Sobrescreve os arquivos cluster_*.txt com os IDs na ordem sequenciada."""
    os.makedirs(output_dir, exist_ok=True)
    for cluster_id, ids in sorted(clusters_ordenados.items()):
        filepath = os.path.join(output_dir, f"cluster_{cluster_id}.txt")
        with open(filepath, "w", encoding="utf-8") as f:
            for vid in ids:
                f.write(f"{vid}\n")


def atribuir_e_sequenciar_clusters(mapa, df_map, clusters, rescuers_info,
                                   custo_reto, custo_diag, custo_first_aid,
                                   output_dir="clusters"):
    """Executa a Parte 1 (escolha e atribuição coordenada dos clusters) e a
    Parte 2 (varredura intra-cluster sem repetição de trajetos).

    @param mapa: dicionário mapa.map_data
    @param df_map: DataFrame gerado por montar_df_mapa + prever_tri_e_sobr
    @param clusters: lista de listas de IDs de vítimas [[v1, v2, ...], ...]
    @param rescuers_info: lista de dicts [{'name': 'SOC_1', 'pode_crianca': True}, ...]
    @param custo_reto: COST_LINE
    @param custo_diag: COST_DIAG
    @param custo_first_aid: COST_FIRST_AID
    @param output_dir: pasta para salvar cluster_*.txt ordenados
    @return: (atribuicoes_por_agente, victims_info)
        atribuicoes_por_agente: dict {rescuer_name: [ {cluster_id, ids, tem_crianca, sobr_medio}, ... ]}
        victims_info: dict {vid: {'pos': (x, y), 'idade': int, 'tri': int, 'sobr': float}}
    """
    df_v = df_map[df_map["id"] != -1]
    victims_info = {}
    id_para_pos = {}
    for _, row in df_v.iterrows():
        vid = int(row["id"])
        pos = (int(row["x_rel"]), int(row["y_rel"]))
        id_para_pos[vid] = pos
        victims_info[vid] = {
            "pos": pos,
            "idade": int(row["idade"]),
            "tri": int(row["tri"]),
            "sobr": float(row["sobr"]),
        }

    # Monta metadados de cada cluster
    clusters_meta = {}
    for idx, ids in enumerate(clusters, start=1):
        ids_validos = [int(v) for v in ids if int(v) in victims_info]
        if not ids_validos:
            continue
        idades = [victims_info[v]["idade"] for v in ids_validos]
        sobrs = [victims_info[v]["sobr"] for v in ids_validos]
        xs = [victims_info[v]["pos"][0] for v in ids_validos]
        ys = [victims_info[v]["pos"][1] for v in ids_validos]
        clusters_meta[idx] = {
            "cluster_id": idx,
            "ids": ids_validos,
            "tem_crianca": any(id_ <= 12 for id_ in idades),
            "sobr_medio": sum(sobrs) / len(sobrs),
            "centroide": (sum(xs) / len(xs), sum(ys) / len(ys)),
        }

    # Estado de planejamento de cada socorrista
    estado_agentes = {}
    atribuicoes = {}
    for info in rescuers_info:
        nome = info["name"]
        atribuicoes[nome] = []
        estado_agentes[nome] = {
            "pode_crianca": bool(info["pode_crianca"]),
            "pos_atual": (0, 0),
            "custo_acumulado": 0.0,
            "num_clusters": 0,
        }

    nao_atribuidos = set(clusters_meta.keys())
    clusters_ordenados_arq = {}

    def _atribuir_cluster_ao_agente(nome_ag, cid):
        meta = clusters_meta[cid]
        st = estado_agentes[nome_ag]
        ids_seq, custo_traj, pos_fim = sequenciar_dentro_cluster(
            mapa, meta["ids"], id_para_pos, st["pos_atual"],
            custo_reto, custo_diag
        )
        atribuicoes[nome_ag].append({
            "cluster_id": cid,
            "ids": ids_seq,
            "tem_crianca": meta["tem_crianca"],
            "sobr_medio": meta["sobr_medio"],
        })
        clusters_ordenados_arq[cid] = ids_seq
        st["pos_atual"] = pos_fim
        st["custo_acumulado"] += custo_traj + len(ids_seq) * custo_first_aid
        st["num_clusters"] += 1
        nao_atribuidos.remove(cid)

    # ------------------------------------------------------------------
    # PARTE 1 - ETAPA A: Primeiro cluster de cada socorrista
    # Critério: maior sobr médio entre os clusters elegíveis disponíveis.
    # Agentes que podem salvar crianças priorizam clusters com crianças.
    # ------------------------------------------------------------------
    agentes_crianca = [r["name"] for r in rescuers_info if r["pode_crianca"]]
    agentes_adulto = [r["name"] for r in rescuers_info if not r["pode_crianca"]]

    for nome_ag in agentes_crianca:
        cand_cri = [cid for cid in nao_atribuidos if clusters_meta[cid]["tem_crianca"]]
        candidatos = cand_cri if cand_cri else list(nao_atribuidos)
        if not candidatos:
            break
        melhor = max(
            candidatos,
            key=lambda cid: (
                clusters_meta[cid]["sobr_medio"],
                -_dist_euclidiana((0, 0), clusters_meta[cid]["centroide"]),
            ),
        )
        _atribuir_cluster_ao_agente(nome_ag, melhor)

    for nome_ag in agentes_adulto:
        candidatos = [cid for cid in nao_atribuidos if not clusters_meta[cid]["tem_crianca"]]
        if not candidatos:
            break
        melhor = max(
            candidatos,
            key=lambda cid: (
                clusters_meta[cid]["sobr_medio"],
                -_dist_euclidiana((0, 0), clusters_meta[cid]["centroide"]),
            ),
        )
        _atribuir_cluster_ao_agente(nome_ag, melhor)

    # ------------------------------------------------------------------
    # PARTE 1 - ETAPA B: Clusters subsequentes
    # Critério: cluster elegível mais próximo (menor distância real no
    # mapa conhecido a partir da posição atual do socorrista), mantendo
    # balanceamento entre agentes.
    # ------------------------------------------------------------------
    def _menor_dist_para_cluster(pos_origem, cid, dist_cache):
        return min(
            dist_cache.get(id_para_pos[v], math.inf)
            for v in clusters_meta[cid]["ids"]
        )

    while nao_atribuidos:
        restantes_cri = [cid for cid in nao_atribuidos if clusters_meta[cid]["tem_crianca"]]
        restantes_adu = [cid for cid in nao_atribuidos if not clusters_meta[cid]["tem_crianca"]]

        if restantes_cri and agentes_crianca:
            candidatos_c = restantes_cri
            agentes_elegiveis = agentes_crianca
        elif restantes_adu:
            candidatos_c = restantes_adu
            agentes_elegiveis = [r["name"] for r in rescuers_info]
        else:
            # Caso extremo: existem clusters com crianças mas nenhum agente apto
            break

        # Balanceamento: prioriza agentes com menos clusters atribuídos
        min_n = min(estado_agentes[a]["num_clusters"] for a in agentes_elegiveis)
        agentes_candidatos = [
            a for a in agentes_elegiveis
            if estado_agentes[a]["num_clusters"] == min_n
        ]

        # Alvos de todos os clusters candidatos
        todos_alvos = {
            id_para_pos[v]
            for cid in candidatos_c
            for v in clusters_meta[cid]["ids"]
        }

        melhor_par = None
        melhor_chave = None
        for nome_ag in agentes_candidatos:
            pos_orig = estado_agentes[nome_ag]["pos_atual"]
            d_cache = dijkstra_para_alvos(
                mapa, pos_orig, todos_alvos, custo_reto, custo_diag
            )
            for cid in candidatos_c:
                d_cl = _menor_dist_para_cluster(pos_orig, cid, d_cache)
                if math.isinf(d_cl):
                    d_cl = _dist_euclidiana(pos_orig, clusters_meta[cid]["centroide"]) * 1000.0
                # Minimiza distância; desempata por menor carga acumulada e maior sobr médio
                chave = (d_cl, estado_agentes[nome_ag]["custo_acumulado"], -clusters_meta[cid]["sobr_medio"])
                if melhor_chave is None or chave < melhor_chave:
                    melhor_chave = chave
                    melhor_par = (nome_ag, cid)

        if melhor_par is None:
            break
        _atribuir_cluster_ao_agente(melhor_par[0], melhor_par[1])

    # Salva os arquivos cluster_*.txt na ordem sequenciada
    if output_dir:
        salvar_clusters_ordenados(clusters_ordenados_arq, output_dir)

    return atribuicoes, victims_info
