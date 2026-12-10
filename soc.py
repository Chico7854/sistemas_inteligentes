##  RESCUER AGENT
### Base: Tacla (UTFPR)
### Integração completa:
###   - Fusão de mapas e previsão de triagem (tri) e sobrevivência (sobr)
###   - Clusterização com K-Means (k configurável, padrão 11)
###   - Tarefa 4: Atribuição coordenada e sequenciamento (sequenciamento.py)
###   - Tarefa 5: Planejamento e execução do socorro com A*, interrupção segura
###               por limite de tempo e retorno garantido à base

import glob
import os

from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map
from astar import astar, menor_dificuldade
from sequenciamento import atribuir_e_sequenciar_clusters


class Rescuer(AbstAgent):
    def __init__(self, env, config_file, pode_crianca=None, num_explorers=5,
                 num_clusters=11, models_dir="./models", clusters_dir="clusters",
                 draw_map=False):
        """
        @param env: referência para a instância do ambiente (Env)
        @param config_file: caminho absoluto para o arquivo de cfg do socorrista
        @param pode_crianca: True se salva todas as idades; False se apenas > 12 anos.
                             Se None, infere pelo nome (SOC_1 e SOC_2 -> True).
        @param num_explorers: quantidade de exploradores aguardados pelo mestre
        @param num_clusters: número de clusters k para o K-Means
        @param models_dir: pasta contendo modelo_tri.joblib e modelo_sobr.joblib
        @param clusters_dir: pasta de saída para os arquivos cluster_*.txt
        @param draw_map: se True, imprime o mapa ASCII no terminal após fusão
        """
        super().__init__(env, config_file)

        # Infere permissão etária padrão caso não seja passada explicitamente
        if pode_crianca is None:
            try:
                num_ag = int(self.NAME.split("_")[1])
                self.pode_crianca = num_ag in (1, 2)
            except (IndexError, ValueError):
                self.pode_crianca = True
        else:
            self.pode_crianca = bool(pode_crianca)

        self.num_clusters = int(num_clusters)
        self.models_dir = models_dir
        self.clusters_dir = clusters_dir
        self.draw_map = bool(draw_map)

        # Atributos específicos do socorrista
        self.map = Map()            # mapa unificado (recebido do mestre)
        self.victims = {}           # vítimas encontradas (agregadas no mestre)
        self.plan = []              # lista de ações (dx, dy, vid_ou_None, seq_idx_ou_None)
        self.x = 0                  # posição atual relativa à base
        self.y = 0
        self.explorers_remaining = {f"EXP_{i + 1}" for i in range(int(num_explorers))}
        self.rescuers = []          # lista de todos os socorristas

        # Métricas detalhadas da execução do socorro (para análise e relatório)
        self.assigned_clusters = []
        self.sequencias_executadas = []
        self.custo_retorno_base = 0.0
        self.custo_astar_total = 0.0
        self.interrompido_por_tempo = False

        # Começa em IDLE; passa para ACTIVE quando o mestre despacha o socorro
        self.set_state(VS.IDLE)

    def set_rescuers(self, rescuers_lst):
        """Cada socorrista guarda a referência para toda a equipe de socorristas."""
        self.rescuers = rescuers_lst

    def do_rescue(self, map_obj, assigned_clusters, victims_info):
        """Planeja a trajetória de socorro com A* sobre os clusters sequenciados
        atribuídos a este agente, interrompendo o trajeto antes de estourar o
        limite de tempo para garantir o retorno seguro à base.

        @param map_obj: mapa consolidado da exploração (Map)
        @param assigned_clusters: lista de dicts {cluster_id, ids, tem_crianca, sobr_medio}
        @param victims_info: dict {vid: {pos, idade, tri, sobr}}
        """
        self.map = map_obj
        self.assigned_clusters = assigned_clusters
        self.plan = []
        self.sequencias_executadas = []
        self.custo_retorno_base = 0.0
        self.custo_astar_total = 0.0
        self.interrompido_por_tempo = False

        # Ativa o agente para começar a executar o plano em deliberate()
        self.set_state(VS.ACTIVE)

        if not assigned_clusters or not self.map.map_data:
            print(f"{self.NAME}: nenhum cluster atribuído; permanecendo na base.")
            return

        menor_dif = menor_dificuldade(self.map.map_data)
        pos_atual = (0, 0)
        tempo_restante = float(self.TLIM)
        eps = 1e-6  # margem numérica de segurança contra erro de ponto flutuante

        salvas_planejadas = set()
        interrompido = False

        for cl in assigned_clusters:
            seq_idx = len(self.sequencias_executadas)
            seq_rec = {
                "cluster_id": cl["cluster_id"],
                "agente": self.NAME,
                "tem_crianca": cl["tem_crianca"],
                "vitimas_planejadas": [],
                "vitimas_salvas": [],
                "custo_astar_entrada": 0.0,
                "custo_astar_interno": 0.0,
                "custo_astar_total_seq": 0.0,
            }
            primeira_no_cluster = True

            for vid in cl["ids"]:
                if vid in salvas_planejadas:
                    continue
                vinfo = victims_info.get(vid)
                if vinfo is None:
                    continue
                # Garantia defensiva da restrição etária (SOC_3, SOC_4, SOC_5 > 12 anos)
                if not self.pode_crianca and vinfo["idade"] <= 12:
                    continue

                pos_v = vinfo["pos"]

                # Caminho da posição atual até a próxima vítima pelo A*
                caminho_ida, custo_ida = astar(
                    self.map.map_data, pos_atual, pos_v,
                    self.COST_LINE, self.COST_DIAG, menor_dif
                )
                if caminho_ida is None:
                    continue

                # Caminho de retorno da vítima até a base (0, 0) pelo A*
                caminho_volta, custo_volta = astar(
                    self.map.map_data, pos_v, (0, 0),
                    self.COST_LINE, self.COST_DIAG, menor_dif
                )
                if caminho_volta is None:
                    continue

                # Verifica se há bateria suficiente para: ir até a vítima + first_aid + voltar à base
                custo_necessario = custo_ida + self.COST_FIRST_AID + custo_volta
                if custo_necessario + eps <= tempo_restante:
                    if len(caminho_ida) == 0:
                        self.plan.append((0, 0, vid, seq_idx))
                    else:
                        for dx, dy in caminho_ida[:-1]:
                            self.plan.append((dx, dy, None, None))
                        dx_ult, dy_ult = caminho_ida[-1]
                        self.plan.append((dx_ult, dy_ult, vid, seq_idx))

                    tempo_restante -= (custo_ida + self.COST_FIRST_AID)
                    pos_atual = pos_v
                    salvas_planejadas.add(vid)
                    seq_rec["vitimas_planejadas"].append(vid)

                    if primeira_no_cluster:
                        seq_rec["custo_astar_entrada"] = custo_ida
                        primeira_no_cluster = False
                    else:
                        seq_rec["custo_astar_interno"] += custo_ida
                    seq_rec["custo_astar_total_seq"] += custo_ida
                    self.custo_astar_total += custo_ida
                else:
                    # Se o agente já saiu da base, interrompe a sequência para retornar com segurança.
                    # Se ainda está na base (nenhuma vítima coube), tenta a próxima vítima/cluster.
                    if pos_atual != (0, 0):
                        interrompido = True
                        self.interrompido_por_tempo = True
                        break

            if seq_rec["vitimas_planejadas"]:
                self.sequencias_executadas.append(seq_rec)

            if interrompido:
                break

        # Planeja o retorno à base (0, 0) pelo A*
        if pos_atual != (0, 0):
            caminho_volta, custo_volta = astar(
                self.map.map_data, pos_atual, (0, 0),
                self.COST_LINE, self.COST_DIAG, menor_dif
            )
            if caminho_volta is not None:
                for dx, dy in caminho_volta:
                    self.plan.append((dx, dy, None, None))
                self.custo_retorno_base = custo_volta
                self.custo_astar_total += custo_volta

        n_plan = len(salvas_planejadas)
        n_seqs = len(self.sequencias_executadas)
        print(
            f"{self.NAME}: plano pronto ({n_seqs} seq., {n_plan} vítimas, "
            f"custo A*={self.custo_astar_total:.2f}, retorno={self.custo_retorno_base:.2f}, "
            f"tempo restante prev.={tempo_restante - self.custo_retorno_base:.2f})"
        )

    def merge_maps(self, exp_name, map_exp, victims):
        """Recebe o mapa e as vítimas de cada explorador. Quando todos os
        exploradores concluem, consolida o mapa, prevê tri e sobr, executa
        o clustering, faz a atribuição + sequenciamento (Tarefa 4) e aciona
        os socorristas (Tarefa 5)."""
        for coord, cell_data in map_exp.map_data.items():
            if not self.map.in_map(coord):
                difficulty, victim_seq, actions_res = cell_data
                self.map.add(coord, difficulty, victim_seq, actions_res)

        print(f"{self.NAME}: mapa recebido do explorador {exp_name}")

        self.victims.update(victims)
        self.explorers_remaining.discard(exp_name)

        if self.explorers_remaining:
            print(f"{self.NAME}: aguardando exploradores restantes... {self.explorers_remaining}")
            return

        if self.draw_map:
            self.map.draw()

        df_map = self.montar_df_mapa()
        df_map = self.prever_tri_e_sobr(df_map, self.models_dir)
        df_map.to_csv("map.csv", index=False)
        print(f"{self.NAME}: map.csv salvo com {(df_map['id'] != -1).sum()} vítimas previstas.")

        ##################
        ### CLUSTERING ###
        ##################
        clusters = self.fazer_clustering(df_map, self.num_clusters, self.clusters_dir)

        #######################################
        ### SEQUENCIAMENTO E ATRIBUIÇÃO T4  ###
        #######################################
        rescuers_info = [
            {"name": r.NAME, "pode_crianca": r.pode_crianca}
            for r in self.rescuers
        ]
        atribuicoes, victims_info = atribuir_e_sequenciar_clusters(
            self.map.map_data,
            df_map,
            clusters,
            rescuers_info,
            self.COST_LINE,
            self.COST_DIAG,
            self.COST_FIRST_AID,
            output_dir=self.clusters_dir,
        )

        print(f"\n{self.NAME}: === ATRIBUIÇÃO E SEQUENCIAMENTO ===")
        for r in self.rescuers:
            cls_ag = atribuicoes.get(r.NAME, [])
            desc = ", ".join(
                f"C{c['cluster_id']}({'cri' if c['tem_crianca'] else 'adu'}, n={len(c['ids'])}, sobr={c['sobr_medio']:.3f})"
                for c in cls_ag
            )
            perfil = "todas idades" if r.pode_crianca else "> 12 anos"
            print(f"  {r.NAME} ({perfil}): [{desc}]")
        print(f"{self.NAME}: arquivos cluster_*.txt atualizados em ordem sequenciada em '{self.clusters_dir}/'.\n")

        #####################
        ### SEND CLUSTERS ###
        #####################
        for resc in self.rescuers:
            resc.do_rescue(self.map, atribuicoes.get(resc.NAME, []), victims_info)

    def deliberate(self) -> bool:
        """Executa uma ação planejada por ciclo de raciocínio."""
        if not self.plan:
            print(f"{self.NAME}: plano concluído na posição ({self.x}, {self.y}), tempo restante={self.get_rtime():.2f}")
            return False

        dx, dy, vid, seq_idx = self.plan.pop(0)

        if dx != 0 or dy != 0:
            walked = self.walk(dx, dy)
            if walked == VS.EXECUTED:
                self.x += dx
                self.y += dy
            else:
                print(f"{self.NAME}: falha ao andar ({dx}, {dy}) em ({self.x}, {self.y}) -> status {walked}")
                return False

        if vid is not None:
            rescued = self.first_aid()
            if rescued is True:
                if seq_idx is not None and 0 <= seq_idx < len(self.sequencias_executadas):
                    self.sequencias_executadas[seq_idx]["vitimas_salvas"].append(vid)
            else:
                print(f"{self.NAME}: falha ao prestar primeiros socorros na vítima {vid} em ({self.x}, {self.y}) -> {rescued}")

        return True

    def montar_df_mapa(self):
        import pandas as pd

        rows = []
        for (x_rel, y_rel), (difficulty, victim_seq, _) in sorted(self.map.map_data.items()):
            if victim_seq != VS.NO_VICTIM and victim_seq in self.victims:
                _, vs = self.victims[victim_seq]
                rows.append({
                    "x_rel": x_rel, "y_rel": y_rel, "obst": round(float(difficulty), 2),
                    "id": victim_seq,
                    "idade": vs[1], "fc": vs[2], "fr": vs[3], "pas": vs[4],
                    "spo2": vs[5], "temp": vs[6], "pr": vs[7], "sg": vs[8],
                    "fx": vs[9], "queim": vs[10], "gcs": vs[11], "avpu": vs[12],
                    "tri": -1, "sobr": -1.0
                })
            else:
                rows.append({
                    "x_rel": x_rel, "y_rel": y_rel, "obst": round(float(difficulty), 2),
                    "id": -1,
                    "idade": -1, "fc": -1, "fr": -1, "pas": -1,
                    "spo2": -1, "temp": -1.0, "pr": -1, "sg": -1,
                    "fx": -1, "queim": -1, "gcs": -1, "avpu": -1,
                    "tri": -1, "sobr": -1.0
                })

        return pd.DataFrame(rows)

    def prever_tri_e_sobr(self, df_map, models_path):
        import joblib
        import numpy as np

        feature_cols_tri = [
            "idade", "fc", "fr", "pas", "spo2", "temp",
            "pr", "sg", "fx", "queim"
        ]

        feature_cols_sobr = [
            "idade", "fc", "fr", "pas", "spo2", "temp",
            "pr", "sg", "fx", "queim", "gcs", "avpu"
        ]

        mask = df_map["id"] != -1
        if not mask.any():
            print(f"{self.NAME}: Nenhuma vítima encontrada para prever.")
            return df_map

        clf = joblib.load(f"{models_path}/modelo_tri.joblib")
        reg = joblib.load(f"{models_path}/modelo_sobr.joblib")

        if hasattr(clf, "feature_names_in_"):
            X_clf = df_map.loc[mask, list(clf.feature_names_in_)]
        else:
            X_clf = df_map.loc[mask, feature_cols_tri].values

        if hasattr(reg, "feature_names_in_"):
            X_reg = df_map.loc[mask, list(reg.feature_names_in_)]
        else:
            X_reg = df_map.loc[mask, feature_cols_sobr].values

        df_map.loc[mask, "tri"] = clf.predict(X_clf).astype(int)
        df_map.loc[mask, "sobr"] = np.round(reg.predict(X_reg).astype(float), 4)

        return df_map

    def fazer_clustering(self, df_map, k, output_dir, seed=67):
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import MinMaxScaler
        import numpy as np

        df_v = df_map[df_map["id"] != -1].copy()
        os.makedirs(output_dir, exist_ok=True)

        for old_file in glob.glob(os.path.join(output_dir, "cluster_*.txt")):
            os.remove(old_file)

        if df_v.empty:
            print(f"{self.NAME}: Nenhuma vítima encontrada para clusterizar.")
            return []

        xy = MinMaxScaler().fit_transform(df_v[["x_rel", "y_rel"]].values.astype(float))
        sobr = df_v["sobr"].values.astype(float)
        crianca = (df_v["idade"] <= 12).astype(float).values * 10.0
        X = np.c_[xy, sobr, crianca]

        k = min(k, len(df_v))
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X)
        df_v["cluster"] = km.labels_

        clusters = []
        for i in range(k):
            sub = df_v[df_v["cluster"] == i]
            ids_cluster = sub["id"].astype(int).tolist()
            n_cri = int((sub["idade"] <= 12).sum())
            n_adu = int((sub["idade"] > 12).sum())
            print(f"{self.NAME}: cluster_{i+1}.txt -> {len(ids_cluster)} vítimas ({n_cri} crianças, {n_adu} adultos)")
            clusters.append(ids_cluster)

            filepath = os.path.join(output_dir, f"cluster_{i+1}.txt")
            with open(filepath, "w", encoding="utf-8") as f:
                for vid in ids_cluster:
                    f.write(f"{vid}\n")

        print(f"{self.NAME}: {k} clusters salvos em '{output_dir}/'.")
        return clusters
