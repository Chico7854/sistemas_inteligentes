import argparse
import math
import os
import re
import tempfile

# importa classes
from vs.constants import VS
from vs.environment import Env
from exp import Explorer
from soc import Rescuer


# =============================================================================
# CONFIGURAÇÕES PRINCIPAIS DO CENÁRIO (altere aqui para outros mapas/vítimas)
# =============================================================================
GRID_STR = "75x75"               # Ex.: "40x40", "75x75", "90x90"
VICT_STR = "410v"                # Ex.: "100v", "200v", "410v"
MODO_SIMULACAO = "relaxada"      # "relaxada" (4000/2000), "restrita" (400/200) ou "cfg"

NUM_EXPLORERS = 5                # Número de agentes exploradores
NUM_RESCUERS = 5                 # Número de agentes socorristas
SOCORRISTAS_TODAS_IDADES = {1, 2}  # Índices (1-based) que salvam todas as idades; demais só > 12 anos
NUM_CLUSTERS = 11                # Número k de clusters do K-Means (ajustado automaticamente se > vítimas)

CLUSTERS_DIR = "clusters"        # Pasta de saída para cluster_*.txt ordenados
MODELS_DIR = "models"            # Pasta com modelo_tri.joblib e modelo_sobr.joblib
DRAW_MAP_ASCII = False           # True para imprimir a grade ASCII completa no terminal

MODOS_TLIM = {
    "relaxada": (4000.0, 2000.0),
    "restrita": (400.0, 200.0),
    "cfg": (None, None),
}


def _preparar_cfg_agente(cfg_base_path, destino_path, novo_nome, novo_tlim=None):
    """Cria um arquivo de configuração para o agente preservando parâmetros do
    arquivo-base e ajustando NAME e (opcionalmente) TLIM."""
    with open(cfg_base_path, "r", encoding="utf-8") as f:
        conteudo = f.read()

    conteudo = re.sub(r"^NAME\s+\S+", f"NAME {novo_nome}", conteudo, flags=re.MULTILINE)
    if novo_tlim is not None:
        conteudo = re.sub(r"^TLIM\s+\S+", f"TLIM {novo_tlim:g}", conteudo, flags=re.MULTILINE)

    with open(destino_path, "w", encoding="utf-8") as f:
        f.write(conteudo)


def _media_e_desvio(valores):
    if not valores:
        return 0.0, 0.0
    m = sum(valores) / len(valores)
    if len(valores) == 1:
        return m, 0.0
    var = sum((v - m) ** 2 for v in valores) / len(valores)
    return m, math.sqrt(var)


def imprimir_relatorio_resumo(env, exploradores, socorristas, modo_label):
    """Imprime um resumo estruturado das métricas exigidas no relatório
    (Tabela 1 por sequência de socorro e Tabela 2 acumulada), utilizando os
    valores reais (ground truth) do ambiente após o término da simulação."""
    print("\n=====================================================================")
    print(f"=== RESUMO PARA O RELATÓRIO ({modo_label}) ===")
    print("=====================================================================")

    # Verificação de estado final dos agentes e restrição etária
    mortos = [phy.mind.NAME for phy in env.agents if phy._state == VS.DEAD]
    print(f"Agentes mortos (VS.DEAD): {len(mortos)} {mortos if mortos else '(nenhum)'}")

    violacoes_idade = []
    for soc in socorristas:
        if not soc.pode_crianca:
            for seq in soc.sequencias_executadas:
                for vid in seq["vitimas_salvas"]:
                    idade_real = env.signals[vid][1]
                    if idade_real <= 12:
                        violacoes_idade.append((soc.NAME, vid, idade_real))
    print(f"Violações de restrição etária (> 12 anos): {len(violacoes_idade)}")

    # Exploração e sobreposição
    soma_ve_agentes = 0
    print("\n--- Exploração por agente ---")
    for phy in env.agents:
        if phy.mind in exploradores:
            found_ag = phy._get_found_victims()
            soma_ve_agentes += len(found_ag)
            t_gasto = phy.mind.TLIM - phy._rtime
            counts = [sum(1 for v in found_ag if env.tri[v] == t) for t in range(4)]
            print(
                f"  {phy.mind.NAME}: Ve={len(found_ag):3d} "
                f"(VD={counts[0]:2d}, AM={counts[1]:2d}, VM={counts[2]:2d}, PR={counts[3]:2d}) | "
                f"tempo={t_gasto:7.2f}/{phy.mind.TLIM:.0f}"
            )

    found_all = [i for i, ags in enumerate(env.found) if ags]
    saved_all = [i for i, ags in enumerate(env.saved) if ags]
    ve = len(found_all)
    vs = len(saved_all)
    sobreposicao = ((soma_ve_agentes / ve) - 1.0) if ve > 0 else 0.0

    ve_tri = [sum(1 for v in found_all if env.tri[v] == t) for t in range(4)]
    vs_tri = [sum(1 for v in saved_all if env.tri[v] == t) for t in range(4)]

    print("\n--- Tabela 2: Resultados acumulados ---")
    print(
        f"  Exploração: VD={ve_tri[0]}, AM={ve_tri[1]}, VM={ve_tri[2]}, PR={ve_tri[3]} | "
        f"Total Ve={ve}/{env.nb_of_victims} ({100.0 * ve / env.nb_of_victims:.2f}%) | "
        f"Sobreposição={sobreposicao:.4f}"
    )
    print(
        f"  Socorro   : VD={vs_tri[0]}, AM={vs_tri[1]}, VM={vs_tri[2]}, PR={vs_tri[3]} | "
        f"Total Vs={vs}/{env.nb_of_victims} ({100.0 * vs / env.nb_of_victims:.2f}%) | "
        f"Vs/Ve={(vs / ve if ve > 0 else 0.0):.4f}"
    )

    # Tabela 1: Resultados por sequência de socorro
    print("\n--- Tabela 1: Resultados por sequência de socorro ---")
    print(
        f"{'Seq':>3} | {'Cluster':>7} | {'Agente':>6} | {'VD':>3} {'AM':>3} {'VM':>3} {'PR':>3} | "
        f"{'Total':>5} | {'A* Seq':>8} | {'A* Int':>8} | {'sobr Méd':>8} | {'sobr DP':>8}"
    )
    print("-" * 92)

    seq_num = 0
    totais_vitimas = []
    custos_seq = []
    custos_int = []

    for soc in socorristas:
        for seq in soc.sequencias_executadas:
            salvas = seq["vitimas_salvas"]
            if not salvas:
                continue
            seq_num += 1
            c_tri = [sum(1 for v in salvas if env.tri[v] == t) for t in range(4)]
            sobrs = [env.sobr[v] for v in salvas]
            s_med, s_dp = _media_e_desvio(sobrs)

            totais_vitimas.append(len(salvas))
            custos_seq.append(seq["custo_astar_total_seq"])
            custos_int.append(seq["custo_astar_interno"])

            print(
                f"{seq_num:3d} | {'C' + str(seq['cluster_id']):>7} | {seq['agente']:>6} | "
                f"{c_tri[0]:3d} {c_tri[1]:3d} {c_tri[2]:3d} {c_tri[3]:3d} | "
                f"{len(salvas):5d} | {seq['custo_astar_total_seq']:8.2f} | "
                f"{seq['custo_astar_interno']:8.2f} | {s_med:8.4f} | {s_dp:8.4f}"
            )

    if totais_vitimas:
        m_v, dp_v = _media_e_desvio(totais_vitimas)
        m_cs, dp_cs = _media_e_desvio(custos_seq)
        m_ci, dp_ci = _media_e_desvio(custos_int)
        print("-" * 92)
        print(
            f"Média +- DP -> Total Vítimas: {m_v:.2f} +- {dp_v:.2f} | "
            f"Custo A* (c/ entrada): {m_cs:.2f} +- {dp_cs:.2f} | "
            f"Custo A* (interno): {m_ci:.2f} +- {dp_ci:.2f}"
        )

    print("\n--- Resumo por socorrista (incluindo retorno à base) ---")
    for phy in env.agents:
        if phy.mind in socorristas:
            soc = phy.mind
            saved_ag = phy._get_saved_victims()
            t_gasto = soc.TLIM - phy._rtime
            print(
                f"  {soc.NAME} ({'todas idades' if soc.pode_crianca else '> 12 anos  '}): "
                f"Vs={len(saved_ag):3d} | A* total={soc.custo_astar_total:7.2f} "
                f"(retorno={soc.custo_retorno_base:6.2f}) | "
                f"tempo={t_gasto:7.2f}/{soc.TLIM:.0f} | "
                f"interrompido={'sim' if soc.interrompido_por_tempo else 'não'}"
            )
    print("=====================================================================\n")


def main(vict_folder, env_folder, config_ag_folder,
         num_explorers=NUM_EXPLORERS, num_rescuers=NUM_RESCUERS,
         socorristas_todas_idades=SOCORRISTAS_TODAS_IDADES,
         num_clusters=NUM_CLUSTERS, exp_tlim=None, soc_tlim=None,
         models_dir=MODELS_DIR, clusters_dir=CLUSTERS_DIR,
         draw_map=DRAW_MAP_ASCII, modo_label="cfg"):
    # Instancia o ambiente
    env = Env(vict_folder, env_folder)

    exp = []       # agentes exploradores
    soc = []       # agentes socorristas

    # Arquivos-base disponíveis em cfg/ (permite escalar para qualquer quantidade de agentes)
    base_exp_cfgs = sorted(
        f for f in os.listdir(config_ag_folder) if f.startswith("exp_") and f.endswith(".txt")
    )
    base_soc_cfgs = sorted(
        f for f in os.listdir(config_ag_folder) if f.startswith("soc_") and f.endswith(".txt")
    )

    with tempfile.TemporaryDirectory() as tmp_cfg_dir:
        # Instancia os socorristas
        for i in range(num_rescuers):
            idx_1 = i + 1
            base_cfg = os.path.join(config_ag_folder, base_soc_cfgs[i % len(base_soc_cfgs)])
            cfg_path = os.path.join(tmp_cfg_dir, f"soc_{idx_1}.txt")
            _preparar_cfg_agente(base_cfg, cfg_path, f"SOC_{idx_1}", soc_tlim)

            pode_crianca = idx_1 in socorristas_todas_idades
            soc.append(
                Rescuer(
                    env,
                    cfg_path,
                    pode_crianca=pode_crianca,
                    num_explorers=num_explorers,
                    num_clusters=num_clusters,
                    models_dir=models_dir,
                    clusters_dir=clusters_dir,
                    draw_map=draw_map,
                )
            )

        # Instancia os exploradores (todos reportam ao socorrista mestre soc[0])
        for i in range(num_explorers):
            idx_1 = i + 1
            base_cfg = os.path.join(config_ag_folder, base_exp_cfgs[i % len(base_exp_cfgs)])
            cfg_path = os.path.join(tmp_cfg_dir, f"exp_{idx_1}.txt")
            _preparar_cfg_agente(base_cfg, cfg_path, f"EXP_{idx_1}", exp_tlim)

            exp.append(Explorer(env, cfg_path, soc[0], num_faixas=num_explorers))

        # Os socorristas precisam se conhecer para executar a estratégia de socorro
        for resc in soc:
            resc.set_rescuers(soc)

        env.run()

    imprimir_relatorio_resumo(env, exp, soc, modo_label)


def parse_args():
    parser = argparse.ArgumentParser(description="Sistema Multiagente de Socorro de Vítimas")
    parser.add_argument("--grid", default=GRID_STR, help="Tamanho do grid (ex.: 75x75)")
    parser.add_argument("--vict", default=VICT_STR, help="Conjunto de vítimas (ex.: 410v)")
    parser.add_argument(
        "--modo",
        choices=["relaxada", "restrita", "cfg"],
        default=MODO_SIMULACAO,
        help="Configuração de TLim: relaxada (4000/2000), restrita (400/200) ou cfg",
    )
    parser.add_argument("--exp-tlim", type=float, default=None, help="Override manual de TLim dos exploradores")
    parser.add_argument("--soc-tlim", type=float, default=None, help="Override manual de TLim dos socorristas")
    parser.add_argument("--explorers", type=int, default=NUM_EXPLORERS, help="Número de exploradores")
    parser.add_argument("--rescuers", type=int, default=NUM_RESCUERS, help="Número de socorristas")
    parser.add_argument("--clusters", type=int, default=NUM_CLUSTERS, help="Número k de clusters")
    parser.add_argument("--clusters-dir", default=CLUSTERS_DIR, help="Diretório de saída dos clusters")
    parser.add_argument("--draw-map", action="store_true", default=DRAW_MAP_ASCII, help="Imprime mapa ASCII")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    print("------------------")
    print("--- INICIO SMA ---")
    print("------------------")

    exp_tlim, soc_tlim = MODOS_TLIM[args.modo]
    if args.exp_tlim is not None:
        exp_tlim = args.exp_tlim
    if args.soc_tlim is not None:
        soc_tlim = args.soc_tlim

    # Dataset com sinais vitais das vítimas
    vict_folder = os.path.join(".", "datasets", "vict", args.vict)

    # Dataset do ambiente (paredes, posição das vítimas)
    env_folder = os.path.join(".", "datasets", "env", f"{args.grid}_{args.vict}")

    # Pasta das configurações dos agentes
    curr = os.getcwd()
    config_ag_folder = os.path.join(curr, "cfg")

    modo_label = f"{args.modo} | {args.grid}_{args.vict} | EXP={exp_tlim} SOC={soc_tlim}"
    print(f"Cenário: {modo_label}")

    main(
        vict_folder,
        env_folder,
        config_ag_folder,
        num_explorers=args.explorers,
        num_rescuers=args.rescuers,
        socorristas_todas_idades=SOCORRISTAS_TODAS_IDADES,
        num_clusters=args.clusters,
        exp_tlim=exp_tlim,
        soc_tlim=soc_tlim,
        models_dir=os.path.join(curr, MODELS_DIR),
        clusters_dir=os.path.join(curr, args.clusters_dir),
        draw_map=args.draw_map,
        modo_label=modo_label,
    )
