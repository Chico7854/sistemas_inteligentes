\documentclass[11pt,a4paper]{article}

\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[brazil]{babel}
\usepackage[margin=2.2cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage{multirow}
\usepackage[table]{xcolor}
\usepackage{float}
\usepackage{caption}
\usepackage{hyperref}

\definecolor{vdcol}{RGB}{0,165,0}
\definecolor{amcol}{RGB}{235,195,0}
\definecolor{vmcol}{RGB}{210,30,30}
\definecolor{prcol}{RGB}{35,35,35}
\definecolor{hdrgray}{RGB}{238,238,242}

\hypersetup{
    colorlinks=true,
    linkcolor=blue!60!black,
    urlcolor=blue!60!black
}

\title{\textbf{Projeto Final: Sistema Multiagente de Socorro de Vítimas}\\
\large Sistemas Inteligentes -- UTFPR / Curitiba -- Prof. Cesar A. Tacla}
\author{Chico (Lacus7854) \and Henrique Pagliarini \and Luigi}
\date{\today}

\begin{document}

\maketitle

\section{Síntese das técnicas utilizadas no sistema}

O sistema multiagente (SMA) foi integrado sobre o simulador \textit{VictimSim3} para o cenário de referência (\texttt{75x75\_410v}, base em $(30, 40)$, dificuldade dos obstáculos em $]0, 3]$, $5$ agentes exploradores e $5$ agentes socorristas, sendo \texttt{SOC\_1} e \texttt{SOC\_2} aptos a salvar vítimas de todas as idades e \texttt{SOC\_3}, \texttt{SOC\_4} e \texttt{SOC\_5} restritos a vítimas maiores de $12$ anos). A parametrização de tamanho de grade, conjunto de vítimas, número de agentes, número de clusters $k$ e limites de tempo ($T_{\text{lim}}$) foi centralizada no arquivo \texttt{main.py}, permitindo adaptar facilmente o sistema a outros cenários. A seguir, sintetizam-se as técnicas selecionadas em cada tarefa e seus respectivos propositores.

\begin{enumerate}
    \item[(a)] \textbf{Tarefa final (exploração)} -- \textit{Propositor: Chico (Lacus7854)}.\\
    Adotou-se uma estratégia de exploração coordenada baseada em \textit{online DFS por faixas verticais} (\texttt{exp.py}). O mapa conhecido é particionado horizontalmente em $5$ faixas verticais disjuntas (\texttt{EXP\_1} a \texttt{EXP\_5}). Cada explorador desloca-se inicialmente até o canto de sua faixa na extremidade vertical mais próxima da base (modo \textit{ida}, via DFS guiado + A*) e, em seguida, realiza uma varredura em zigue-zague linha por linha priorizando passos ortogonais antes de diagonais (modo \textit{varredura}). Em becos sem saída, retrocede pelo A* até a última célula visitada com vizinho novo na faixa; quando paredes seccionam a faixa, ativa o modo \textit{contorno}, aplicando busca em largura (BFS) a partir das células visitadas para identificar componentes conexos não explorados (descartando regiões menores que $3$ células) e direcionando-se à maior região restante. Para evitar retrabalho, cada explorador executa \texttt{read\_vital\_signals()} apenas em vítimas pertencentes à sua própria faixa, garantindo sobreposição rigorosamente igual a $0{,}00$. Antes de cada movimento, o método \texttt{da\_tempo()} verifica se a bateria restante comporta o pior próximo passo, uma leitura de vítima, o retorno à célula atual e o caminho de volta à base $(0,0)$ pelo A*, assegurando retorno seguro sem mortes.

    \item[(b)] \textbf{Tarefa 1 (classificação)} -- \textit{Propositor: Chico (Lacus7854)}.\\
    Utilizou-se um \textit{pipeline} composto por padronização (\texttt{StandardScaler}) e uma Rede Neural Artificial \texttt{MLPClassifier} (\texttt{classificador.py}, \texttt{models/modelo\_tri.joblib}) com $7$ camadas ocultas de $10$ neurônios cada, função de ativação tangente hiperbólica (\texttt{tanh}), otimizador \texttt{sgd}, taxa de aprendizado inicial $0{,}03$ e \texttt{random\_state=67}, utilizando os $10$ atributos fisiológicos de entrada (\texttt{idade}, \texttt{fc}, \texttt{fr}, \texttt{pas}, \texttt{spo2}, \texttt{temp}, \texttt{pr}, \texttt{sg}, \texttt{fx}, \texttt{queim}). No sistema integrado, o socorrista mestre (\texttt{SOC\_1}) aplica o classificador após a fusão dos mapas para estimar o nível de triagem START (\texttt{tri} $\in \{0,1,2,3\}$) de todas as vítimas encontradas, populando \texttt{map.csv} para diagnóstico e visualização do mapa. No conjunto de $410$ vítimas do cenário de referência, o modelo obteve acurácia de $82{,}93\%$ e $F_1$-macro de $0{,}8221$.

    \item[(c)] \textbf{Tarefa 2 (regressor)} -- \textit{Propositor: Henrique Pagliarini}.\\
    Empregou-se uma Rede Neural Artificial \texttt{MLPRegressor} (\texttt{models/modelo\_sobr.joblib}) com camadas ocultas $(100, 50, 25)$, ativação logística (\texttt{logistic}), otimizador \texttt{adam}, taxa de aprendizado $0{,}001$, \texttt{max\_iter=500} e \texttt{random\_state=42}, usando os mesmos $10$ sinais vitais de entrada. O regressor estima a probabilidade contínua de sobrevivência $\widehat{\text{sobr}} \in [0, 1]$ de cada vítima encontrada (atingindo $\text{MSE} = 0{,}002049$, $\text{RMSE} = 0{,}0453$, $\text{MAE} = 0{,}0354$ e $R^2 = 0{,}9731$ sobre as $410$ vítimas). Essa predição é utilizada diretamente como atributo na etapa de clusterização e como métrica média para priorizar a escolha do primeiro cluster de cada agente no sequenciamento.

    \item[(d)] \textbf{Tarefa 3 (clustering)} -- \textit{Propositor: Henrique Pagliarini}.\\
    Aplicou-se o algoritmo \textit{K-Means} (\texttt{soc.py}, método \texttt{fazer\_clustering}) com $k = 11$ (limitado automaticamente ao número de vítimas encontradas em cenários reduzidos), \texttt{n\_init=20} e \texttt{random\_state=67}. O vetor de atributos de cada vítima combina: (i) coordenadas espaciais relativas $(x_{\text{rel}}, y_{\text{rel}})$ normalizadas no intervalo $[0, 1]$ via \texttt{MinMaxScaler}; (ii) probabilidade de sobrevivência prevista $\widehat{\text{sobr}}$; e (iii) indicador binário de vítima infantil ($\text{idade} \le 12$) multiplicado pelo fator de peso $10{,}0$. Esse peso elevado impõe a separação completa entre clusters compostos exclusivamente por crianças e clusters compostos exclusivamente por adultos maiores de $12$ anos, garantindo coerência com as restrições dos socorristas.

    \item[(e)] \textbf{Tarefa 4 (sequenciamento e coordenação)} -- \textit{Propositor: Luigi}.\\
    Implementada no módulo \texttt{sequenciamento.py} e coordenada de forma centralizada pelo socorrista mestre (\texttt{SOC\_1}) logo após o agrupamento, a estratégia divide-se em duas partes complementares:
    \begin{itemize}
        \item \textit{Parte 1 (Escolha e atribuição coordenada dos clusters):} Os socorristas \texttt{SOC\_1} e \texttt{SOC\_2} (todas as idades) têm prioridade na atribuição de clusters contendo crianças ($\text{idade} \le 12$), enquanto \texttt{SOC\_3}, \texttt{SOC\_4} e \texttt{SOC\_5} recebem exclusivamente clusters compostos por vítimas maiores de $12$ anos. Para o \textbf{primeiro cluster} de cada agente, seleciona-se o cluster elegível ainda não atribuído com o \textbf{maior valor médio de $\widehat{\text{sobr}}$} (desempatando por menor distância à base). Para os \textbf{clusters subsequentes}, o mestre seleciona iterativamente o cluster elegível ainda não atribuído \textbf{mais próximo} da posição final do cluster anterior do agente (medido pelo custo real de caminho mínimo no mapa conhecido), balanceando o número de clusters entre os agentes elegíveis para minimizar deslocamentos entre clusters e evitar sobrecarga.
        \item \textit{Parte 2 (Varredura intra-cluster):} Dentro de cada cluster atribuído, a ordenação das vítimas busca exclusivamente minimizar a distância percorrida sem repetir ou cruzar trajetos, independentemente de gravidade ou triagem. Calcula-se a matriz exata de custos mínimos no mapa conhecido entre o ponto de entrada do agente e todas as vítimas do cluster (com a mesma métrica de custo do A*); constrói-se a rota inicial por \textit{Vizinho Mais Próximo} (\textit{Nearest Neighbor}) a partir do ponto de entrada; e aplica-se o refinamento local \textit{2-opt} em caminho aberto (com avaliação exata do custo assimétrico das inversões) para eliminar cruzamentos e desvios redundantes. Ao final, os arquivos \texttt{clusters/cluster\_*.txt} são gravados na ordem sequenciada.
    \end{itemize}

    \item[(f)] \textbf{Tarefa final (realização do socorro)} -- \textit{Propositor: Luigi}.\\
    Cada socorrista recebe do mestre o mapa consolidado e sua lista ordenada de clusters sequenciados (\texttt{soc.py}, métodos \texttt{do\_rescue} e \texttt{deliberate}). Partindo da base $(0,0)$ com orçamento inicial $T_{\text{lim}}$, o agente percorre sequencialmente as vítimas de seus clusters calculando todos os deslocamentos pelo algoritmo A* (\texttt{astar.py}) sobre o mapa explorado. Antes de confirmar cada vítima no plano, o socorrista calcula o custo exato do trajeto até a vítima ($c_{\text{ida}}$) e o custo exato de retorno da vítima até a base ($c_{\text{volta}}$), ambos via A*, verificando a condição de segurança:
    \[
        c_{\text{ida}} + c_{\text{first\_aid}} + c_{\text{volta}} + \varepsilon \le t_{\text{restante}}, \quad \text{com } c_{\text{first\_aid}} = 1{,}0 \text{ e } \varepsilon = 10^{-6}.
    \]
    Enquanto a desigualdade é satisfeita, os passos de $c_{\text{ida}}$ e a ação \texttt{first\_aid()} são inseridos em \texttt{self.plan}. Assim que a próxima vítima viola a margem de segurança (com o agente já em campo), a trajetória de socorro é \textbf{imediatamente interrompida} e anexa-se ao plano o caminho ótimo de \textbf{retorno à base $(0,0)$ calculado pelo A*} a partir da posição atual. Em \texttt{deliberate()}, o agente executa um passo por ciclo e aplica \texttt{first\_aid()} ao alcançar cada vítima planejada, garantindo retorno seguro sem mortes em ambas as configurações.
\end{enumerate}

\section{Realização do socorro: parametrização do A* e resultados}

O planejamento de trajetórias entre vítimas e no retorno à base utiliza o algoritmo A* implementado em \texttt{astar.py}, atuando exclusivamente sobre o grafo de células conhecidas e transitáveis (\texttt{VS.CLEAR}, com dificuldade $d(v) < 100$) presentes no mapa unificado.

\subsection{Função de custo $g(n)$}

A função $g(n)$ representa o custo real acumulado de bateria desde a célula de origem $n_0$ até o nó atual $n$:
\[
    g(n_0) = 0, \qquad g(v) = g(u) + c(u, v),
\]
onde o custo de transição de uma célula $u$ para uma célula vizinha $v = (u_x + dx, u_y + dy)$ é definido exatamente conforme a dinâmica física do simulador \textit{VictimSim3}:
\[
    c(u, v) = c_{\text{mov}}(dx, dy) \cdot d(v), \qquad
    c_{\text{mov}}(dx, dy) =
    \begin{cases}
        \text{COST\_LINE} = 1{,}0, & \text{se } dx = 0 \text{ ou } dy = 0 \text{ (ortogonal)},\\
        \text{COST\_DIAG} = 1{,}5, & \text{se } dx \neq 0 \text{ e } dy \neq 0 \text{ (diagonal)},
    \end{cases}
\]
em que $d(v) \in ]0, 3]$ é o fator de dificuldade de entrada na célula $v$. Note-se que $c(u, v)$ pode ser ligeiramente assimétrico ($c(u, v) \neq c(v, u)$ quando $d(v) \neq d(u)$), propriedade fielmente modelada tanto no A* quanto no refinamento 2-opt do sequenciamento.

\subsection{Função heurística $h(n)$: admissibilidade e consistência}

A função heurística estimativa até a célula objetivo $t = (x_t, y_t)$ é dada pela distância euclidiana ponderada pela menor dificuldade conhecida no mapa:
\[
    h(n) = \|n - t\|_2 \cdot d_{\min} = \sqrt{(x_n - x_t)^2 + (y_n - y_t)^2} \cdot d_{\min},
\]
onde $d_{\min} = \min_{c \in \text{mapa}} d(c) > 0$ (no ambiente \texttt{75x75\_410v}, $d_{\min} = 0{,}5$).

\paragraph{Justificativa de admissibilidade.}
Uma heurística é admissível se $h(n) \le h^*(n)$ para todo nó $n$, onde $h^*(n)$ é o custo do caminho ótimo de $n$ até $t$. Considere qualquer passo unitário válido de $u$ para um vizinho $v$:
\begin{itemize}
    \item Se o passo é ortogonal, $\|u - v\|_2 = 1$ e $c(u, v) = 1{,}0 \cdot d(v) \ge 1{,}0 \cdot d_{\min} = \|u - v\|_2 \cdot d_{\min}$.
    \item Se o passo é diagonal, $\|u - v\|_2 = \sqrt{2} \approx 1{,}4142$ e $c(u, v) = 1{,}5 \cdot d(v) > \sqrt{2} \cdot d(v) \ge \sqrt{2} \cdot d_{\min} = \|u - v\|_2 \cdot d_{\min}$.
\end{itemize}
Logo, para toda aresta $(u, v)$ do grafo, vale $c(u, v) \ge d_{\min}\,\|u - v\|_2$. Seja $P^* = (n = v_0, v_1, \dots, v_m = t)$ um caminho ótimo de $n$ até $t$. Somando ao longo de $P^*$ e aplicando a desigualdade triangular da norma euclidiana:
\[
    h^*(n) = \sum_{i=0}^{m-1} c(v_i, v_{i+1}) \ge d_{\min} \sum_{i=0}^{m-1} \|v_i - v_{i+1}\|_2 \ge d_{\min}\,\|v_0 - v_m\|_2 = d_{\min}\,\|n - t\|_2 = h(n).
\]
Além disso, $h(t) = 0$. Portanto, $h(n)$ nunca superestima o custo real remanescente e é \textbf{estritamente admissível}.

\paragraph{Justificativa de consistência (monotonicidade).}
Uma heurística é consistente se $h(u) \le c(u, v) + h(v)$ para todo nó $u$ e todo sucessor $v$ de $u$. Pela desigualdade triangular no espaço euclidiano, $\|u - t\|_2 \le \|u - v\|_2 + \|v - t\|_2$. Multiplicando ambos os lados por $d_{\min} > 0$:
\[
    h(u) = d_{\min}\,\|u - t\|_2 \le d_{\min}\,\|u - v\|_2 + d_{\min}\,\|v - t\|_2 = d_{\min}\,\|u - v\|_2 + h(v).
\]
Como provado acima, $d_{\min}\,\|u - v\|_2 \le c(u, v)$ para todos os $8$ deslocamentos possíveis (ortogonais e diagonais). Segue imediatamente que:
\[
    h(u) \le c(u, v) + h(v).
\]
Conclui-se que $h(n)$ é \textbf{consistente (monótona)}, o que assegura que $f(n) = g(n) + h(n)$ é não decrescente ao longo de qualquer caminho e que a busca A* com conjunto de fechados expande cada nó no máximo uma vez, encontrando garantidamente o trajeto de custo mínimo no mapa conhecido.

\subsection{Resultados de socorro (Configurações Relaxada e Restrita)}

As Tabelas~\ref{tab:soc_relaxada} e~\ref{tab:soc_restrita} apresentam os resultados detalhados de cada sequência de socorro estabelecida nas configurações \textbf{Relaxada} ($T_{\text{lim}}^{\text{exp}} = 4000$, $T_{\text{lim}}^{\text{soc}} = 2000$) e \textbf{Restrita} ($T_{\text{lim}}^{\text{exp}} = 400$, $T_{\text{lim}}^{\text{soc}} = 200$). Todos os valores de triagem (\texttt{VD}, \texttt{AM}, \texttt{VM}, \texttt{PR}) e de probabilidade de sobrevivência (\texttt{sobr}) correspondem aos dados reais do ambiente (\textit{ground truth}) das vítimas efetivamente salvas com \texttt{first\_aid()}. A coluna \textit{Custo Trajeto A*} contabiliza o custo real de deslocamento A* desde a posição anterior do agente (base na primeira sequência ou última vítima do cluster anterior nas subsequentes) até a última vítima salva da sequência. Nenhuma violação da restrição etária ($> 12$ anos) e nenhuma morte de agente (\texttt{VS.DEAD}) ocorreu em qualquer execução.

\begin{table}[H]
\centering
\caption{Resultados de socorro por sequência -- Configuração \textbf{Relaxada} ($T_{\text{lim}}^{\text{exp}}=4000$, $T_{\text{lim}}^{\text{soc}}=2000$).}
\label{tab:soc_relaxada}
\small
\begin{tabular}{c c r r r r r r r r}
\toprule
\multirow{2}{*}{\textbf{Seq.}} & \multirow{2}{*}{\textbf{Agente}} & \multicolumn{4}{c}{\textbf{Número de vítimas}} & \multirow{2}{*}{\textbf{\shortstack{Total\\Vítimas}}} & \multirow{2}{*}{\textbf{\shortstack{Custo\\Trajeto A*}}} & \multirow{2}{*}{\textbf{\shortstack{\textit{sobr}\\Média}}} & \multirow{2}{*}{\textbf{\shortstack{\textit{sobr}\\Desvio padrão}}} \\
\cmidrule(lr){3-6}
 &  & \cellcolor{vdcol!35}\textbf{VD} & \cellcolor{amcol!45}\textbf{AM} & \cellcolor{vmcol!35}\textbf{VM} & \cellcolor{prcol!80}\textcolor{white}{\textbf{PR}} &  &  &  &  \\
\midrule
1 (C8)  & \texttt{SOC\_1} & 10 &  7 &  6 &  2 & 25 & 156,27 & 0,7716 & 0,2231 \\
2 (C11) & \texttt{SOC\_1} &  7 & 11 &  6 &  2 & 26 & 258,36 & 0,7358 & 0,2229 \\
3 (C4)  & \texttt{SOC\_2} &  8 & 10 &  9 &  0 & 27 & 152,31 & 0,7604 & 0,1856 \\
4 (C2)  & \texttt{SOC\_2} & 10 &  8 &  9 &  1 & 28 & 186,95 & 0,7346 & 0,2261 \\
5 (C5)  & \texttt{SOC\_3} & 14 & 15 &  0 &  0 & 29 & 177,22 & 0,8497 & 0,0981 \\
6 (C6)  & \texttt{SOC\_3} &  0 &  0 & 16 & 20 & 36 & 230,55 & 0,3144 & 0,1388 \\
7 (C1)  & \texttt{SOC\_3} &  3 & 14 & 11 &  8 & 36 & 158,67 & 0,5781 & 0,2241 \\
8 (C10) & \texttt{SOC\_4} & 23 & 22 &  6 &  0 & 51 & 209,90 & 0,8337 & 0,1143 \\
9 (C7)  & \texttt{SOC\_4} &  0 &  0 & 20 & 18 & 38 & 221,49 & 0,3708 & 0,1551 \\
10 (C3) & \texttt{SOC\_5} & 25 & 18 & 11 &  0 & 54 & 259,80 & 0,8176 & 0,1289 \\
11 (C9) & \texttt{SOC\_5} &  0 &  0 & 17 & 43 & 60 & 268,88 & 0,2807 & 0,0950 \\
\midrule
\multicolumn{2}{c}{\textbf{Total / $\mu \pm \sigma$}} & \textbf{100} & \textbf{105} & \textbf{111} & \textbf{94} & $\mathbf{37{,}27 \pm 11{,}78}$ & $\mathbf{207{,}31 \pm 41{,}80}$ & -- & -- \\
\bottomrule
\end{tabular}
\end{table}

\noindent\textit{Observação (Relaxada):} Considerando apenas o deslocamento interno entre vítimas dentro de cada cluster (sem a aresta de entrada), o custo A* médio por sequência foi de $188{,}61 \pm 43{,}62$. Os custos totais por agente, incluindo retorno à base e ações \texttt{first\_aid()}, foram: \texttt{SOC\_1} $= 528{,}35$ u.t. (retorno $62{,}72$), \texttt{SOC\_2} $= 432{,}63$ u.t. (retorno $38{,}38$), \texttt{SOC\_3} $= 709{,}35$ u.t. (retorno $41{,}90$), \texttt{SOC\_4} $= 557{,}55$ u.t. (retorno $37{,}16$) e \texttt{SOC\_5} $= 703{,}71$ u.t. (retorno $61{,}02$), todos muito abaixo do limite de $2000$ u.t.

\begin{table}[H]
\centering
\caption{Resultados de socorro por sequência -- Configuração \textbf{Restrita} ($T_{\text{lim}}^{\text{exp}}=400$, $T_{\text{lim}}^{\text{soc}}=200$).}
\label{tab:soc_restrita}
\small
\begin{tabular}{c c r r r r r r r r}
\toprule
\multirow{2}{*}{\textbf{Seq.}} & \multirow{2}{*}{\textbf{Agente}} & \multicolumn{4}{c}{\textbf{Número de vítimas}} & \multirow{2}{*}{\textbf{\shortstack{Total\\Vítimas}}} & \multirow{2}{*}{\textbf{\shortstack{Custo\\Trajeto A*}}} & \multirow{2}{*}{\textbf{\shortstack{\textit{sobr}\\Média}}} & \multirow{2}{*}{\textbf{\shortstack{\textit{sobr}\\Desvio padrão}}} \\
\cmidrule(lr){3-6}
 &  & \cellcolor{vdcol!35}\textbf{VD} & \cellcolor{amcol!45}\textbf{AM} & \cellcolor{vmcol!35}\textbf{VM} & \cellcolor{prcol!80}\textcolor{white}{\textbf{PR}} &  &  &  &  \\
\midrule
1 (C3)  & \texttt{SOC\_1} &  8 & 6 & 0 & 0 & 14 &  97,62 & 0,8807 & 0,0756 \\
2 (C8)  & \texttt{SOC\_1} &  0 & 0 & 5 & 1 &  6 &  68,65 & 0,4183 & 0,0790 \\
3 (C11) & \texttt{SOC\_2} &  5 & 5 & 1 & 0 & 11 & 103,65 & 0,8873 & 0,1079 \\
4 (C1)  & \texttt{SOC\_2} &  0 & 0 & 1 & 0 &  1 &  10,75 & 0,5500 & 0,0000 \\
5 (C10) & \texttt{SOC\_3} &  8 & 4 & 0 & 0 & 12 &  84,50 & 0,8842 & 0,0910 \\
6 (C7)  & \texttt{SOC\_3} &  0 & 1 & 2 & 7 & 10 &  81,73 & 0,3540 & 0,1939 \\
7 (C2)  & \texttt{SOC\_4} & 11 & 9 & 3 & 0 & 23 &  86,75 & 0,8509 & 0,1001 \\
8 (C6)  & \texttt{SOC\_4} &  0 & 0 & 7 & 7 & 14 &  42,88 & 0,3564 & 0,1288 \\
9 (C9)  & \texttt{SOC\_5} &  4 & 2 & 1 & 0 &  7 &  78,53 & 0,8300 & 0,1199 \\
10 (C4) & \texttt{SOC\_5} &  0 & 0 & 0 & 5 &  5 &  41,85 & 0,2400 & 0,0600 \\
\midrule
\multicolumn{2}{c}{\textbf{Total / $\mu \pm \sigma$}} & \textbf{36} & \textbf{27} & \textbf{20} & \textbf{20} & $\mathbf{10{,}30 \pm 5{,}80}$ & $\mathbf{69{,}69 \pm 27{,}63}$ & -- & -- \\
\bottomrule
\end{tabular}
\end{table}

\noindent\textit{Observação (Restrita):} O custo A* interno (sem a aresta de entrada) teve média de $50{,}01 \pm 21{,}69$. Os agentes \texttt{SOC\_1} ($196{,}28/200$, retorno $10{,}00$) e \texttt{SOC\_3} ($192{,}74/200$, retorno $4{,}50$) concluíram integralmente seus dois clusters atribuídos. Já \texttt{SOC\_2} ($198{,}52/200$, retorno $72{,}12$), \texttt{SOC\_4} ($199{,}88/200$, retorno $33{,}25$) e \texttt{SOC\_5} ($177{,}30/200$, retorno $44{,}92$) acionaram a interrupção preventiva do trajeto durante o segundo cluster (C1, C6 e C4, respectivamente; C5 não chegou a ser iniciado) para garantir o retorno seguro à base sem esgotamento de bateria.

\section{Resultados acumulados do sistema}

A Tabela~\ref{tab:exp_agentes} detalha as vítimas encontradas por agente explorador discriminadas por classe de triagem, bem como o cálculo de sobreposição conforme a fórmula:
\[
    \text{sobreposição} = \left(\frac{V_{e1} + V_{e2} + V_{e3} + V_{e4} + V_{e5}}{V_e}\right) - 1.
\]
Na configuração Relaxada, $\text{sobreposição} = \left(\frac{70 + 102 + 60 + 103 + 75}{410}\right) - 1 = 0{,}0000$; na configuração Restrita, $\text{sobreposição} = \left(\frac{29 + 44 + 24 + 18 + 16}{131}\right) - 1 = 0{,}0000$. A divisão em faixas verticais com leitura restrita à própria faixa eliminou completamente a duplicação de leituras.

\begin{table}[H]
\centering
\caption{Vítimas encontradas por agente explorador discriminadas por triagem (\texttt{tri}).}
\label{tab:exp_agentes}
\small
\begin{tabular}{l c r r r r r r}
\toprule
\textbf{Config.} & \textbf{Agente} & \textbf{VD} & \textbf{AM} & \textbf{VM} & \textbf{PR} & \textbf{Total $V_{ei}$} & \textbf{Tempo gasto / $T_{\text{lim}}$} \\
\midrule
\multirow{5}{*}{Relaxada}
 & \texttt{EXP\_1} & 21 & 23 & 10 & 16 &  70 & 1531,03 / 4000 \\
 & \texttt{EXP\_2} & 24 & 26 & 34 & 18 & 102 & 1471,01 / 4000 \\
 & \texttt{EXP\_3} & 16 & 10 & 17 & 17 &  60 & 1634,21 / 4000 \\
 & \texttt{EXP\_4} & 25 & 26 & 26 & 26 & 103 & 1638,96 / 4000 \\
 & \texttt{EXP\_5} & 14 & 20 & 24 & 17 &  75 & 1629,16 / 4000 \\
\midrule
\multirow{5}{*}{Restrita}
 & \texttt{EXP\_1} & 12 &  7 &  4 &  6 &  29 &  391,60 / 400  \\
 & \texttt{EXP\_2} & 11 & 13 & 15 &  5 &  44 &  393,34 / 400  \\
 & \texttt{EXP\_3} &  7 &  3 &  5 &  9 &  24 &  393,31 / 400  \\
 & \texttt{EXP\_4} &  4 &  4 &  5 &  5 &  18 &  393,41 / 400  \\
 & \texttt{EXP\_5} &  3 &  4 &  4 &  5 &  16 &  392,81 / 400  \\
\bottomrule
\end{tabular}
\end{table}

A Tabela~\ref{tab:acumulado} consolida os resultados acumulados de exploração e socorro do sistema multiagente completo para as duas configurações.

\begin{table}[H]
\centering
\caption{Resultados acumulados do sistema multiagente (cenário \texttt{75x75\_410v}, total de $410$ vítimas).}
\label{tab:acumulado}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{l r r r r r r r | r r r r r r r}
\toprule
\multirow{2}{*}{\textbf{Config.}} & \multicolumn{7}{c|}{\textbf{EXPLORAÇÃO}} & \multicolumn{7}{c}{\textbf{SOCORRO}} \\
\cmidrule(lr){2-8}\cmidrule(lr){9-15}
 & \cellcolor{vdcol!35}\textbf{VD} & \cellcolor{amcol!45}\textbf{AM} & \cellcolor{vmcol!35}\textbf{VM} & \cellcolor{prcol!80}\textcolor{white}{\textbf{PR}} & \textbf{\shortstack{Total\\$V_e$}} & \textbf{\shortstack{\%\\$V_e$}} & \textbf{\shortstack{Sobre-\\posição}}
 & \cellcolor{vdcol!35}\textbf{VD} & \cellcolor{amcol!45}\textbf{AM} & \cellcolor{vmcol!35}\textbf{VM} & \cellcolor{prcol!80}\textcolor{white}{\textbf{PR}} & \textbf{\shortstack{Total\\$V_s$}} & \textbf{\shortstack{\%\\$V_s$}} & \textbf{$V_s / V_e$} \\
\midrule
\textbf{Relaxada} & 100 & 105 & 111 & 94 & 410 & 100,00\% & 0,0000 & 100 & 105 & 111 & 94 & 410 & 100,00\% & 1,0000 \\
\textbf{Restrita} &  37 &  31 &  33 & 30 & 131 &  31,95\% & 0,0000 &  36 &  27 &  20 & 20 & 103 &  25,12\% & 0,7863 \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Discussão: a diferença entre Relaxada e Restrita foi linear?}

\textbf{Não, a diferença entre as configurações Relaxada e Restrita foi fortemente não linear.} Embora o limite de tempo tenha sido reduzido por um fator exato de $10\times$ em ambas as fases ($4000 \to 400$ u.t. na exploração e $2000 \to 200$ u.t. no socorro), uma relação linear implicaria localizar e salvar apenas $10\%$ do observado na configuração Relaxada ($41$ vítimas). Na prática, a configuração Restrita localizou $131$ vítimas ($31{,}95\%$, redução de apenas $3{,}13\times$) e salvou $103$ vítimas ($25{,}12\%$, redução de $3{,}98\times$), mantendo elevada eficiência relativa de salvamento ($V_s / V_e = 78{,}63\%$). Três fatores explicam essa não linearidade:

\begin{enumerate}
    \item \textbf{Efeito de saturação na configuração Relaxada:} Na configuração Relaxada, o orçamento de tempo excede amplamente o mínimo necessário para cobrir o ambiente. Os exploradores cobriram $100\%$ do grid consumindo entre $1471{,}0$ e $1639{,}0$ u.t. (média de $39{,}5\%$ do limite de $4000$ u.t.), enquanto os socorristas salvaram todas as $410$ vítimas consumindo entre $432{,}6$ e $709{,}4$ u.t. (média de $29{,}3\%$ do limite de $2000$ u.t.). Uma vez atingido o teto de $100\%$ das vítimas, o tempo adicional não produz ganho proporcional; comparando-se o tempo \textit{efetivamente consumido} na exploração ($\approx 1581$ u.t. em média contra $\approx 393$ u.t. na Restrita, razão de $4{,}02\times$), a queda de $410 \to 131$ ($3{,}13\times$) aproxima-se muito mais da proporção de tempo ativo.
    \item \textbf{Custos fixos de deslocamento de ida e volta à base:} Na configuração Restrita, a parcela fixa de bateria gasta para ir da base até a extremidade de cada faixa ou cluster e retornar com segurança à base representa fração significativa do orçamento total. Na exploração, os exploradores nas faixas mais distantes da base (\texttt{EXP\_4} e \texttt{EXP\_5}) gastam mais tempo no trajeto de ida/volta e encontram menos vítimas ($18$ e $16$) do que \texttt{EXP\_2} ($44$), cuja faixa contém a base. De modo análogo, no socorro, \texttt{SOC\_2} consumiu $72{,}12$ u.t. ($36{,}1\%$ de sua bateria) apenas no retorno à base após a interrupção.
    \item \textbf{Impacto da estratégia de sequenciamento sob restrição severa:} Como o primeiro cluster de cada socorrista é escolhido pelo maior $\widehat{\text{sobr}}$ médio e as rotas internas são minimizadas via Vizinho Mais Próximo + 2-opt, a perda de vítimas na configuração Restrita não foi uniforme entre as classes de triagem: o sistema salvou $97{,}3\%$ das vítimas verdes encontradas ($36/37$) e $87{,}1\%$ das amarelas ($27/31$), concentrando as interrupções por tempo nos clusters secundários de menor sobrevivência média (vermelhas $20/33$ e pretas $20/30$). Com isso, recuperou-se $84{,}03\%$ da soma total de probabilidade de sobrevivência disponível entre as vítimas encontradas ($70{,}87$ de $84{,}34$), evidenciando ganho de eficiência não linear da combinação de clusterização, sequenciamento e A* sob restrição severa de recursos.
\end{enumerate}

\end{document}
