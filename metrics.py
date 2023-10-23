# 1 - Recompensa total por dia de experimento (tanto a geral quanto a de cada device atuador)
# 2 - Probabilidade de ON para cada device (comparação entre o padrão do dataset e o das recomendações)
# 3 - Acurácia por dia de experimento (tanto a geral quanto a de cada device atuador)
# 4 - Recompensa média para cada dia de experimento (tanto a geral quanto a de cada device atuador) ???

# - Observar se com a alteração de padrões de comportamento dentre os moradores da casa, as métricas ficam piores
# - Caso fiquem piores, verificar o tempo de experimento que elas levam para convergirem novamente à boas métricas
# - Testar os 2 algoritmos e os dois mecanismos de seleção de ações (talvez seja necessário implementar mais 2
#   mecanismos de seleção de ações que alterem o T ou epsilon de acordo com as métricas de validação do momento