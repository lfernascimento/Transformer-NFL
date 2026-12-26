# NFL Transformers: todos os testes em detalhe

Testes de 24 e 25/12/2026. "Erro" é o erro médio absoluto da margem, em pontos (menor é melhor). Os backtests usam o QB que de fato começou e a linha de fechamento.

## Parte A: como o modelo atual se sai

### A1. Semana 15 contra o spread (`week15.py`)
- **Como:** o lado do modelo em cada um dos 16 jogos.
- **Resultado:** 12-4; diferença de 1,5+ pontos: 7-3; top 5 diferenças: 3-2.
- **Leitura:** uma semana só. O treino vai até 2022, então o modelo não tinha visto esses jogos.

### A2. Spread em 2024–2026 (`week15.py`, `season2026.py`)

| Filtro | 2024 | 2025 | 2026 |
|---|---|---|---|
| Todos | 140-141 (49,8%) | 147-137 (51,8%) | 108-109 (49,8%) |
| Diferença 1,5+ | 92-85 (52,0%) | 75-91 (45,2%) | 64-65 (49,6%) |
| Diferença 3+ | 49-42 (53,8%) | 34-36 (48,6%) | 32-32 (50,0%) |

- **Leitura:** abaixo dos 52,4% necessários no total. Diferenças maiores não ajudaram de forma consistente.

### A3. Semanas boas e ruins
- De 2-12 (semana 6) a 12-4 (semana 15).
- Depois de semana positiva: 46-54. Depois de semana negativa: 55-47.
- Favoritos 39-37, azarões 69-72; mandantes 46-51, visitantes 62-58.
- **Leitura:** não achamos padrão que permita prever uma semana boa.

### A4. Vencedores e margem em 2026
- Vencedor certo: 66,2% (linha: 67,1%).
- Erro: 9,59 (linha: 9,34).

### A5. Palpites da semana (`favorites.py`, 2024–2026)

| Por semana | Maiores diferenças (spread) | Mais confiantes (vencedor) |
|---|---|---|
| Top 3 | 52,6% | 80,1% |
| Top 4 | 50,0% | 77,9% |
| Top 5 | 48,9% | 77,7% |
| Top 6 | 48,3% | 76,4% |

### A6. Moneyline (`moneyline.py`, `vencedores2026.py`)

| Por semana (2024–2026) | Retorno do modelo por R$100 | Favoritos da linha |
|---|---|---|
| Top 3 | +2,61 | -3,11 |
| Top 4 | +1,41 | -0,41 |
| Top 5 | +3,66 | +0,27 |
| Top 6 | +3,23 | -0,39 |

- **Só 2026:** todos os jogos -1,06; top 3 -1,77; top 5 -1,27.
- **Leitura:** acertar muito não garante lucro, e o ganho de 2024–2026 não apareceu em 2026.

### A7. Movimento da linha (`movement.py`)
- **Ideia:** a linha se move na direção do modelo?
- **Resultado:** 1 de 1 jogo. Não diz nada ainda.

## Parte B: tentativas de melhorar

### B1. Estatísticas extras (`featurelab.py`)
- **Ideia:** EPA em early downs, success rate, jogadas explosivas, sacks, QB hits e turnovers.
- **Como:** ridge prevendo o resíduo da linha, 2019–2023.
- **Resultado:** atual 9,890; com estatísticas 9,892; com cruzamentos 9,901; linha sozinha 9,878.
- **Leitura:** sem ganho.

### B2. Lesões (`featurelab.py`)
- **Como:** a medida de ausências do `sim.py`, por grupo de posição.
- **Resultado:** 9,900 contra 9,890, mesmo sabendo quem de fato jogou.
- **Leitura:** ausências não acrescentam ao que a linha já sabe. Sobre o ridge, sem a linha, elas ajudaram (E1).

### B3. Totais (`totals.py`)

| Temporada | Acerto over/under | Erro modelo | Erro linha |
|---|---|---|---|
| 2024 | 50,7% | 10,01 | 9,77 |
| 2025 | 48,8% | 10,92 | 10,42 |
| 2026 | 45,1% | 11,38 | 10,39 |

### B4. Mistura com a linha (`blend.py`)
- **Como:** peso escolhido em 2023: 10% modelo.

| Temporada | Linha | Modelo | Mistura |
|---|---|---|---|
| 2024 | 9,704 | 9,976 | 9,688 |
| 2025 | 9,670 | 10,051 | 9,679 |
| 2026 | 9,344 | 9,589 | 9,354 |

- **Leitura:** empate com a linha.

### B5. Treino mais recente (`run_test.py`)
- **Como:** treino até 2023, teste de 2025 em diante.
- **Resultado:** 9,846 contra 9,848 (linha 9,527). Sem ganho.

### B6. QB dos jogos passados (`qb_test.py`)
- **Ideia:** uma derrota com o reserva não deve pesar como uma com o titular.
- **Como:** dois números a mais por jogo: rating do QB daquele jogo contra o atual, e se é o mesmo.

| Período | Atual | Com QB |
|---|---|---|
| 2023 | 10,255 | 10,199 |
| 2024 em diante | 9,894 | 9,851 |

- **Leitura:** ganho pequeno nos dois períodos.

### B7. Detalhes das chamadas no encoder (`calls_test.py`)
- **Como:** 14 entradas novas sobre a jogada anterior (shotgun, no-huddle, profundidade, direção).
- **Resultado:** loss 0,5002 contra 0,4926; acerto 73,9% contra 74,2%.

### B8. Matchup com ridge (`matchup_test.py`, `both_test.py`)
- **Chamadas do ataque x o que a defesa cede:** 10,157 para 10,150 (2019–2023); 9,905 para 9,897 (2024+).
- **Com blitz e box (FTN, desde 2022):** 9,895 para 9,897 (2024+).

### B9. Matchup no transformer (`transformer_matchup.py`)
- **Como:** 120 entradas novas, cinco chamadas em três situações para os dois lados. Sem blitz e box.
- **Resultado:** 10,431 contra 10,255 (2023); 9,915 contra 9,894 (2024+). Piorou.

### B10. Dados desde 2006 (`expand_test.py`, `big_matchup.py`)

| Versão | 2023 | 2024 em diante |
|---|---|---|
| Atual | 10,255 | 9,894 |
| Desde 2006 | 10,334 | 9,863 |
| 2006 + matchup | 10,393 | 9,887 |

- O encoder melhorou na previsão de jogadas (~0,487 contra 0,493), sem ganho claro na margem.

### B11. Fine-tuning (`finetune_test.py`)
- **Como:** última camada do encoder treinada junto com o `TeamNet`.
- **Resultado:** seed 0 em 2023: 10,30 contra 10,34. Interrompido; 2024+ não medido.

### B12. Rede maior (`rede_maior.py`)

| Período | Atual | Maior |
|---|---|---|
| Treino | 10,034 | 10,056 |
| 2023 | 10,255 | 10,262 |
| 2024 em diante | 9,894 | 9,937 |

### B13. Margem "sem sorte" (`sem_sorte.py`)
- **Ideia:** só jogadas com o jogo em disputa, sem chutes, e todo fumble valendo o mesmo.

| Versão (ridge) | 2019–2023 | 2024 em diante |
|---|---|---|
| Só margem real | 10,244 | 9,997 |
| Só margem sem sorte | 10,263 | 10,044 |
| Atual | 10,157 | 9,905 |
| Atual + sem sorte | 10,146 | 9,901 |

## Parte C: diagnóstico (`diagnostico.py`)

| Período | Modelo | Linha | Diferença |
|---|---|---|---|
| Treino 2017–2022 | 10,034 | 9,892 | +0,142 |
| 2023 | 10,255 | 9,984 | +0,271 |
| 2024 em diante | 9,894 | 9,590 | +0,304 |

O modelo perde para a linha até no treino, então o problema principal não é decorar. A hipótese mais provável é falta de informação somada ao ruído dos jogos, mas isso não está provado. A diferença para a linha também dobra fora do treino (0,14 para 0,30), então overfitting ou mudança entre temporadas podem pesar.

## Parte E: outra rodada de testes (24 e 25/12)

O protocolo aqui é outro, então os números não se comparam diretamente com os das partes A a C.

### E1. Titulares ausentes (`players.py`)
- **Como:** titulares (metade ou mais dos snaps) fora ou de volta, por posição, somados ao ridge.

| Período | Ridge | Com ausências |
|---|---|---|
| 2017–2023 | 10,172 | 10,125 |
| 2024 em diante | 9,883 | 9,749 |

- **Leitura:** ganho pequeno, claro só de 2024 em diante. A primeira versão deu 9,47 porque vazava o resultado (reservas entram mais em jogo decidido) e foi corrigida.

### E2. Valor por produção (`values.py`)
- **Como:** EPA de skill players e sacks e hits do pass rush, além dos snaps.
- **Resultado:** 10,125 para 10,130 (2017–2023); 9,749 para 9,718 (2024+). Sem ganho claro.

### E3. Unidade contra unidade (`matchups.py`)
- **Como:** passe, corrida, pressão e explosivas do ataque contra a defesa adversária, e ausências contra o adversário.
- **Resultado:** 10,124 para 10,140 (2017–2023); 9,761 para 9,775 (2024+). Boosted trees: 10,243 e 9,904. Sem ganho.

### E4. Esquemas (`schemes.py`)
- **Como:** desempenho contra man/zone, cobertura, box, blitz, personnel e formação.
- **Resultado:** 10,124 para 10,137 (2017–2023); 9,903 para 9,878 (2024–2025).
- **Leitura:** a vantagem contra um visual quase não se repete entre semanas pares e ímpares (correlação perto de 0; ataque em geral: 0,59).

### E5. Valor dos jogadores em campo (`player_value.py`)
- **Como:** ridge nas jogadas com os 22 jogadores (2016–2025). Previsão congelada antes da temporada, jogos da semana 2 em diante.

| Período | Sem valores | Com valores |
|---|---|---|
| 2021–2023 | 10,456 | 10,390 |
| 2024–2026 | 10,766 | 10,607 |
| 2026 | 9,817 | 9,568 |

- **Leitura:** ganho pequeno, claro só em 2024–2026. Embaralhar os valores entre jogadores tira o ganho.

### E6. Transformer com os 22 jogadores (`player_net.py`)

| Versão | 2021–2023 | 2024–2026 |
|---|---|---|
| Valores simples | 10,390 | 10,607 |
| Valores + transformer | 10,510 | 10,684 |
| Só transformer | 10,521 | 10,852 |

- **Leitura:** não ajudou, nem por jogada. Testada uma versão pequena, sem ajuste.

### E7. Mando de campo (`homefield.py`)
- O modelo dá 1,4 ponto ao mandante. Mando por time: 10,174 e 9,883. Altitude de Denver: 10,175 e 9,896 (contra 10,172 e 9,883). Sem ganho.

### E8. Outros
- **Ratings atualizados toda semana contra congelados antes da temporada:** 10,61 para 9,87 (2024+). Foi o maior ganho.
- **Attention pooling (`team2.py`):** 10,10 contra 9,89 (2024+). Piorou.
- **Lesões e deriva na simulação de temporada (`sim.py`):** quase não mudou o erro de vitórias.
- **Ajustes de pré-temporada (`preseason test.py`):** carryover, mais temporadas, QB novato, fumbles e técnico novo. Nenhum ficou.

### E9. Alvo auxiliar no TeamNet (`team_aux.py`)
- **Como:** além do placar, prever o EPA de passe e de corrida de cada ataque no jogo. Peso escolhido em 2023, 5 seeds.

| Peso | 2023 | 2024 em diante |
|---|---|---|
| 0 | 10,240 | 9,914 |
| 0,1 (escolhido) | 10,235 | 9,917 |
| 0,3 | 10,237 | 9,926 |
| 1,0 | 10,236 | 9,922 |

- **Leitura:** sem ganho. O erro nos duelos foi 0,954 (1,000 = chutar a média).

### E10. Alvo para escolher vencedores (`winners.py`)
- **Como:** ridge treinado em três alvos, comparado com a linha, 2024 em diante.

| Alvo | Acertos | Brier | Nos palpites diferentes da margem |
|---|---|---|---|
| Margem | 67,1% | 0,2137 | |
| Vencedor | 66,0% | 0,2184 | 21 de 51 |
| Linha como professora | 65,5% | 0,2138 | 8 de 29 |
| Linha de fechamento (referência) | 67,9% | 0,2089 | 53 de 100 |

- **Leitura:** a margem continua sendo o melhor alvo.

## Parte F: ainda não testado
- Jogadores dentro do `TeamNet`.
- Cobertura defensiva durante a temporada atual.
- Relatório de lesões nos palpites semanais.
- Fine-tuning das 4 camadas.
- Descanso, clima e arbitragem.
- Linha do início da semana, com mais jogos.