# NFL Transformers (`TeamNet`) — v2.0

Modelo neural baseado em **Transformers** com cabeça Gaussiana bivariada heteroscedástica ($\mu, \sigma, \rho$) para previsão de margens, probabilidades de vitória (*Moneyline*) e *spread* (ATS) na NFL. Este repositório documenta a arquitetura, o fluxo de produção e uma **auditoria rigorosa** de vazamento de dados (*data leakage*), ablação de features, *proper scoring rules* e testes *walk-forward* contra o mercado de fechamento.

---

## 1. Arquitetura e Protocolo de Validação

- **Encoder de jogadas (`play_encoder.pt`):** pré-treinado exclusivamente com temporadas **2016–2022**.
  - *Ressalva de vazamento:* embora os pesos não tenham sido ajustados em jogos de 2023+, o critério de parada (*early stopping*) monitorou a temporada **2023**, que também atua como conjunto de validação na seleção de flags do `TeamNet`.
- **Cabeça Bivariada Heteroscedástica + Multi-Task v2.0 (`--aux-epa --aux-w=1.0`):**
  - Estima simultaneamente médias ($\mu_h, \mu_a$), desvios-padrão ($\sigma_h, \sigma_a$) e correlação ($\rho$) entre os placares das equipes.
  - Em **v2.0**, cabeças auxiliares de **`EPA/play`** (passagem e corrida filtradas para *garbage time*, `5%–95% WP`) compartilham o mesmo *backbone* do Transformer.
  - *Ressalva de seleção:* o hiperparâmetro `--aux-w` foi testado olhando o período **2024+**, o mesmo conjunto usado na avaliação fora da amostra.
- **Validação:** temporada **2023** (`285` jogos com margem e linha disponíveis).
- **Out-of-Sample (OOS):** temporadas **2024–2026** (`810` jogos até a Semana 16 de 2026).
- **Clima em tempo real (`Open-Meteo`):** para jogos futuros com `roof == 'outdoors'`, `fetch_weather.py` consulta temperatura (°F), vento (mph) e precipitação previstos para o horário do kickoff (`America/New_York`), e `apply_weather.py` atualiza apenas `data.pkl["left"]`. Estádios `dome` ou retráteis/fechados mantêm o padrão neutro (`70.0°F / 0.0 mph`).
  - *Ressalva de simetria treino/produção:* no backtest histórico, `--with-weather` utiliza o **clima medido** durante o jogo (`nflverse`). Em produção, apenas a **previsão pré-jogo** está disponível — portanto, o impacto histórico de clima é otimista em relação ao ambiente ao vivo.

---

## 2. Avaliação do Modelo

![Avaliação do Modelo NFL Transformers](nfl_report_v2.png)
![Calibração e Erro Acumulado v2.0](v2_backtest.png)
> **Nota sobre os modelos no relatório (`pred_v2_ml.pkl` vs. `pred_v2_ats.pkl`):**
> - **Independent (`pred_v2_ml.pkl`):** não recebe a linha de fechamento como entrada; usado para previsão pura de vencedores (*Moneyline*).
> - **Anchored (`pred_v2_ats.pkl`):** usa `--anchor`, recebendo a linha de fechamento como entrada e prevendo apenas uma correção residual sobre ela.


### 2.1 Comparativo Geral e *Proper Scoring Rules* (`2024+` OOS, `n=810`)

| Modelo | MAE | Brier Score | Log-Loss | Margin NLL | avgSD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Vegas — Moneyline sem vig (mercado real de vencedor)** | — | `0.2069` | — | — | — |
| **Vegas — Linha de Fechamento (SD fixo via spread)** | `9.552` | `0.2079` | `0.6029` | `3.930` | `12.75` |
| **Baseline Ridge** | `9.859` | — | — | — | — |
| **TeamNet Independente v2.0 (`--aux-w=1.0`, sem `--anchor`)** | `9.760` | `0.2111` | `0.6108` | `3.947` | `12.99` |
| **TeamNet Ancorado Baseline (sem `--aux-epa`)** | `9.539` | `0.2074` | `0.6019` | `3.930` | `12.94` |
| **TeamNet v2.0 Ancorado (`+ --aux-epa --aux-w=1.0`)** | `9.532` | `0.2064` | `0.5996` | `3.928` | `12.75` |

**Pontos de atenção e leitura realista:**
- **Brier Score vs. mercado real:** contra a probabilidade derivada do spread (`0.2079`), o ancorado v2.0 (`0.2064`) parece melhor. Porém, contra o **moneyline sem vig (`0.2069`)** — que é o mercado de fato para vencedor — a diferença é de apenas **`0.0005`**, ou seja, **praticamente empate**.
- **Ancoragem:** o modelo ancorado (`--anchor`) recebe a linha de fechamento como entrada e prevê apenas uma correção residual sobre ela.
- **MAE:** o intervalo de confiança de 95% do ancorado v2.0 contra a linha de fechamento (`[-0.069, +0.027]`) **inclui zero**.
- **Vencedores (ML):** o modelo **independente v2.0** acerta **`546/807` (`67.7%`)** vencedores, contra **`551/807` (`68.3%`)** de Vegas.
- **Alinhamento com logs da Semana 17:** os logs congelados da Semana 17 (`log_ml_wx.csv` e `log_ats_wx.csv`) foram gerados **sem `--aux-epa`**. Para os picks oficiais da Semana 17 (`LAC`, `NYJ`, `TEN`, `PHI`), utilize a imagem `week17.png` atualizada.

### 2.2 Sweep do Peso Auxiliar `--aux-w` (Ancorado, `2024+`)

> *Nota:* estes valores foram medidos em `2024+` (mesmo período da avaliação final), portanto servem apenas como registro de sensibilidade.

| `--aux-w` | MAE | Brier | Log-Loss | mNLL | avgSD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0.10` | `9.536` | `0.2064` | `0.5996` | `3.927` | `12.70` |
| `0.25` | `9.537` | `0.2064` | `0.5995` | `3.927` | `12.75` |
| `0.50` | `9.536` | `0.2066` | `0.6000` | `3.928` | `12.81` |
| `1.00` | `9.532` | `0.2064` | `0.5996` | `3.928` | `12.75` |

### 2.3 Ablação de Flags (`TeamNet` Independente — sem `--anchor`, v1)

Cada flag foi removida individualmente do pacote completo para isolar seu efeito real em validação (`2023`) e OOS (`2024+`):

| Configuração | MAE 2023 (Val) | MAE 2024+ (OOS) | ML 2024+ | ATS 2024+ | Δ MAE 2023 vs. FULL | Δ MAE 2024+ vs. FULL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FULL` (`ridge+qb+wx+situ`, `k=16`, `decay=0.10`)** | 10.237 | **9.753** | 67.2% | **51.4%** | — | — |
| `- qb` | 10.268 | 9.826 | 66.2% | 50.6% | `+0.031` | `+0.073` |
| `- weather` | 10.262 | 9.784 | 66.3% | 51.3% | `+0.025` | `+0.031` |
| `- situational` | **10.211** | 9.776 | 67.4% | 50.9% | `-0.026` | `+0.023` |
| `- decay` (`decay=0.0`) | 10.235 | 9.762 | **67.5%** | 51.3% | `-0.002` | `+0.009` |
| `SOLO ridge` | 10.255 | 9.865 | 66.5% | 50.4% | `+0.018` | `+0.112` |

**Leitura técnica:**
- **`--with-qb`:** maior efeito em `2024+` (`-0.073` MAE, `+1.0%` ML, `+0.8%` ATS), mas efeito pequeno em `2023` (`-0.031` MAE).
- **`--with-weather`:** segundo maior efeito consistente (`-0.025` em `2023`, `-0.031` e `+0.9%` ML em `2024+`), porém próximo da variância entre *seeds* do `TeamNet` (`10.24` a `10.42` em `2023`) e medido sobre clima observado (não previsto).
- **`--situational` e `--decay`:** impacto praticamente neutro na validação de `2023` (remover `--situational` **melhorou** `2023` de `10.237` para `10.211`, e `FULL` superou `SOLO ridge` por apenas `0.018` em `2023`).

### 2.4 Testes Rejeitados (*Walk-Forward* e Residual)

Nenhuma das hipóteses abaixo entregou ganho consistente fora da amostra; todas foram mantidas fora do pipeline de produção:

#### A. Lesões/Inativos: Contagem Simples vs. Ponderado por `snap_counts` (`test_inj_snaps.py`)
*Walk-forward sem vazamento (`2023–2024 → 2025` e `2023–2025 → 2026`, média móvel de `snap_pct` das últimas 6 semanas anteriores ao jogo).*
Média `|diff|` entre times: simples `[0.619, 0.863, 0.817, 0.756]` vs. snaps `[0.393, 0.360, 0.361, 0.402]` (`ol`, `skill`, `front7`, `db`).

| Modelo (`2025–2026`) | Método | MAE Base → Ajustado | Linha | ATS | ML |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Winners (`pred_ml.pkl`, `alpha=500`)** | Simples (bruto) | `9.6625 → 9.6604` | `9.4695` | `51.7%` (`266-249`) | `67.0%` |
| **Winners (`pred_ml.pkl`, `alpha=500`)** | Ponderado (`snaps`) | `9.6625 → 9.6646` | `9.4695` | `50.7%` (`261-254`) | `66.7%` |
| **Ancorado (`pred_ats.pkl`, `alpha=1000`)** | Simples (bruto) | `9.4579 → 9.4546` | `9.4695` | `53.0%` (`273-242`) | `66.7%` |
| **Ancorado (`pred_ats.pkl`, `alpha=1000`)** | Ponderado (`snaps`) | `9.4579 → 9.4531` | `9.4695` | `52.6%` (`271-244`) | `66.7%` |

- *Nota sobre estabilidade:* ponderar por `snap_counts` estabilizou os coeficientes de `db` (no ancorado, de `-0.072 → +0.095` no bruto para **`+0.201 → +0.285`**), `skill` (`+0.255 → +0.282`) e `front7` (`+0.166 → +0.180`), mas não se converteu em melhora prática de MAE (`-0.0015`) nem de ATS (`-0.4%`) sobre o relatório simples.

#### B. Descanso, Viagem/Fuso e Reversão de Jogos de 1 Posse (`test_rest_reversion.py`)
*Ridge ajustado no residual de `pred.pkl` (`withAnchor=True`, `K=16`, `decay=0.10`), treino `2017–2022` → validação `2023` (`285j`) e OOS `2024+` (`810j`).*

| Grupo (`alpha=1000`, melhor configuração) | MAE 2023 (Base → Aj.) | ATS 2023 | MAE 2024+ (Base → Aj.) | ATS 2024+ |
| :--- | :---: | :---: | :---: | :---: |
| **Descanso + Viagem + Body Clock** | `9.9851 → 9.9837` (`-0.0014`) | `52.4% → 50.6%` | `9.5483 → 9.5599` (`+0.0116`) | `49.7% → 50.8%` |
| **Reversão de 1 posse (`close_luck_diff`)** | `9.9851 → 9.9850` (`-0.0001`) | `52.4% → 51.7%` | `9.5483 → 9.5499` (`+0.0016`) | `49.7% → 50.8%` |
| **Tudo junto** | `9.9851 → 9.9843` (`-0.0008`) | `52.4% → 51.7%` | `9.5483 → 9.5619` (`+0.0136`) | `49.7% → 51.1%` |

- *Leitura:* os sinais econômicos vieram na direção esperada (ex.: `close_luck_diff = -0.938` em `alpha=100`), mas já estavam precificados pela linha de fechamento e apenas adicionaram ruído em `2024+`.

Para o histórico completo de testes, hipóteses descartadas e rodadas anteriores, veja [EXPERIMENTS.md](EXPERIMENTS.md).

---

## 3. Conclusão

Até o momento, **não há evidência estatística de vantagem sobre o mercado de fechamento de Vegas**. A v2.0 (`--aux-epa`) melhora levemente o ajuste probabilístico frente ao modelo anterior sem `--aux-epa`, mas empata na prática com o **moneyline sem vig** (`0.2064` vs. `0.2069` no Brier), tem intervalo de confiança incluindo zero no `MAE` (`[-0.069, +0.027]`) e fica abaixo de Vegas em acertos de vencedor no modelo independente (`546/807` vs. `551/807`). O principal mérito do projeto é **metodológico**: pré-treino restrito a `2016–2022`, uso de *proper scoring rules*, clima previsto (`Open-Meteo`) para jogos futuros *outdoor* e auditoria transparente contra o mercado real.

---

## 4. Fluxo de Produção e Reprodução

> **Logs oficiais:** `log_ml_wx.csv` e `log_ats_wx.csv`.
> *(O `prep.py` só baixa arquivos que não existem localmente — apague o `2026.csv.gz` antes de rodar para garantir a atualização. Nota: os logs congelados da Semana 17 foram gerados **sem** `--aux-epa`.)*

```powershell
# 1. Atualizar dados (apagar 2026.csv.gz para baixar a Semana 16), gerar EPA auxiliar e aplicar clima real (Open-Meteo)
Remove-Item -ErrorAction SilentlyContinue 2026.csv.gz
py prep.py
py make_aux_epa.py
py fetch_weather.py
py apply_weather.py

# 2. Modelo Winners (independente, sem --aux-epa)
py team.py --with-ridge --with-qb --with-weather --situational --k=16 --decay=0.10
Copy-Item pred.pkl pred_v2_ml.pkl
py log.py pred_v2_ml.pkl log_ml_wx.csv

# 3. Modelo ATS v2.0 (ancorado na linha de fechamento, com --aux-epa)
py team.py --with-ridge --with-qb --with-weather --anchor --aux-epa --aux-w=1.0
Copy-Item pred.pkl pred_v2_ats.pkl
py log.py pred_v2_ats.pkl log_ats_wx.csv

# 4. Gerar relatório visual
py make_report_v2.py
```

---

## 5. Instalação

```powershell
git clone [https://github.com/lfernascimento/Transformer-NFL.git](https://github.com/lfernascimento/Transformer-NFL.git)
cd Transformer-NFL
pip install numpy pandas scikit-learn torch matplotlib
```
