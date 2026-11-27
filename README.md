# SteamPulse ML — Recomendador Multi-Modal de Jogos da Steam

Sistema completo de **Machine Learning para recomendação de jogos da Steam** (26.837 títulos reais) com interface web interativa, explicável e **100% estática para hospedagem gratuita no GitHub Pages** (sem backend).

## Principais Recursos

- **Busca instantânea em 26.837 jogos** com ranking inteligente por relevância e popularidade.
- **Modelo Multi-Modal de 5 Espaços Vetoriais**:
  1. **Tags da Comunidade (42%)**: votos ponderados do SteamSpy (371 tags) com normalização Hellinger (`√(v / Σv)`) + IDF + **TruncatedSVD (80D)** (78,4% de variância explicada).
  2. **História & Descrição NLP (26%)**: limpeza de HTML/BBCode nas descrições + **TF-IDF (35.000 unigramas e bigramas)** + **LSA / TruncatedSVD (192D)**.
  3. **Gênero & Modo de Jogo (14%)**: gêneros oficiais + categorias reais de gameplay (Single-player, Co-op, Split-Screen, VR, etc.), filtrando ruído como *Trading Cards* e *Steam Cloud*.
  4. **Desenvolvedora & Publisher (10%)**: linhagem de estúdio com remoção automática de estúdios apenas de port (ex: *Aspyr (Mac)*, *Feral Interactive (Linux)*) e normalização de sufixos societários.
  5. **Perfil, Era & Escala (8%)**: similaridade por kernel **RBF** sobre ano de lançamento, faixa de preço, tempo mediano de jogo (com imputação por gênero), conquistas e porte.
- **Calibração Bayesiana SteamDB**: evita que jogos obscuros de 2 avaliações dominem o ranking, mantendo descoberta saudável no catálogo longo.
- **Explicabilidade (XAI) & Re-ranking em Tempo Real**: cada recomendação mostra o detalhamento visual de quanto cada sinal contribuiu, tags em comum e permite ajustar os 5 pesos ao vivo, filtrar por preço/plataforma/nota, alternar para **Joias Escondidas (Hidden Gems)** e usar o **Modo Mistura (Blend)** combinando até 3 jogos.
- **Aba "Análise & Modelo ML"**: gráficos do dataset e tabela completa do estudo de ablação.

## Resultados do Benchmark de Ablação (Title-Blind)

Avaliado em **312 jogos de 58 franquias** (sem usar o nome do jogo nas features) + amostra estratificada de **1.500 jogos**:

| Modelo | Franquia Hit@5 | Franquia Hit@10 | MRR@10 | Consist. Gênero | Fidelidade Tags | Qualidade Média | Cobertura |
|---|---:|---:|---:|---:|---:|---:|---:|
| Apenas Gênero & Modo | 19,9% | 27,6% | 12,0% | 95,1% | 41,4% | 64,6% | 28,7% |
| Apenas Desenvolvedora | 77,2% | 85,9% | 61,2% | 37,2% | 24,3% | 72,3% | 16,6% |
| Apenas História (NLP) | 79,5% | 83,3% | 72,6% | 49,8% | 37,3% | 64,8% | 36,6% |
| Apenas Tags (TF-IDF+LSA) | 82,1% | 86,2% | 75,9% | 74,9% | 80,3% | 64,6% | 38,4% |
| Ensemble Multi-Modal (Puro) | **91,0%** | 91,7% | 86,3% | 82,8% | 77,0% | 64,2% | 37,8% |
| **Ensemble Multi-Modal + Qualidade** | 90,7% | **92,3%** | **86,9%** | 81,9% | 76,6% | **70,5%** | 35,1% |

## Estrutura do Projeto

```text
├── ml/
│   └── train_recommender.py   # Pipeline completo: limpeza, treino, ablação e exportação
├── docs/                      # Site estático pronto para GitHub Pages
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   ├── .nojekyll
│   └── data/
│       ├── catalog.json       # Catálogo compacto de 26.837 jogos (~3.1 MB; ~0.8 MB gzip)
│       ├── featured.json      # Destaques iniciais
│       ├── model_stats.json   # Estatísticas EDA e métricas de ablação
│       └── shards/            # 64 shards (~399 KB cada) carregados sob demanda
├── requirements.txt
└── .gitignore
```

## Como Rodar Localmente

### 1. Visualizar o site localmente
```bash
python -m http.server 8000 --directory docs
```
Abra `http://localhost:8000` no navegador.

### 2. Re-treinar o modelo ML (opcional)
Com os CSVs originais em `steam_store_games/`:
```bash
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python ml\train_recommender.py
```

## Como Publicar no GitHub Pages (3 passos)

1. Crie um repositório no GitHub e faça push do projeto (`.gitignore` já exclui `.venv/` e os CSVs brutos de ~250 MB, mantendo o site leve e pronto em `docs/`).
2. No GitHub, acesse **Settings → Pages**.
3. Em **Build and deployment → Source**, selecione **Deploy from a branch**, escolha a branch `main` e a pasta **`/docs`**, e clique em **Save**.

Em cerca de 1 minuto o site estará publicado em `https://<seu-usuario>.github.io/<seu-repo>/`.
