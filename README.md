# Atividade 3 — Aprendizado Não Supervisionado (RealWaste)

Projeto da disciplina **DCT1401: Inteligência Artificial (UFRN)** para análise de redução de dimensionalidade (**PCA** e **t-SNE**) e agrupamento (**K-Means**, **Hierárquico Aglomerativo** e **DBSCAN**) sobre o conjunto de imagens **RealWaste**.

## Estrutura do Projeto

```text
atividade_3_IA/
├── data/
│   ├── raw/realwaste/          # Imagens originais organizadas por classe
│   └── processed/              # Vetores de pixels e artefatos intermediários (.npz)
├── src/
│   ├── config.py               # Configurações, caminhos e semente aleatória global
│   ├── data/                   # Download, vetorização e cache do dataset
│   ├── preprocessing/          # Padronização e isolamento de atributos px_*
│   ├── models/                 # PCA, t-SNE e algoritmos de agrupamento
│   ├── evaluation/             # Métricas internas/externas, pureza e estabilidade
│   └── visualization/          # Funções de plotagem e reconstrução de imagens
├── notebooks/
│   ├── 01_carga_dataset.ipynb
│   ├── 02_exploracao_dados.ipynb
│   ├── 03_pca.ipynb
│   ├── 04_tsne.ipynb
│   ├── 05_agrupamento.ipynb
│   └── 06_integracao_e_analise.ipynb
└── reports/
    ├── figures/                # Gráficos salvos
    ├── tables/                 # Tabelas exportadas
    └── relatorio.md            # Relatório final (Parte 7)
```

