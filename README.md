# Atividade 3 — Aprendizado Não Supervisionado (RealWaste)

Projeto desenvolvido para a disciplina **DCT1401 — Inteligência Artificial**, da Universidade Federal do Rio Grande do Norte (UFRN). O objetivo é explorar técnicas de **redução de dimensionalidade** e **agrupamento não supervisionado** aplicadas ao conjunto de imagens [RealWaste](https://github.com/).

Foram investigadas as técnicas PCA e t-SNE para representação dos dados, além dos algoritmos K-Means, Agrupamento Hierárquico Aglomerativo e DBSCAN para identificação de padrões e estruturas de similaridade entre as imagens.

## Objetivos

- Explorar e caracterizar o conjunto de imagens RealWaste.
- Aplicar redução de dimensionalidade com PCA e t-SNE.
- Investigar diferentes algoritmos de agrupamento não supervisionado.
- Avaliar os resultados por meio de métricas internas e externas.
- Analisar a relação entre os grupos encontrados e as classes originais.
- Investigar a estabilidade dos agrupamentos e interpretar os padrões identificados.

## Conjunto de Dados

O projeto utiliza o **RealWaste**, conjunto de imagens de resíduos sólidos composto por:

- **4.752 imagens**;
- **9 classes** de materiais;
- Imagens redimensionadas para resolução de 32 × 32 pixels;
- **3.072 atributos por imagem**, correspondentes aos canais RGB.

As nove classes são:

- Cardboard
- Food Organics
- Glass
- Metal
- Miscellaneous Trash
- Paper
- Plastic
- Textile Trash
- Vegetation

Os rótulos originais são utilizados exclusivamente para interpretação dos resultados e cálculo de métricas externas, como ARI e NMI. Eles não participam do treinamento dos algoritmos de agrupamento nem do ajuste das técnicas de redução de dimensionalidade.

## Tecnologias utilizadas

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Jupyter Notebook

## Estrutura do Projeto

```text
atividade_3_IA/
├── data/
│   ├── raw/realwaste/          # Imagens originais organizadas por classe
│   └── processed/              # Vetores de pixels e artefatos intermediários
├── src/
│   ├── config.py               # Configurações e semente aleatória global
│   ├── data/                   # Download, vetorização e cache do dataset
│   ├── preprocessing/          # Padronização e seleção de atributos
│   ├── models/                 # PCA, t-SNE e algoritmos de agrupamento
│   ├── evaluation/             # Métricas, pureza e estabilidade
│   └── visualization/          # Gráficos e reconstrução de imagens
├── notebooks/
│   ├── 01_carga_dataset.ipynb
│   ├── 02_exploracao_dados.ipynb
│   ├── 03_pca.ipynb
│   ├── 04_tsne.ipynb
│   ├── 05_agrupamento.ipynb
│   └── 06_integracao_e_analise.ipynb
└── reports/
    ├── figures/                # Gráficos e visualizações
    ├── tables/                 # Tabelas exportadas
    └── relatorio.md            # Relatório final
```

## Como executar o projeto

### 1. Clonar o repositório

```bash
git clone https://github.com/lucascsantos07/atividade_3_IA.git
cd atividade_3_IA
```

### 2. Criar um ambiente virtual

No Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

No Linux ou macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar as dependências

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter ipykernel pillow
```

### 4. Preparar o conjunto de dados

Disponibilize o conjunto RealWaste no diretório:

```text
data/raw/realwaste/
```

As imagens devem estar organizadas em diretórios correspondentes às nove classes do conjunto de dados.

O projeto também possui funcionalidades de download, carregamento e cache implementadas no módulo `src/data/`. Consulte a configuração e as funções desse módulo para verificar o procedimento de obtenção dos dados utilizado na execução.

### 5. Executar os notebooks

Inicie o Jupyter Notebook:

```bash
jupyter notebook
```

Execute os notebooks na seguinte ordem:

| Notebook | Descrição |
|---|---|
| `01_carga_dataset.ipynb` | Carregamento e preparação do conjunto de dados. |
| `02_exploracao_dados.ipynb` | Análise exploratória e caracterização dos atributos. |
| `03_pca.ipynb` | Redução de dimensionalidade com PCA. |
| `04_tsne.ipynb` | Projeção e análise visual com t-SNE. |
| `05_agrupamento.ipynb` | Aplicação dos algoritmos de agrupamento. |
| `06_integracao_e_analise.ipynb` | Comparação, avaliação e interpretação dos resultados. |

**Observação:** execute os notebooks na ordem apresentada, pois algumas etapas dependem de arquivos processados e resultados gerados anteriormente.

## Principais resultados

Os experimentos permitiram observar diferenças importantes entre as representações e os algoritmos utilizados.

### Redução de dimensionalidade

- O PCA reduziu os 3.072 atributos originais para 50 componentes, preservando aproximadamente **83,64% da variância**.
- Foram necessárias 35 componentes para preservar aproximadamente 80,28% da variância.
- O t-SNE apresentou boa preservação da estrutura local, com *Trustworthiness* em torno de **0,9556**, proporcionando uma visualização mais favorável das vizinhanças em comparação à projeção bidimensional do PCA.

### Agrupamento

- **K-Means:** a configuração com sete grupos apresentou Silhouette de 0,1432 no espaço PCA. A redução de dimensionalidade melhorou as métricas internas em relação ao espaço original de pixels.
- **Hierárquico Aglomerativo:** o método Ward identificou seis grupos na amostra de 300 imagens, com Silhouette de 0,1513.
- **DBSCAN:** apresentou elevada proporção de ruído. No espaço PCA, a configuração selecionada identificou dois grupos e classificou aproximadamente 55,91% das imagens como ruído.

### Análise integrada

Os valores de ARI e NMI indicaram baixa concordância entre os agrupamentos e as nove classes originais. A inspeção visual também sugeriu que características como iluminação, fundo, contraste, cor e textura influenciaram a formação dos grupos.

De maneira geral, os experimentos demonstraram que os algoritmos identificaram padrões de similaridade visual, mas não recuperaram de forma consistente as categorias semânticas dos materiais.

> Os valores apresentados são resultados dos experimentos realizados neste projeto. Consulte o relatório para conhecer as configurações, métricas e análises completas.

## Autor

**Lucas da Costa Santos**

- GitHub: [@lucascsantos07](https://github.com/lucascsantos07)
- E-mail: lucas.costa.123@ufrn.edu.br

## Instituição

**Universidade Federal do Rio Grande do Norte (UFRN)**  
Centro de Ensino Superior do Seridó (CERES)  
Departamento de Computação e Tecnologia (DCT)  

Disciplina: DCT1401 — Inteligência Artificial  
Período letivo: 2026.2
