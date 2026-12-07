# NVAE-GMM Condicional para Geração de Sprites de Pokémon

> **Notebook principal e versão atual do trabalho:** [`NVAE_GMM_V2.ipynb`](./NVAE_GMM_V2.ipynb).
>
> Este é o notebook final de referência do projeto no estado atual. **Os demais notebooks presentes no repositório são protótipos, ablações, testes isolados e tentativas anteriores de desenvolvimento.** Eles fazem parte do histórico experimental, mas não representam a implementação principal vigente. Para reproduzir a versão atual, utilize o `NVAE_GMM_V2.ipynb`.

O projeto implementa um modelo generativo condicional baseado em um **Neural Variational Autoencoder Hierárquico (NVAE)** com **prior Gaussian Mixture Model (GMM)** para gerar sprites de Pokémon em escala de cinza, condicionados a uma entre 18 classes de tipo.

A implementação combina a estrutura hierárquica do NVAE com adaptações desenvolvidas para este problema: prior GMM espacial e condicional, condicionamento por tipo, modulação FiLM, Self-Attention e funções de perda auxiliares voltadas à reconstrução da forma dos sprites.

---

## 1. Objetivo

O objetivo é treinar um modelo capaz de aprender a distribuição visual dos sprites do conjunto de dados e gerar novas imagens a partir de uma condição de tipo, sem precisar fornecer uma imagem real durante a inferência.

O fluxo geral é:

1. Preparar os sprites e associar cada Pokémon a uma única classe condicional.
2. Treinar um NVAE hierárquico com posterior Gaussiano e prior GMM condicionado à classe.
3. Avaliar a reconstrução, a validação por tipo e a utilização dos componentes da mistura.
4. Gerar novos sprites amostrando diretamente do prior GMM condicionado.
5. Analisar a diversidade e características morfológicas/visuais das imagens geradas.

## 2. Notebook principal

O arquivo [`NVAE_GMM_V2.ipynb`](./NVAE_GMM_V2.ipynb) reúne o pipeline da versão atual, desde a preparação dos dados até os experimentos de geração e análise.

| Bloco | Conteúdo |
|---|---|
| 1–7 | Imports, caminhos, validação dos metadados, atribuição dos tipos, grayscale, Watershed, datasets e DataLoaders |
| 8–17 | Configuração e implementação dos blocos NVAE, distribuições latentes, decoder condicional, losses e funções auxiliares |
| 18–23 | Configuração do treinamento, otimização, seleção de checkpoint, curvas, diagnóstico do GMM e validação por tipo |
| 24 | Avaliação no conjunto de teste, desativada por padrão até o congelamento da configuração |
| 25–26 | Geração inicial pelo prior e carregamento do checkpoint compacto de inferência |
| Experimentos adicionais | Intervenção com latentes fixos, diversidade intra-classe e análise morfológica/visual |

> A numeração exibida em algumas células auxiliares pode não ser estritamente sequencial, pois o notebook preserva experimentos e versões de análise realizados durante o desenvolvimento.

## 3. Conjunto de dados e preparação

### 3.1. Dados de entrada

O notebook espera encontrar, na pasta de dados:

- `dataset_rgb_96_with_conditions.csv`: metadados dos Pokémon, incluindo identificadores, tipos, partição, caminhos das imagens RGB e caminhos das máscaras.
- `dataset_split.csv`: referência oficial da divisão entre treinamento, validação e teste.
- Os arquivos de sprites RGB e as respectivas máscaras indicados pelas colunas `image_path` e `mask_path`.

O notebook não baixa o conjunto de dados automaticamente. Os metadados, sprites e máscaras precisam estar disponíveis localmente.

### 3.2. Divisão dos dados

A versão V2 mantém a partição registrada em `dataset_split.csv`. A atribuição de tipo condicional é atualizada, mas nenhum Pokémon é movido entre as partições.

| Partição | Quantidade | Proporção aproximada |
|---|---:|---:|
| Treinamento | 905 | 88,3% |
| Validação | 60 | 5,9% |
| Teste | 60 | 5,9% |
| **Total** | **1.025** | **100%** |

O notebook confere se os IDs e as partições dos metadados coincidem com `dataset_split.csv`; a execução é interrompida se houver divergência.

### 3.3. Atribuição de uma classe por Pokémon

O modelo utiliza 18 condições possíveis. Como existem Pokémon com dois tipos, a versão V2 aplica uma regra para selecionar um único tipo condicional:

1. Preserva a regra especial `Normal/Flying → Flying`, quando Normal aparece como primeiro tipo e Flying como segundo.
2. Aplica as seguintes exceções, independentemente da ordem dos dois tipos:

| Combinação | Classe condicional |
|---|---|
| Normal + Fairy | Fairy |
| Normal + Fighting | Fighting |
| Normal + Dragon | Dragon |
| Water + Fighting | Fighting |
| Rock + Water | Water |
| Water + Fairy | Fairy |
| Water + Flying | Flying |
| Water + Dragon | Dragon |
| Rock + Grass | Grass |
| Grass + Fairy | Fairy |
| Grass + Dragon | Dragon |
| Bug + Fairy | Fairy |

3. Para as demais combinações com dois tipos, utiliza o primeiro tipo informado nos metadados.
4. Pokémon com apenas um tipo mantêm esse tipo.

A execução registrada no notebook atribuiu uma classe a todos os 1.025 exemplos e identificou 72 casos em que o tipo selecionado difere do primeiro tipo original. As regras e alterações são salvas em `type_assignment_audit_v2.csv`.

A ordem das 18 classes é fixa e define os índices do vetor one-hot:

```text
normal, fire, water, electric, grass, ice,
fighting, poison, ground, flying, psychic, bug,
rock, ghost, dragon, dark, steel, fairy
```

### 3.4. Preparação das imagens

- As imagens RGB de entrada já devem ter resolução de 96 × 96 pixels. O notebook verifica essa dimensão; não realiza redimensionamento de imagens com resolução diferente.
- Cada imagem é convertida para grayscale de um canal.
- A máscara de foreground existente é aplicada para deixar o fundo preto.
- No carregamento do Dataset, os valores de imagem e máscara são convertidos para tensores; a imagem fica normalizada no intervalo `[0, 1]` e a máscara é binarizada.
- A máscara também é usada para calcular as regiões de fronteira do Watershed.

O Dataset retorna cinco elementos: imagem, máscara, condição one-hot, fronteiras horizontais e fronteiras verticais.

### 3.5. Watershed e balanceamento

As fronteiras internas são pré-computadas a partir da imagem grayscale e da máscara de foreground. O pipeline utiliza o gradiente Sobel como mapa de elevação, encontra marcadores e aplica Watershed restrito à região do sprite.

O treinamento utiliza `WeightedRandomSampler`, com pesos inversamente proporcionais à frequência de cada classe e amostragem com reposição. Isso reduz o efeito do desbalanceamento entre os tipos no conjunto de treinamento. Validação e teste são percorridos sem esse sampler.

## 4. Arquitetura do modelo

### 4.1. Configuração geral

| Propriedade | Configuração |
|---|---|
| Arquitetura | NVAE hierárquico, adaptação profunda A7 |
| Entrada e saída | 96 × 96, um canal, grayscale |
| Condicionamento | 18 classes, vetor one-hot |
| Escalas latentes | 5 |
| Grupos por escala | 4 |
| Total de grupos latentes | 20 |
| Canais latentes por grupo | 8 |
| Componentes GMM por grupo | 4 |
| FiLM | Resoluções 3, 6, 12, 24 e 48 |
| Self-Attention | Resoluções 6 e 12 |
| Parâmetros treináveis registrados | 106.591.924 |

As resoluções da hierarquia são:

| Ordem do encoder (bottom-up) | Grupos latentes |
|---:|---:|
| 48 × 48 | 4 |
| 24 × 24 | 4 |
| 12 × 12 | 4 |
| 6 × 6 | 4 |
| 3 × 3 | 4 |
| **Total** | **20** |

O decoder percorre essas escalas na ordem inversa, de 3 × 3 até 48 × 48. O post-processing final leva a representação até 96 × 96.

### 4.2. Encoder e blocos NVAE

O encoder recebe a imagem e a condição de classe. A condição é projetada para o número de canais iniciais e somada à representação após o stem convolucional.

A configuração utiliza:

- Stem convolucional 3 × 3.
- Um bloco de pré-processamento com duas células, incluindo a redução inicial de 96 × 96 para 48 × 48.
- Duas células normais residuais por grupo no encoder, com Batch Normalization e Swish.
- Downsampling entre as cinco escalas.
- Squeeze-and-Excitation (`use_se=True`, redução 16).

### 4.3. Posterior Gaussiano e prior GMM condicional

O posterior aproximado do encoder é uma Gaussiana diagonal por grupo latente:

\[
q_\phi(z_i \mid x, c, z_{<i})
\]

A parametrização é residual em torno dos momentos do prior GMM. Em termos simplificados:

\[
\mu_q = \mu_{GMM} + \Delta\mu
\]

\[
\log\sigma_q = \log\sigma_{GMM} + \Delta\log\sigma
\]

O prior é uma mistura Gaussiana diagonal condicionada:

\[
p_\theta(z_i \mid z_{<i}, c)
= \sum_{k=1}^{4} \pi_k\,\mathcal{N}(z_i;\mu_k,\sigma_k^2)
\]

Na implementação, o GMM é espacial: os logits, médias e escalas dos componentes são previstos a partir do estado atual do decoder para cada grupo e posição espacial. Uma componente é selecionada em cada posição espacial; a densidade de cada componente é conjunta sobre os canais latentes daquela posição.

Durante o treinamento, a KL entre posterior e prior é estimada por Monte Carlo usando uma amostra do posterior. Essa mesma amostra latente é usada pelo decoder na reconstrução.

### 4.4. Decoder, FiLM e Self-Attention

O decoder é generativo e percorre os grupos latentes em ordem top-down. Cada grupo combina o estado atual do decoder com sua amostra latente. As features do encoder são reutilizadas por meio das conexões/combiner features hierárquicas.

A configuração profunda A7 adiciona uma célula normal ao decoder de cada grupo e uma célula adicional no post-processing: são três células configuradas por grupo do decoder e três células no post-processing. No primeiro grupo não há células normais anteriores à primeira combinação.

O decoder utiliza blocos MBConv com expansão 6 e kernel 5 (`mconv_e6k5g0`). No post-processing, utiliza MBConv com expansão 3 e kernel 5 (`mconv_e3k5g0`). O primeiro bloco de post-processing faz o upsampling de 48 × 48 para 96 × 96; os demais são células normais.

O condicionamento é aplicado em diferentes níveis:

- **Class embedding:** somado ao estado do decoder em cada escala.
- **FiLM:** modula as features nas resoluções 3, 6, 12, 24 e 48.
- **Spatial Self-Attention:** aplicada nas resoluções 6 × 6 e 12 × 12. A implementação parte de oito cabeças, ajustando a quantidade efetiva à divisibilidade dos canais.

A cabeça de saída parametriza uma distribuição Gaussiana por pixel. O `pixel_mu` é usado como reconstrução e o desvio associado participa da verossimilhança utilizada na NLL.

## 5. Função objetivo e treinamento

A função objetivo combina a loss base com duas perdas adicionais de detalhe:

\[
\mathcal{L}_{base} = \mathcal{L}_{NLL} + \beta\,\mathcal{L}_{KL}
+ \lambda_{mask}\,\mathcal{L}_{mask}
+ \lambda_{SSIM}\,\mathcal{L}_{SSIM}
+ \lambda_{WS}\,\mathcal{L}_{Watershed}
\]

\[
\mathcal{L}_{train} = \mathcal{L}_{base}
+ \lambda_{grad}\,\mathcal{L}_{Gradient}
+ \lambda_{freq}\,\mathcal{L}_{FocalFrequency}
\]

Os termos têm as seguintes funções:

| Termo | Papel |
|---|---|
| NLL | Verossimilhança da reconstrução sob a distribuição Gaussiana por pixel |
| KL | Aproxima posterior Gaussiano do prior GMM condicional |
| Mask | Pondera o erro nas regiões de foreground, background e contorno da máscara |
| SSIM | Penaliza diferenças de similaridade estrutural |
| Watershed | Compara diferenças da reconstrução e do alvo nas fronteiras internas pré-computadas |
| Gradient | L1 entre gradientes Sobel da reconstrução e da imagem real |
| Focal Frequency | Penaliza diferenças no domínio da frequência por FFT 2D |

A loss de máscara utiliza pesos internos de 0,50 para foreground, 0,20 para background e 0,30 para boundary. Na configuração atual, `lambda_mask=1.0`, `lambda_ssim=0.10` e o peso de Watershed é `0.05`. Os pesos das perdas Gradient e Focal Frequency são calibrados antes do treinamento para que cada termo comece próximo de 5% da magnitude absoluta da NLL de referência.

**Importante:** não há uma cabeça de saída separada para prever a máscara (`use_mask_head=False`). A máscara é uma informação auxiliar usada pelas losses e pelas fronteiras Watershed.

### 5.1. Hiperparâmetros principais

| Hiperparâmetro | Valor no notebook |
|---|---:|
| Batch size | 8 |
| Épocas máximas | 500 |
| Early stopping patience | 25 |
| KL warm-up | 30% dos steps planejados |
| Optimizer | AdamW |
| Learning rate — encoder | 1e-4 |
| Learning rate — latent heads | 1e-4 |
| Learning rate — decoder core | 2e-4 |
| Learning rate — adapters (FiLM/Attention) | 2e-4 |
| Weight decay | 1e-5 |
| Gradient clipping | 1.0 |
| Scheduler | ReduceLROnPlateau, fator 0.5, patience 7 |
| Seed base | 42 |

O treinamento registra a loss de otimização e a loss base separadamente. A seleção do melhor checkpoint usa a **média macro de `base_total` nos 18 tipos da validação**. Portanto, Gradient e Focal Frequency participam da otimização, mas não entram diretamente no critério de seleção do checkpoint.

A execução registrada no notebook construiu um modelo com **106.591.924 parâmetros**. O número pode variar se a configuração da arquitetura for alterada.

## 6. Avaliação e protocolo experimental

### 6.1. Validação

A validação é realizada separadamente por tipo. O notebook salva métricas por classe e a média macro entre as 18 classes. Também registra o diagnóstico das responsabilidades e dos pesos médios previstos pelos componentes do GMM.

### 6.2. Teste

O conjunto de teste deve permanecer reservado até a configuração experimental estar congelada. A variável `RUN_FINAL_TEST` está definida como `False` por padrão. Altere para `True` somente quando a arquitetura e os hiperparâmetros não forem mais ajustados com base nos resultados.

### 6.3. Experimento com latentes fixos

O primeiro experimento amostra um conjunto fixo de latentes a partir do prior de uma classe de referência e decodifica essas mesmas amostras sob as 18 condições. O objetivo é observar como a mudança da condição altera a saída quando as amostras latentes são mantidas fixas.

### 6.4. Diversidade intra-classe — 128 imagens por tipo

A versão atual do experimento de diversidade está configurada para:

- 128 imagens para cada um dos 18 tipos;
- 2.304 imagens no total;
- geração em mini-batches de 4;
- temperatura `0.8`;
- seed base `72000`, com seed específica por tipo.

Para cada tipo, são salvos o tensor das imagens, as imagens PNG individuais, o painel 8 × 16, as métricas de diversidade, a tabela de vizinhos mais próximos e o mapa de variabilidade por pixel. Também são geradas tabelas e gráficos comparativos entre os tipos.

Cada execução cria uma pasta exclusiva com um identificador baseado na quantidade de amostras, temperatura, seed e timestamp. Assim, uma nova execução não sobrescreve os resultados de uma execução anterior.

Estrutura simplificada dos resultados:

```text
resultados/
└── nvae_gmm_18types_adjusted_v2/
    └── latent_condition_diagnostics/
        └── experiment_2_all_types/
            └── n128_T0p80_seed72000_<timestamp>/
                ├── normal/
                │   ├── generated_images.pt
                │   ├── generated_samples_128.png
                │   ├── nearest_neighbors.csv
                │   ├── diversity_metrics.csv
                │   ├── pixel_variability_map.png
                │   └── individual_images/
                │       ├── normal_001.png
                │       └── ... normal_128.png
                ├── fire/
                ├── ...
                ├── fairy/
                ├── all_18_types_128_samples.pt
                ├── all_types_diversity_metrics.csv
                ├── all_types_nearest_neighbors.csv
                ├── comparison_*.png
                └── run_metadata.json
```

As métricas incluem MAE médio entre pares, estatísticas de distância, distância média ao vizinho mais próximo, desvio-padrão médio por pixel na região ativa e ocupação média do foreground. Essas métricas caracterizam a diversidade das amostras; isoladamente, não comprovam fidelidade semântica ou realismo.

### 6.5. Análise morfológica e visual

A análise compara os exemplos reais do conjunto de treinamento com as imagens geradas por tipo. Ela extrai:

- **Morfologia:** occupancy, aspect ratio da bounding box, solidity, extent, eccentricity, compactness, perímetro normalizado, número de componentes conectados e momentos de Hu.
- **Características visuais:** média, desvio-padrão e quantis de intensidade do foreground, estatísticas do mapa de bordas e descritores HOG.
- **Comparação de distribuições:** MMD² com kernel RBF e bandwidth global, além de correlações de Spearman entre estatísticas por classe.

As imagens reais utilizam máscaras anotadas. Como as imagens geradas não possuem máscaras de referência, a análise estima o foreground com um limiar de intensidade (`0.10`) e remove componentes pequenos.

> **Compatibilidade a revisar no notebook:** o bloco de análise morfológica/visual ainda está configurado para carregar `all_18_types_64_samples.pt` e validar 64 imagens por tipo. Já o experimento de geração atualizado salva 128 imagens em uma pasta de execução com timestamp e produz `all_18_types_128_samples.pt`. Para executar a análise com a nova geração, atualize `GENERATED_ALL_PATH` para o arquivo consolidado da execução desejada e altere a validação de quantidade de 64 para 128. O bloco de fallback para arquivos por tipo também usa o caminho antigo sem o subdiretório da execução.

## 7. Execução

### 7.1. Estrutura esperada

Uma organização possível é:

```text
repositorio/
├── README.md
├── NVAE_GMM_V2.ipynb
├── poke_sprite/
│   ├── dataset_rgb_96_with_conditions.csv
│   ├── dataset_split.csv
│   ├── ... sprites RGB ...
│   └── ... máscaras ...
└── resultados/
    └── nvae_gmm_18types_adjusted_v2/
```

Os diretórios de dados e resultados podem ficar fora do repositório. O importante é que os caminhos configurados no notebook apontem para os arquivos corretos.

### 7.2. Dependências

O notebook utiliza Python e as seguintes bibliotecas:

- PyTorch
- NumPy
- pandas
- Matplotlib
- Pillow
- SciPy
- scikit-image
- scikit-learn
- Jupyter Notebook ou JupyterLab

Instale o PyTorch de acordo com o sistema operacional e a versão de CUDA (quando houver GPU) seguindo o seletor oficial: <https://pytorch.org/get-started/locally/>.

As demais dependências podem ser instaladas com:

```bash
pip install numpy pandas matplotlib pillow scipy scikit-image scikit-learn jupyter
```

### 7.3. Configuração dos caminhos

Por padrão, o notebook utiliza:

```text
PROJECT_DIR = C:\Mestrado\Projeto_poke_sprite
BASE_DIR    = PROJECT_DIR\poke_sprite
```

Esses caminhos podem ser substituídos pelas variáveis de ambiente `POKEMON_PROJECT_DIR` e `POKEMON_DATA_DIR`.

Exemplo no PowerShell:

```powershell
$env:POKEMON_PROJECT_DIR = "D:\Projetos\PokemonSprite"
$env:POKEMON_DATA_DIR = "D:\Projetos\PokemonSprite\poke_sprite"
```

O notebook salva os arquivos preparados e os resultados em diretórios V2 próprios:

```text
poke_sprite/grayscale_gmm_18types_adjusted_v2/
resultados/nvae_gmm_18types_adjusted_v2/
```

Isso evita sobrescrever a pasta grayscale e os resultados das execuções anteriores.

### 7.4. Ordem de execução

1. Configure os caminhos e confirme a presença dos metadados, sprites e máscaras.
2. Execute as seções de leitura, validação, seleção de tipo e preparação dos dados (blocos 1–7).
3. Execute as definições da arquitetura, distribuições, losses, geração e checkpoint (blocos 8–17).
4. Execute o forward de sanidade e a calibração das losses.
5. Execute as seções de configuração e treinamento (blocos 18–23).
6. Mantenha o teste desativado até congelar a configuração; depois, habilite `RUN_FINAL_TEST` para a avaliação final.
7. Execute geração e experimentos adicionais depois de carregar/restaurar o melhor checkpoint.

O notebook contém verificações de formato e integridade. Se os caminhos estiverem incorretos ou os arquivos exigidos estiverem ausentes, a execução será interrompida com erro explícito.

## 8. Arquivos gerados

Os principais artefatos são:

| Arquivo / diretório | Conteúdo |
|---|---|
| `type_assignment_audit_v2.csv` | Auditoria da seleção do tipo condicional |
| `dataset_gray_96_single_type.csv` | Metadados após preparação grayscale e atribuição da classe única |
| `checkpoints/best_nvae_gmm_18types.pt` | Melhor checkpoint compacto para inferência |
| `training_history_gmm_a7.csv` | Histórico por época de treino e validação |
| `training_summary_gmm_a7.json` | Resumo da execução de treinamento |
| `validation_metrics_by_type.csv` | Métricas de validação por classe |
| `validation_metrics_macro.csv` | Médias macro da validação |
| `test_metrics_by_type.csv` e `test_metrics_macro.csv` | Métricas de teste, quando o teste for habilitado |
| `gmm_component_usage_validation.csv` | Diagnóstico da utilização dos componentes do GMM |
| `prior_generation_18types/` | Geração inicial do prior por tipo |
| `latent_condition_diagnostics/` | Experimentos de condicionamento e diversidade |
| `class_morphology_analysis/` | Descritores morfológicos/visuais e comparações por tipo |

O checkpoint compacto guarda os pesos necessários para reconstruir o modelo de inferência e seus metadados/configurações. Ele **não inclui o estado do AdamW nem do scheduler**, portanto não é um checkpoint completo para retomar o treinamento no mesmo ponto.

## 9. Observações e limitações

- Cada Pokémon é representado por uma única condição, mesmo que possua dois tipos nos metadados. As regras de seleção de tipo são parte da definição experimental desta versão.
- A partição original é preservada; a versão V2 não reequilibra ou redistribui os exemplos entre treino, validação e teste.
- A validação e o teste possuem 60 exemplos cada. A quantidade por classe pode ser pequena; por isso, os resultados por tipo devem ser interpretados considerando o número de exemplos disponível.
- O `WeightedRandomSampler` atua apenas no DataLoader de treinamento; ele não altera a distribuição real dos arquivos nem a composição da validação/teste.
- A geração condicionada e as métricas de diversidade devem ser interpretadas como evidências experimentais, não como garantia de que o modelo aprendeu integralmente a semântica de cada tipo.
- As máscaras estimadas das imagens geradas dependem do limiar de intensidade definido na análise. A comparação morfológica, portanto, não utiliza o mesmo tipo de anotação para dados reais e gerados.
- A análise morfológica/visual precisa da atualização de caminho e quantidade descrita na Seção 6.5 para consumir a nova execução de 128 imagens por tipo.

## 10. Referências

A arquitetura-base é fundamentada no trabalho de Vahdat e Kautz sobre NVAE. O modelo deste projeto é uma adaptação para sprites condicionados por tipo e não uma reprodução integral do código oficial.

- Vahdat, A.; Kautz, J. **NVAE: A Deep Hierarchical Variational Autoencoder.** Advances in Neural Information Processing Systems (NeurIPS), 2020. [Paper / NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2020/hash/e3b21256183cf7c2c7a66be163579d37-Abstract.html).
- [Implementação oficial do NVAE — NVlabs](https://github.com/NVlabs/NVAE).

### BibTeX

```bibtex
@inproceedings{vahdat2020nvae,
  title     = {NVAE: A Deep Hierarchical Variational Autoencoder},
  author    = {Vahdat, Arash and Kautz, Jan},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2020}
}
```

---

**Versão documentada:** `NVAE_GMM_V2.ipynb` — notebook principal atual do projeto.
