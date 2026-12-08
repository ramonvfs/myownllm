# Um SLM do zero em português do Brasil

**Disciplina:** Aprendizado Profundo — UFRN, 2026.2
**Autor:** Ramon Vinícius

Um modelo de linguagem de 98 milhões de parâmetros, pré-treinado do zero em 3 bilhões de tokens de português do Brasil. O tokenizer, o pipeline de dados, o modelo, o treino distribuído e uma aplicação web de demonstração foram implementados neste repositório. O treinamento foi realizado no supercomputador do NPAD/UFRN.

| | |
|---|---|
| Parâmetros | 98,4 M |
| Tokens de treino | 3,0 B (0,93 época) |
| Hardware | 4× NVIDIA V100 (NPAD) |
| Tempo de treino | 2,99 h |
| Loss de validação final | **2,974** (perplexidade ≈ 19,6) |
| Bits por byte (val) | **1,010** |

---

## Sumário

1. [Introdução](#1-introdução)
2. [Desenvolvimento e técnicas utilizadas](#2-desenvolvimento-e-técnicas-utilizadas)
   - 2.1 [Visão geral do pipeline](#21-visão-geral-do-pipeline)
   - 2.2 [Tokenizer BPE próprio](#22-tokenizer-bpe-próprio)
   - 2.3 [Dados](#23-dados)
   - 2.4 [Modelo](#24-modelo)
   - 2.5 [Treino](#25-treino)
   - 2.6 [Engenharia de performance](#26-engenharia-de-performance)
   - 2.7 [Aplicação: demonstração web](#27-aplicação-demonstração-web)
3. [Resultados](#3-resultados)
4. [Conclusões e trabalhos futuros](#4-conclusões-e-trabalhos-futuros)
5. [Como reproduzir](#5-como-reproduzir)
6. [Referências](#6-referências)

---

## 1. Introdução

### O problema

Os modelos de linguagem mais usados são grandes, treinados majoritariamente em inglês e acessíveis apenas por API. Isso traz três limitações para quem trabalha com português:

1. **Custo e privacidade.** Modelos grandes não rodam localmente; dados sensíveis precisam sair da instituição.
2. **Tokenização ineficiente.** Tokenizers treinados em inglês quebram palavras em português em muitos pedaços. Com o tokenizer do GPT-2, uma janela de 2.048 tokens cabe cerca de 900 palavras em português; com um tokenizer próprio, cabem cerca de 1.360 (+51%). Menos tokens por texto significam menos computação e mais contexto útil.
3. **Caixa-preta.** Usar um modelo pronto não ensina como ele é construído, nem quanto custa treiná-lo.

### O objetivo

Construir **do zero** um modelo de linguagem pequeno (*small language model*) para o português do Brasil, passando por todas as etapas — tokenizer, coleta e filtragem de dados, arquitetura e treino distribuído.

O escopo é o **pré-treino**: o resultado é um modelo base, que continua textos. Ajuste por instruções (SFT) e aprendizado por reforço ficam como trabalho futuro (Seção 4).

### A aplicação desenvolvida

O trabalho entrega:

1. **Um tokenizer BPE** treinado para o português do Brasil (`vocab/ptbr16k.model`).
2. **Um modelo GPT de 98 M parâmetros** pré-treinado, com os pesos exportados em fp16 (`model_fp16.pt`, 222 MB).
3. **Uma página web de demonstração** (Seção 2.7) para interagir com o modelo: gerar continuações de texto em tempo real, ajustar os parâmetros de amostragem e inspecionar as probabilidades do próximo token.

---

## 2. Desenvolvimento e técnicas utilizadas

### 2.1 Visão geral do pipeline

```
 dados brutos ──► filtragem ──► tokenizer BPE ──► shards binários ──► modelo GPT ──► treino DDP
 (FineWeb2-HQ,    (domínio,     (16.384 tokens,   (uint16, memmap)   (98M params)   (4× V100)
  Wikipédia PT)    PT-BR)        treinado aqui)
```

Organização do código:

```
src/myownllm/
├── tokenizer/
│   ├── bpe.py               # tokenizer BPE byte-level
│   └── train_tokenizer.py   # treino do tokenizer (CLI)
├── model.py                 # GPT (atenção, MLP, blocos, geração)
└── data.py                  # leitura dos shards por memmap
scripts/
├── data/
│   ├── wiki_sample.py       # amostra da Wikipédia (primeiros testes do tokenizer)
│   ├── sample_mix.py        # download e filtragem da mistura FineWeb2-HQ + Wikipédia
│   └── pretokenize.py       # texto → shards binários (multiprocesso)
├── compare_tokenizers.py    # compressão do tokenizer próprio × GPT-2/4/4o, BERTimbau, Tucano
├── train.py                 # treino (DDP, fp16, checkpoint, retomada, val loss e bpb)
├── sample.py                # geração de texto pela linha de comando
├── plot_metrics.py          # gráficos do README a partir do metrics.jsonl
├── demo/                    # aplicação web de demonstração (Seção 2.7)
│   ├── server.py
│   └── index.html
├── gpu_test.sh              # benchmark de matmul fp32/fp16/bf16 por GPU
└── npad/*.sbatch            # jobs Slurm do NPAD (download, pré-tokenização, benchmark, treino)
tests/test_model.py
vocab/ptbr16k.{model,vocab} # tokenizer final (16.384 tokens)
docs/img/                    # figuras deste README
```

### 2.2 Tokenizer BPE próprio

Foi implementado um tokenizer **Byte-Pair Encoding em nível de byte** (no estilo do GPT-2/minbpe):

1. O vocabulário inicial são os **256 bytes** possíveis — qualquer texto UTF-8 é representável, não existe token "desconhecido".
2. Conta-se a frequência de cada par de tokens vizinhos no corpus.
3. O par mais frequente é fundido num token novo.
4. Repete-se até atingir o tamanho de vocabulário desejado.

Exemplo: `aaabdaaabac` (11 tokens) → fundindo `aa`, depois `Za`, depois `Yb` → 5 tokens.

**Pré-divisão por regex.** Antes do BPE, o texto é quebrado em pedaços com uma expressão regular (baseada na do GPT-4, via biblioteca `regex` para suportar `\p{L}`), para que nenhum token atravesse fronteiras de palavras. Adaptações para o português:

- removidas as regras de contrações do inglês (`'s`, `'ll`, …);
- a ênclise é separada (`fazê` + `-lo`);
- **dígitos são isolados um a um**, para que números sejam tokenizados de forma consistente.

**Detalhes de implementação:**

- Treino otimizado contando apenas **pedaços únicos** (`Counter`) em vez de percorrer o corpus inteiro a cada fusão — o treino passou de ~147 s para ~30 s no mesmo corpus de teste.
- Token especial `<|endoftext|>` (id 16.383) para separar documentos; `encode_ordinary` não o reconhece em texto comum, evitando injeção.
- Cache de codificação por pedaço e formato de arquivo próprio (v3) com o padrão regex e os merges.

**Tamanho do vocabulário.** Foram testados 8k, 16k e 32k. Escolheu-se **16.384** (16.127 merges + 256 bytes + 1 especial): a compressão já é boa e, num modelo pequeno, a camada de saída com 32k tokens consumiria ~40% da computação total, contra ~25% com 16k.

**Comparação com outros tokenizers** (conjunto de validação, bytes de texto por token — maior é melhor):

| Tokenizer | Vocabulário | Bytes/token |
|---|---:|---:|
| GPT-2 | 50.257 | 2,77 |
| GPT-4 (cl100k) | 100.277 | 3,59 |
| **Próprio (ptbr16k)** | **16.384** | **4,18** |
| GPT-4o (o200k) | 200.019 | 4,34 |
| BERTimbau | 29.794 | 4,43 |
| Tucano-160m | 32.000 | 4,76 |

Com 1/3 do vocabulário do GPT-2, o português é comprimido 51% melhor, e o resultado fica próximo do o200k, que tem um vocabulário 12× maior.

### 2.3 Dados

**Fontes:**

- **FineWeb2-HQ, subconjunto `por_Latn`**: páginas web em português já filtradas por um classificador de qualidade (10% melhores).
- **Wikipédia em português**: texto enciclopédico, para diversidade de domínio e fatos.

**Filtragem para português do Brasil:**

1. Exclusão por domínio de outros países lusófonos (`.pt`, `.ao`, `.mz`, …).
2. Heurística de marcadores típicos do português europeu para descartar textos restantes de PT-PT.
3. Normalização Unicode NFC, troca de espaços não separáveis, remoção de caracteres de controle.

**Download robusto.** O streaming do Hugging Face sofria timeouts e o nó de login do NPAD encerra processos após ~1 h. A solução foi ler os arquivos Parquet por *row groups* com `pyarrow` (carregando só a coluna de texto) e dividir o download em blocos disjuntos de arquivos (`0:220:4`, `1:220:4`, `2:220:4`), concatenados ao fim.

**Resultado:** 3,67 milhões de documentos, 13,6 GB de texto, **3,21 bilhões de tokens únicos** de treino, além de um conjunto de validação separado.

**Pré-tokenização.** O texto é tokenizado em paralelo (`multiprocessing.Pool.imap` em lotes de documentos, para não carregar tudo na memória) e salvo como um array binário de `uint16` (`train.bin`, `val.bin`). No treino, o arquivo é lido por `numpy.memmap`, sem custo de CPU.

**Lição:** acertar a mistura de dados (adicionar a Wikipédia e filtrar PT-PT) melhorou a compressão do tokenizer em 3,5%; dobrar a quantidade de dados da mesma fonte melhorou 0%.

### 2.4 Modelo

Transformer apenas de decoder, na arquitetura do **GPT-2 small**:

| Hiperparâmetro | Valor |
|---|---:|
| Camadas (blocos) | 12 |
| Dimensão do modelo (d_model) | 768 |
| Cabeças de atenção | 12 (64 dimensões cada) |
| Dimensão do MLP | 3.072 (4×) |
| Contexto | 1.024 tokens |
| Vocabulário | 16.384 |
| Parâmetros | **98,4 M** |

**Fluxo de um token:**

1. **Embeddings:** o id do token busca um vetor de 768 dimensões numa tabela (16.384 × 768), somado a um embedding aprendido de posição (1.024 × 768).
2. **12 blocos transformer**, cada um com duas sub-camadas em arquitetura *pre-LN* e conexões residuais:
   - `x = x + Atenção(LayerNorm(x))`
   - `x = x + MLP(LayerNorm(x))`
3. **Saída:** LayerNorm final e projeção linear para 16.384 *logits* (um por token do vocabulário).

**Atenção causal multi-cabeça.** Uma camada linear gera, para cada token, os vetores consulta (Q), chave (K) e valor (V), cada um com 768 dimensões, divididos em 12 cabeças de 64:

```
Atenção(Q, K, V) = softmax( Q·Kᵀ / √64 + máscara ) · V
```

A **máscara causal** impede que um token veja os seguintes — sem ela, prever o próximo token seria trivial. As cabeças dividem a dimensão do modelo (12 × 64 = 768), então custam o mesmo que uma cabeça única, mas cada uma pode aprender um tipo diferente de relação. Utiliza-se `torch.nn.functional.scaled_dot_product_attention`, que funde as operações num único kernel.

**MLP:** `Linear(768→3072) → GELU (aprox. tanh) → Linear(3072→768)`, aplicado a cada token independentemente.

**Distribuição dos parâmetros** (C = 768):

| Componente | Fórmula | Parâmetros |
|---|---|---:|
| Atenção por bloco | 4C² + 4C | 2,36 M |
| MLP por bloco | 8C² + 5C | 4,72 M |
| LayerNorms por bloco | 4C | 3 k |
| **12 blocos** | 12 × (12C² + 13C) | **85,1 M** |
| Embedding de tokens | 16.384 × C | 12,6 M |
| Embedding de posição | 1.024 × C | 0,8 M |
| **Total** | | **98,4 M** |

A arquitetura é idêntica à do GPT-2 small (124 M); a diferença está toda no vocabulário menor (12,6 M contra 38,6 M de embedding).

**Outras escolhas:**

- **Weight tying:** a camada de saída reusa a matriz do embedding de tokens.
- **Inicialização:** normal com desvio 0,02; as projeções que escrevem no fluxo residual são escaladas por (2 · n_camadas)^−½, para que a variância não cresça com a profundidade.

**Testes** (`tests/test_model.py`): formatos de saída e loss inicial próxima de ln(16.384) ≈ 9,70 com alvos aleatórios.

### 2.5 Treino

**Objetivo.** Previsão do próximo token com *cross-entropy*. O alvo é a própria sequência deslocada de uma posição, então cada janela de 1.024 tokens fornece 1.024 exemplos — graças à máscara causal, todos calculados numa única passada. A loss de um chute uniforme é ln(16.384) = 9,70; a loss inicial medida foi 9,86.

**Batch e acumulação de gradientes.** Cada V100 comporta 16 sequências de 1.024 tokens. Para chegar a um batch efetivo de ~0,5 M tokens (o valor do GPT-3 para modelos deste porte), acumulam-se os gradientes de 8 micro-batches antes de cada atualização:

```
16 sequências × 1.024 tokens × 4 GPUs × 8 acumulações = 524.288 tokens por passo
```

| Hiperparâmetro | Valor |
|---|---:|
| Tokens totais | 3,0 B (5.723 passos) |
| Épocas | 0,93 |
| Tokens por parâmetro | ~30 (Chinchilla: ~20) |
| Otimizador | AdamW (fused), β = (0,9; 0,95) |
| Weight decay | 0,1 (apenas matrizes, não bias/LayerNorm) |
| Gradient clipping | 1,0 |
| LR pico / final | 6 × 10⁻⁴ / 6 × 10⁻⁵ |
| Warmup | 171 passos (3%) |
| Decaimento | cosseno |
| Precisão | fp16 (autocast) + GradScaler |

**Learning rate.** O LR sobe linearmente nos primeiros 171 passos — no início o AdamW ainda tem estimativas ruins dos momentos e um passo grande poderia divergir — e depois decai em curva cosseno até 10% do pico, para que o modelo se acomode com passos menores no fim do treino.

![Learning rate, norma do gradiente e throughput](docs/img/treino.png)

**Menos de uma época.** Com 3,21 B tokens disponíveis e 3,0 B usados, nenhum texto foi visto duas vezes, o que elimina o risco de memorização e torna a loss de treino um bom estimador da de validação.

### 2.6 Engenharia de performance

**Medição das GPUs antes de escolher.** Mediu-se o throughput de multiplicação de matrizes (8192 × 8192) em cada GPU do NPAD, em TFLOP/s:

| GPU | fp32 | fp16 | bf16 |
|---|---:|---:|---:|
| V100 | 14,1 | 93,8 | **10,4** |
| A100 | 19,1 | 281,4 | 289,5 |
| H200 | 51,4 | 771,3 | 799,2 |

A V100 não tem suporte nativo a bf16: o PyTorch emula o formato e ele fica **mais lento que fp32**. Por isso o treino usa **fp16 com GradScaler**, que multiplica a loss antes do *backward* para que gradientes pequenos não sejam arredondados para zero. As H100/H200 seriam ~8× mais rápidas, mas estavam ocupadas ou em manutenção; as V100 estavam disponíveis.

**Treino distribuído (DDP).** `torch.distributed` com 4 processos, um por GPU; cada um processa dados diferentes e os gradientes são somados por *all-reduce*. Nos 7 primeiros micro-batches de cada passo usa-se `no_sync()`, de modo que a comunicação acontece só uma vez por passo.

**Evolução do throughput:**

| Configuração | Tokens/s | MFU | Ganho |
|---|---:|---:|---:|
| DDP 4× V100, micro-batch 8 | 161 k | 22,6% | — |
| micro-batch 16 | 237 k | 33% | +47% |
| + cache de página do disco aquecido | **280 k** | **39%** | +18% |

O MFU (*Model FLOPs Utilization*) é a fração do pico teórico de fp16 das GPUs efetivamente usada, contando 6N + 12·L·C·T ≈ 699 MFLOPs por token. Dobrar o micro-batch aproveita melhor os Tensor Cores; o ganho final veio de o sistema de arquivos (BeeGFS) passar a servir o `train.bin` do cache em memória. O `torch.compile` não foi usado.

**Tolerância a preempção.** No Slurm do NPAD, jobs na QOS `preempt` podem ser cancelados sem aviso (*GraceTime 0*). O treino:

- grava um **checkpoint a cada 15 minutos** (pesos do modelo, estado do otimizador e do GradScaler, passo atual);
- grava de forma **atômica** (arquivo temporário + `rename`), para nunca deixar um checkpoint corrompido;
- **retoma automaticamente** do último checkpoint ao ser reiniciado — o que foi testado interrompendo o job de propósito.

**Exportação.** Ao fim do treino, o checkpoint completo (1,2 GB, com o estado do otimizador) foi reduzido a apenas os pesos em fp16 (`model_fp16.pt`, 222 MB), suficientes para inferência.

### 2.7 Aplicação: demonstração web

Para demonstrar o modelo, foi desenvolvida uma aplicação web (`scripts/demo/`), sem dependências além do PyTorch: o servidor usa apenas a biblioteca padrão do Python (`http.server`) e a interface é uma página HTML com JavaScript puro.

**Aba "Gerar texto".** O usuário escreve o início de um texto e o modelo o continua. Os tokens são enviados ao navegador **um a um, à medida que são gerados** (*streaming* via *server-sent events*), e a página mostra a velocidade em tokens/s e o motivo da parada (token `<|endoftext|>` ou limite de tamanho). Há exemplos prontos e um botão para continuar a partir do texto gerado.

**Aba "Próximo token".** Mostra como o tokenizer divide o texto e os 20 tokens mais prováveis para a próxima posição, com suas probabilidades. Clicar num token o acrescenta ao texto, permitindo construir uma frase passo a passo e observar o modelo "pensando". Exemplo: para *"A capital do Brasil é"*, o token mais provável é *" Brasília"* (19,6%), seguido de *" a"* (11,3%) e *" São"* (11,2%).

**Parâmetros de amostragem** (painel lateral). A cada passo o modelo produz uma distribuição de probabilidade sobre os 16.384 tokens; os parâmetros controlam como sortear dela, aplicados nesta ordem:

| Parâmetro | O que faz |
|---|---|
| **Temperatura** | Divide os *logits* antes do softmax. Abaixo de 1 concentra a probabilidade nos tokens mais prováveis (texto mais previsível); acima de 1 a espalha (mais criativo, menos coerente); 0 escolhe sempre o mais provável (*greedy*). |
| **Top-k** | Mantém só os *k* tokens mais prováveis e descarta o resto, evitando sortear tokens absurdos da cauda da distribuição. |
| **Top-p** (*nucleus*) | Mantém o menor conjunto de tokens cuja probabilidade acumulada chega a *p*. Diferente do top-k, o corte se adapta: poucos candidatos quando o modelo está confiante, muitos quando está em dúvida. |
| **Máx. tokens novos** | Limite de tokens gerados (1 token ≈ 4,2 bytes de texto). |
| **Semente** | Fixa o gerador aleatório: mesma semente + mesmo prompt + mesmos parâmetros = mesmo texto. |

Na CPU de um notebook (sem GPU), os pesos são convertidos para fp32 e a geração atinge **~17 tokens/s**; com GPU, o servidor usa fp16.

---

## 3. Resultados

### 3.1 Curva de loss

![Curva de loss](docs/img/loss.png)

| Tokens vistos | Passo | Loss de validação |
|---:|---:|---:|
| 0 | 0 | 9,858 |
| 0,13 B | 250 | 5,159 |
| 0,52 B | 1.000 | 3,533 |
| 1,05 B | 2.000 | 3,238 |
| 1,57 B | 3.000 | 3,114 |
| 2,10 B | 4.000 | 3,037 |
| 2,62 B | 5.000 | 2,991 |
| 3,00 B | 5.723 | **2,974** |

**Análise:**

- A loss cai rapidamente nos primeiros ~0,5 B tokens (9,86 → 3,5), quando o modelo aprende ortografia, palavras frequentes e sintaxe local, e depois melhora devagar e de forma estável até o fim.
- A curva ainda desce no fim (−0,008 nos últimos 500 passos): o modelo não saturou, e mais dados ou mais passos continuariam a melhorar.
- A diferença entre a loss de treino (2,914) e a de validação (2,974) é de apenas **0,06**: não há overfitting, como esperado num treino com menos de uma época.
- A norma do gradiente caiu de 1,64 para ~0,26 e, passado o warmup, não teve picos; o throughput subiu de ~235 k para ~280 k tokens/s nos primeiros ~400 passos (aquecimento do cache de disco) e ficou estável daí em diante (figura da Seção 2.5).

### 3.2 Métricas finais

| Métrica | Valor |
|---|---:|
| Loss de validação | 2,974 |
| Perplexidade | 19,6 |
| Bits por byte | 1,010 |
| Loss de treino | 2,914 |
| Tempo de treino | 2,99 h (4× V100) |
| Throughput médio | 280 k tokens/s |
| MFU | 39% |
| Memória por GPU | 10,9 GB |
| Computação total | ≈ 2,1 × 10¹⁸ FLOPs |

A **perplexidade 19,6** significa que, em média, o modelo fica tão incerto quanto se escolhesse entre ~20 tokens igualmente prováveis. A métrica de **bits por byte** normaliza a loss pela quantidade de texto, e não de tokens, o que permite comparar modelos com tokenizers diferentes: 1,01 bpb equivale a cerca de 1 bit para codificar cada byte de texto em português.

### 3.3 Avaliação qualitativa

**Geração livre.** O modelo produz português fluente, gramatical e com estilo coerente com o início do texto (notícias, textos enciclopédicos, blogs). Porém **inventa fatos**: datas, nomes e números plausíveis, mas errados, e às vezes contradiz o que escreveu antes. Exemplo gerado pela demonstração (prompt em negrito; temperatura 0,8, top-k 50, semente 1, 40 tokens):

> **O Brasil é** o segundo país mais populoso do mundo em extensão, segundo o relatório “Relatório de Pobreza e Desenvolvimento”.
> Com a taxa de desigualdade de renda, a desigualdade de renda e a desigualdade

O texto tem cara de notícia e é gramatical, mas mistura "populoso" com "extensão", cita um relatório inventado e, no fim, entra em repetição — três defeitos típicos de modelos base pequenos.

**Perguntas com poucos exemplos (*few-shot*).** Com exemplos de pergunta e resposta no prompt, o modelo imita o formato corretamente, mas as respostas factuais costumam estar erradas: ele aprendeu a forma, não o conhecimento.

**Extração do contexto.** Quando a resposta está no texto do prompt (por exemplo, um parágrafo sobre o descobrimento do Brasil seguido de "Quem chegou ao Brasil em 1500?"), o modelo respondeu **"Pedro Álvares Cabral" em 3 de 3 tentativas**. Ou seja, ele usa bem o contexto via atenção, mesmo sem ter memorizado fatos.

**Análise crítica.** O resultado é o esperado para um modelo de 98 M parâmetros e 3 B tokens: capacidade suficiente para modelar a língua, mas não para armazenar conhecimento factual em larga escala. Isso indica que, para aplicações práticas, um modelo desse porte é mais adequado a tarefas em que a informação vem no contexto — extração, classificação, reescrita, RAG — do que a responder perguntas de memória.

**Limitações:**

- Não houve avaliação em benchmarks padronizados de português, nem comparação direta de bpb com outros modelos do mesmo porte (como o Tucano-160m).
- Não foi feita uma tabela de ablação isolando o efeito de cada otimização (fp16 × fp32, tamanho do micro-batch etc.) com o mesmo número de passos.
- O modelo não passou por ajuste de instruções nem por alinhamento: é um modelo base, que continua textos, e não segue comandos.

---

## 4. Conclusões e trabalhos futuros

Foi construído do zero, num cluster acadêmico, um modelo de linguagem de 98 M parâmetros para o português do Brasil, que gera texto fluente e atingiu 2,97 de loss de validação (1,01 bpb) em 3 horas de treino em 4 GPUs V100.

Principais lições:

1. **Um tokenizer próprio vale a pena.** Com 16k tokens, o português é comprimido 51% melhor que o GPT-2, e o vocabulário menor reduziu o custo da camada de saída.
2. **Qualidade dos dados > quantidade.** A mistura certa de fontes rendeu mais do que dobrar os dados.
3. **Medir antes de escolher.** O bf16 emulado da V100 seria mais lento que fp32; o micro-batch e o cache de disco renderam +74% de throughput sem mudar o modelo.
4. **Num cluster compartilhado, robustez é requisito.** Checkpoints atômicos e retomada automática foram essenciais com a preempção sem aviso.
5. **Fluência não é conhecimento.** O modelo aprendeu a língua, mas não os fatos; ele brilha quando a informação está no contexto.

**Trabalhos futuros:**

- **SFT (ajuste supervisionado por instruções)**, para que o modelo responda a comandos.
- **Aplicação em anonimização de textos** (LGPD), uma tarefa de extração/reescrita adequada a modelos pequenos que podem rodar localmente.
- **Aprendizado por reforço (GRPO)** com recompensas verificáveis.
- Avaliação em benchmarks de português e comparação de bpb com o Tucano.
- Treino em GPUs mais novas (A100/H200) com bf16 e `torch.compile`, e mais tokens.

---

## 5. Como reproduzir

Requisitos: Python 3.12, PyTorch 2.x (CUDA para treinar; CPU basta para a demonstração), [`uv`](https://github.com/astral-sh/uv).

```bash
uv sync                  # dependências
uv run pytest            # testes do modelo
```

### 5.1 Rodar a demonstração

Os pesos não estão versionados no Git (222 MB, acima do limite de 100 MB por arquivo do GitHub). Com o `model_fp16.pt` em `artifacts/base-3b/`:

```bash
uv run python scripts/demo/server.py --ckpt artifacts/base-3b/model_fp16.pt
# abra http://127.0.0.1:8000
```

Ou pela linha de comando:

```bash
uv run python scripts/sample.py --ckpt artifacts/base-3b/model_fp16.pt \
    --tokenizer vocab/ptbr16k.model --prompt "O Brasil é" -n 3
```

### 5.2 Reproduzir o treino

Os jobs usados no NPAD estão em `scripts/npad/` (ajuste os caminhos `cd` e `DATA` para o seu usuário).

```bash
# 1. dados: download e filtragem (rodado em 3 blocos disjuntos: 0:220:4, 1:220:4, 2:220:4)
uv run --group data python scripts/data/sample_mix.py --out-dir $DATA/raw \
    --train-mb 6000 --val-mb 1 --format jsonl --fw-files 0:220:4

# 2. tokenizer (16.383 tokens + <|endoftext|>) — o resultado já está em vocab/
uv run python -m myownllm.tokenizer.train_tokenizer --path data/mix_sample/train50mb.txt \
    -o vocab/ptbr16k --vocab-size 16383

# 3. pré-tokenização (nó de CPU)
sbatch scripts/npad/pretokenize.sbatch

# 4. treino: 4× V100, DDP (argumentos exatos do treino final, gravados no checkpoint)
sbatch -p gpu-8-v100 --gres=gpu:4 scripts/npad/train.sbatch --preset base \
    --data-dir $DATA/shards --out-dir $DATA/runs/base-3b \
    --max-tokens 3e9 --batch-size 16 --tokens-per-step 524288

# 5. gráficos (a loss e o bpb de validação são calculados pelo próprio train.py)
uv run --group plot python scripts/plot_metrics.py $DATA/runs/base-3b/metrics.jsonl --out docs/img
```

Etapas auxiliares: `scripts/compare_tokenizers.py` (tabela da Seção 2.2, grupo `eval-tokenizer`), `scripts/gpu_test.sh` (tabela de GPUs da Seção 2.6) e `scripts/npad/bench.sbatch` (benchmark de throughput).

---

## 6. Referências

- Radford et al. *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019.
- Vaswani et al. *Attention Is All You Need*, 2017.
- Brown et al. *Language Models are Few-Shot Learners* (GPT-3), 2020.
- Hoffmann et al. *Training Compute-Optimal Large Language Models* (Chinchilla), 2022.
- Sennrich et al. *Neural Machine Translation of Rare Words with Subword Units* (BPE), 2016.
- Loshchilov & Hutter. *Decoupled Weight Decay Regularization* (AdamW), 2019.
- Micikevicius et al. *Mixed Precision Training*, 2018.
- Karpathy. [minbpe](https://github.com/karpathy/minbpe) e [nanoGPT](https://github.com/karpathy/nanoGPT).
- OpenAI. [gpt-2/encoder.py](https://github.com/openai/gpt-2/blob/master/src/encoder.py).
- FineWeb2-HQ (Hugging Face) e Wikipédia em português.
- NPAD/UFRN — Núcleo de Processamento de Alto Desempenho.