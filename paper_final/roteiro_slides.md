# Roteiro de slides: Roteamento consciente de memória em MoE

Apresentação de cerca de 12 minutos, com 13 slides. Grupo: João Vítor Baggio, Eric D Arriaga, Taylor Souza Frutuoso da Costa. AGL11157/INF01219, 2026/2.
Todos os números vêm do `artigo.tex`, que indica o arquivo de origem de cada um.

---

## 1. Título
- Roteamento consciente de memória em MoE: do MoE emulado ao Qwen3-30B-A3B numa GTX 1060
- Nomes, disciplina, link do GitHub e do Hugging Face

> Nota: "Queremos rodar e treinar MoE grande em hardware de estudante."

## 2. Motivação
- O MoE calcula pouco por token, mas precisa guardar todos os experts
- Qwen3-30B-A3B: cerca de 61 GB em bf16, contra 16 GB de RAM + 6 GB de VRAM
- SSD: cerca de 0,7–0,8 GB/s sustentado; um expert leva cerca de 10–13 ms
- Figura: diagrama VRAM / RAM / SSD (desenhar; pode ser a Tabela 1 do artigo)

> Nota: num MoE em hardware pequeno, o gargalo é a memória, não a conta.

## 3. Hipótese
- H: um roteador que conhece a hierarquia de memória reduz o tráfego de experts sem degradar a qualidade
- Dois cenários: fase 1 (emulada, controlada) e fase 2 (modelo real, offload físico)
- Métricas: perplexidade, trocas, bytes, latência e tempo por passo

## 4. Trabalhos relacionados
- Switch Transformer: loss de balanceamento
- Offload: Eliseev & Mazur, LLM in a flash, PowerInfer, Pre-gated MoE (atuam no serving, com o roteador já treinado)
- Mixtral: os experts se especializam em sintaxe, não em tema
- PEER e memory layers: bancos enormes de experts pequenos

> Nota: a nossa diferença é colocar a memória no *treino* ou na *decisão antecipada* do roteador.

## 5. Fase 1: método
- MoE com 32 experts, k=2, cerca de 48 M de parâmetros, WikiText-2, 3 sementes
- Emulador: 8 de 32 experts "quentes" (teto artificial), LRU por batch
- Loss: L = L_tarefa + λ·C_mem + β·L_balanço, com λ ∈ {0; 0,5; 1}, β = 0,01, custos c = (1, 10, 20)
- Baselines: λ=0 (= LRU) e denso

## 6. Fase 1: resultado principal
- Tabela 2 do artigo (PPL e trocas por semente) + Figura `fase1_ppl_swaps.pdf`
- PPL de teste: 351,06 ± 0,81 (λ=0), 333,42 ± 4,40 (λ=0,5), 333,78 ± 3,15 (λ=1)
- Trocas de 13,9–15,9 mil para 5,2–9,7 mil; p50 de cerca de 82–90 ms para 45–60 ms
- O proxy acompanha o emulador: Pearson 0,970 com bytes e 0,934 com trocas

> Nota: penalizar a memória não custou qualidade; até melhorou.

## 7. Fase 1: o colapso
- Figura `fase1_treino.pdf` (entropia, trocas e C_mem)
- Entropia final: 3,03 (λ=0), 2,36 e 2,24 (perto de ln 8, isto é, 8 experts quentes)
- C_mem fica em cerca de 1,03, o custo do nível quente: o roteador manda quase tudo para a VRAM
- O dilema: λ alto concentra (oligopólio); λ baixo troca demais (cerca de 66 trocas/passo), o que deixaria o treino lento em hardware pequeno
- Saída possível: treinar com λ baixo em hardware grande e usar no pequeno

> Nota: é colapso de diversidade, não de qualidade. Ressaltar que o teto é artificial e motivou a fase 2.

## 8. Fase 2: o modelo real
- Qwen3-30B-A3B: 48 camadas, 128 experts, top-8, 6.144 experts (54 GiB)
- Offload físico SSD → RAM (cerca de 1.400 experts) → VRAM
- Orçamento: só 5–6 experts novos por token vindos do SSD, contra 384 executados
- Figura: diagrama do pipeline (desenhar)

## 9. Fase 2: roteador LSTM antecipado
- Lê só tokens e decide com 1–3 tokens de antecedência
- Dois horizontes: L2 ≈ 3 (SSD→RAM) e L1 ≈ 1 (RAM→VRAM); k1=4, b2=5
- Treino: LoRA rank 4 nos experts + LSTM, base congelada, 1.000 passos, seq 32
- Engenharia: o profiling mostrou que o gargalo era o backward da LoRA, não o SSD (py-spy: 87,7% backward, 11,0% pread)

## 10. Fase 2: velocidade
- Gate original top-4 com offload: cerca de 320 s por passo (cerca de 3.300 leituras SSD/passo)
- LSTM antecipado: 3,29 s por passo em média, 1.000 passos em cerca de 55 min, pico de 4,6 GiB de VRAM
- Decode antecipado: stall zero no bench
- Mensagem: duas ordens de grandeza; treinar 30 B numa GPU de 6 GB virou viável

> Nota: avisar que o 320 s vem do relatório; o log bruto será confirmado (TODO no artigo).

## 11. Fase 2: qualidade
- Figura `fase2_lstm.pdf` + Tabela 3
- PPL de 28.014 (passo 0) para cerca de 450–560; estabiliza a partir do passo ~800
- Final: teste 518,39 (ctx 128) e 586,73 (ctx 32)
- Entropia do LSTM praticamente uniforme o treino todo (4,852 → 4,847, com ln 128 = 4,852)

> Nota: é um resultado negativo claro, não um bug escondido. Os baselines do gate original e dos densos não couberam ou falharam (limitação).

## 12. Discussão: por que o LSTM não preserva a qualidade
- Hipótese: os experts são granulares e sintáticos (análise do Mixtral)
- O gate original usa o estado refinado da camada anterior; o LSTM antecipa só com tokens e informação mais antiga
- Fatores não isolados: k1=4 (metade do top-8), LoRA rank 4, contexto curto, gradiente pequeno no LSTM
- Veredito: H se confirma na fase 1; na fase 2 se confirma no sistema e é refutada na qualidade

## 13. Conclusão e trabalhos futuros
- O roteamento consciente de memória funciona como sistema; a qualidade exige outro desenho
- Próximo passo: medir os baselines nas mesmas janelas e usar o gate original para antecipar
- Ideia: manter o gate original e somar alguns slots escolhidos pelo LSTM num banco separado de milhares de experts pequenos no SSD (na linha do PEER e das memory layers)
- Link do repositório

> Nota: fechar com a ideia do banco de experts, que é a continuação natural do resultado da fase 2.
