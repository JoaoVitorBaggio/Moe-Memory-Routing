# Fontes de cada número do artigo

Todos os caminhos são relativos à raiz do repositório.

| Número(s) | Fonte |
| --- | --- |
| E=32, k=2, B=8/32, d_model 256, 4 camadas, 4 cabeças, ctx 256, ~48 M parâmetros | README.md (tabela de decisões), results/debug_tinystories_2026-10-30.md (~47,9 M) |
| β=0,01; c=(1,10,20); w=\|Δc\|; λ ∈ {0; 0,5; 1} | docs/funcao-de-custo.md, configs/default.yaml |
| 2.336 passos, batch 4, seq 256, 2.391.808 tokens, 1 época | results/lambda_grid_wikitext_2026-10-31.md, results/lambda_grid_seeds_wikitext_2026-11-02.md |
| Denso: 16.090.880 parâmetros, d_ff 1024; semente 1 com batch 2 e 4.522 passos | results/baseline_dense_wikitext_2026-11-03.md |
| PPL test / p50 / trocas da semente 0 (351,88; 337,37; 330,18; 339,05; 82,43; 51,26; 45,20; 12,16; 13.890; 6.510; 6.370) | results/holdout_wikitext_2026-11-02.md |
| PPL test / p50 / trocas das sementes 1 e 2; média ± dp (351,06±0,81; 333,42±4,40; 333,78±3,15); denso 318,16 / 327,09; p50 do denso s2 12,55 | results/holdout_wikitext_2026-11-03.md |
| Dose–resposta s0 (PPL 351,87–351,89 e 330,18–330,46; p50 88,00 / 82,69 / 71,80 e 53,36 / 44,24 / 40,97) | results/dose_response_wikitext_2026-11-02.md |
| Pearson 0,970 / 0,934, Spearman 0,803 / 0,794, Spearman 0,29–0,32 por λ>0, 7.008 passos; entropia 3,458 → 3,029 / 2,362 / 2,244 | results/proxy_emulator_wikitext_2026-11-02.md |
| C_mem médio 21,05 / 1,044 / 1,028; trocas médias por passo 66,4 / 23,2 / 19,0 | outputs/proxy-emulator/summary.json (o mesmo valor foi recalculado de outputs/wikitext/lambda-*/train.jsonl) |
| Trocas por passo crescendo de <10 para ~30 com λ>0 | Figura 3, gerada de outputs/wikitext/lambda-*/train.jsonl (média dos últimos 100 passos: 30,7 e 28,4) |
| ln 32, ln 8, ln 128, ln 4 | contas, não medições |
| Qwen3-30B-A3B: 48 camadas, 128 experts, top-8, S_e = 9.437.184 B, 6.144 experts, 54 GiB, ~61 GB; bandas da Tabela 1 | docs/medicoes-hw-fedora-qwen3.md |
| Residente 3.082.214.946 B; VRAM cache 3 GiB / 341 experts; cgroup 9 GiB | outputs/qwen-lm-lstm-1000-L1-20261112-134051/summary.json (estimate) |
| k1=4, k2=6, b2=5, L1=1, L2=3, LoRA r=4, α=8 | scripts/night_batch.py (args da avaliação do checkpoint L1); k1=4 e seq_len 32 também no summary.json |
| LSTM com embedding 64 e oculto 64; lr 1e-4, Adam com betas 0,9/0,999 | outputs/qwen-lm-lstm-1000-L1-20261112-134051/checkpoint/meta.json |
| Passo médio 3,29 s, mediana 3,18 s, soma 3.292,7 s (~55 min) | outputs/qwen-lm-lstm-1000-L1-20261112-134051/summary.json (steps[].step_s) |
| Pico de VRAM 4.664 MiB | outputs/qwen-lm-lstm-1000-L1-20261112-134051/vram_mem.txt |
| Eval interna: 28.014 / 2.114 / 3.239 / 1.626 / 2.398 / 560 / 1.032 / 584 / 457 / 456 / 551 (992 tokens) | mesmo summary.json (evals) |
| Entropia do LSTM 4,8520 → 4,8471; entropia hot 1,3863 → 1,3644; norma do grad do LSTM 3,4e-4 → 2,0e-3 | mesmo summary.json (steps[].router_entropy, hot_entropy, lstm_grad_norm) |
| PPL final 512,68 / 412,23 / 586,73 / 518,39; eval_wall 245,38 s e 112,17 s (→ ~33 e ~74 tok/s) | outputs/night-paper-20261113-114446/b-{val,test}-{32,128}.json |
| Baselines a/c/d/e falharam (código 1) | outputs/night-paper-20261113-114446/summary.json |
| Gate original top-8: 5.478.979.584 B > 5.368.709.120 B | outputs/qwen-eval-qwenrouter-E1-20261112-133846/run.err (também em docs/metodo-router-lstm-adiantado.md) |
| ~320 s/passo e ~3.300 leituras SSD/passo (gate top-4) | SÓ docs/relatorio.md (GitHub main, commit 8c057c9; ausente no clone local) e no card do HF. Log bruto não encontrado em outputs/ → TODO |
| Passo ~100 s / backward ~89 s (101,7 / 89,1) antes do PR #36; 28,1 / 17,0 depois; 3,5 s com AdamW esparso | outputs/qwen-lm-time-seq32-pr34-20261110-221444, outputs/qwen-lm-lora-fatia-seq32-pr36-20261111-153516, outputs/qwen-lm-cold-D2-sparseadamw-20261112-131048 (summary.json, passo 3) |
| py-spy: backward 87,7%, select_backward 36,2%, InputBuffer::add 29,0%, pread 11,0% | outputs/qwen-lm-pyspy-seq32-20261111-133215/pyspy_analysis.txt |
| Decode antecipado com stall zero (32 tokens, k1=4, b2=5) | docs/metodo-router-lstm-adiantado.md |
