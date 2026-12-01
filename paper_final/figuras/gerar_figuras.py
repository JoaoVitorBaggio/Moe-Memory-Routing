# Gera as figuras do artigo. Entradas (copiadas do repo): data/s0_l{0,0.5,1}.jsonl = outputs/wikitext/lambda-*/train.jsonl (semente 0);
# data/lstm_summary.json = outputs/qwen-lm-lstm-1000-L1-20261112-134051/summary.json. Fig. 2 usa os números de results/holdout_wikitext_2026-11-0{2,3}.md.
import json, math, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9})
def load(p): return [json.loads(l) for l in open(p) if l.strip() and json.loads(l).get("event")=="step"]
def ma(x,w=50):
    x=np.asarray(x,float); c=np.cumsum(np.insert(x,0,0)); r=(c[w:]-c[:-w])/w
    return np.concatenate([np.full(w-1,np.nan),r])
runs={0.0:"data/s0_l0.jsonl",0.5:"data/s0_l0.5.jsonl",1.0:"data/s0_l1.jsonl"}
fig,ax=plt.subplots(1,3,figsize=(11,3.1))
stats={}
for lam,p in runs.items():
    r=load(p); s=[x["step"] for x in r]
    ax[0].plot(s,[x["entropy"] for x in r],label=f"λ={lam:g}",lw=1)
    ax[1].plot(s,ma([x["swaps"] for x in r]),label=f"λ={lam:g}",lw=1)
    ax[2].plot(s,ma([x["c_mem"] for x in r]),label=f"λ={lam:g}",lw=1)
    stats[lam]=dict(n=len(r),ent_last=r[-1]["entropy"],swaps_mean=float(np.mean([x["swaps"] for x in r])),cmem_mean=float(np.mean([x["c_mem"] for x in r])),
                    swaps_last100=float(np.mean([x["swaps"] for x in r[-100:]])), cmem_last100=float(np.mean([x["c_mem"] for x in r[-100:]])))
ax[0].axhline(math.log(32),ls="--",c="gray",lw=.8); ax[0].text(1200,math.log(32)-.08,"ln 32 (uniforme)",fontsize=7,color="gray")
ax[0].axhline(math.log(8),ls=":",c="gray",lw=.8); ax[0].text(1200,math.log(8)+.03,"ln 8 (= B quentes)",fontsize=7,color="gray")
ax[0].set_title("Entropia do roteador"); ax[0].set_xlabel("passo")
ax[1].set_title("Trocas por passo (MM 50)"); ax[1].set_xlabel("passo")
ax[2].set_title("$C_{mem}$ por passo (MM 50)"); ax[2].set_xlabel("passo"); ax[2].set_yscale("log")
ax[0].legend(fontsize=7,loc="lower left")
fig.tight_layout(); fig.savefig("fig/fase1_treino.pdf"); fig.savefig("fig/fase1_treino.png",dpi=150)
json.dump(stats,open("fig/fase1_stats.json","w"),indent=1); print(stats)

# Fig 2: holdout test PPL vs swaps, 3 seeds (from results/holdout_wikitext_2026-11-02.md and -11-03.md)
H={0.0:[(351.88,13890),(351.04,14124),(350.26,15854)],
   0.5:[(337.37,6510),(334.21,5298),(328.68,9675)],
   1.0:[(330.18,6370),(335.11,5196),(336.05,5694)]}
dense=[339.05,318.16,327.09]
fig,ax=plt.subplots(figsize=(4.6,3.0))
for lam,pts in H.items():
    ax.scatter([b for a,b in pts],[a for a,b in pts],label=f"MoE λ={lam:g}",s=25)
for i,d in enumerate(dense):
    ax.axhline(d,ls=":",c="gray",lw=.8)
ax.text(5200,dense[0]+1,"denso (3 sementes, sem trocas)",fontsize=7,color="gray")
ax.set_xlabel("trocas no split test (1×B, emulador)"); ax.set_ylabel("PPL test"); ax.legend(fontsize=7)
ax.set_title("Fase 1: qualidade × trocas (3 sementes)")
fig.tight_layout(); fig.savefig("fig/fase1_ppl_swaps.pdf"); fig.savefig("fig/fase1_ppl_swaps.png",dpi=150)

# Fig 3: LSTM run
d=json.load(open("data/lstm_summary.json")); st=d["steps"]
fig,ax=plt.subplots(1,3,figsize=(10,2.9))
ev=d["evals"]
ax[0].plot([e["step"] for e in ev],[e["eval_perplexity"] for e in ev],"o-",ms=3)
ax[0].set_yscale("log"); ax[0].set_title("PPL de validação interna (~992 tokens)"); ax[0].set_xlabel("passo")
ax[1].plot([x["step"] for x in st],ma([x["loss"] for x in st]),lw=1)
ax[1].set_title("Loss de treino, média móvel 50"); ax[1].set_xlabel("passo")
ax[2].plot([x["step"] for x in st],[x["router_entropy"] for x in st],lw=1,label="entropia do LSTM")
ax[2].axhline(math.log(128),ls="--",c="gray",lw=.8,label="ln 128 (uniforme)")
ax[2].set_title("Entropia do roteador LSTM"); ax[2].set_xlabel("passo"); ax[2].legend(fontsize=7)
ax[2].set_ylim(4.845, 4.853)
fig.tight_layout(); fig.savefig("fig/fase2_lstm.pdf"); fig.savefig("fig/fase2_lstm.png",dpi=150)
ent=[x["router_entropy"] for x in st]
print("lstm entropy min/max", min(ent), max(ent), "ln128", math.log(128), "hot ent first/last", st[0]["hot_entropy"], st[-1]["hot_entropy"], "ln4", math.log(4))
print("lstm grad first/last", st[0]["lstm_grad_norm"], st[-1]["lstm_grad_norm"])
