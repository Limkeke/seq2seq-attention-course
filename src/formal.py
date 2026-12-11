import sys,json,time,random,csv,math
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import sacrebleu
sys.path.insert(0,"/root/autodl-tmp/seq2seq_attention_course/src")
from experiment import M,DS,coll,ce,ROOT,D,L,C,P,F,R
CFG=json.load(open(ROOT/"configs/formal.json"))
def setseed(s):random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
def load():
 rows=[[json.loads(x) for x in open(D/(n+".jsonl"),encoding="utf8")] for n in ["train","valid","test"]]
 rows=[rows[0][:20000],rows[1][:2000],rows[2][:2000]]
 return rows,json.load(open(D/"src_vocab.json")),json.load(open(D/"tgt_vocab.json"))
def decode(ids,itos):
 z=[]
 for j in ids:
  w=itos[int(j)]
  if w=="<eos>":break
  if w not in ["<pad>","<unk>","<sos>","<eos>"]:z.append(w)
 return " ".join(z)
def one(attn,seed):
 setseed(seed);rows,sv,tv=load();dev=torch.device("cuda" if torch.cuda.is_available() else "cpu");m=M(sv,tv,attn).to(dev);opt=torch.optim.Adam(m.parameters(),lr=CFG["learning_rate"]);tr=DataLoader(DS(rows[0],sv["stoi"],tv["stoi"]),CFG["batch_size"],shuffle=True,collate_fn=coll);va=DataLoader(DS(rows[1],sv["stoi"],tv["stoi"]),CFG["batch_size"],collate_fn=coll);tag=("attention" if attn else "baseline")+f"_seed{seed}";best=1e9;bad=0;hist=[];start=time.time()
 for ep in range(1,CFG["epochs"]+1):
  m.train();tl=0
  for s,t,_ in tr:
   s,t=s.to(dev),t.to(dev);opt.zero_grad();o,_=m(s,t,CFG["teacher_forcing_ratio"]);z=ce(o,t);z.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),CFG["clip"]);opt.step();tl+=z.item()*s.size(0)
  m.eval();vl=0
  with torch.no_grad():
   for s,t,_ in va:
    s,t=s.to(dev),t.to(dev);o,_=m(s,t,0);vl+=ce(o,t).item()*s.size(0)
  rec={"epoch":ep,"train_loss":tl/len(tr.dataset),"val_loss":vl/len(va.dataset)};hist.append(rec);open(L/(tag+".jsonl"),"a").write(json.dumps(rec)+"\n")
  if rec["val_loss"]<best:best=rec["val_loss"];bad=0;torch.save({"model":m.state_dict(),"best_epoch":ep,"cfg":CFG},C/(tag+".pt"))
  else:bad+=1
  if bad>=CFG["patience"]:break
 m.load_state_dict(torch.load(C/(tag+".pt"),map_location=dev)["model"]);m.eval();test=DataLoader(DS(rows[2],sv["stoi"],tv["stoi"]),CFG["batch_size"],collate_fn=coll);hy=[];refs=[];out=[];testloss=0;att=[]
 with torch.no_grad():
  for s,t,meta in test:
   s,t=s.to(dev),t.to(dev);o,W=m(s,t,0);testloss+=ce(o,t).item()*s.size(0);pr,W=m.gen(s)
   for i,x in enumerate(meta):
    h=decode(pr[i].cpu(),tv["itos"]);hy.append(h);refs.append(x["tgt"]);out.append({"src":x["src"],"ref":x["tgt"],"hyp":h,"src_len":len(x["src"].split())})
    if attn and len(att)<4:att.append([w[i].cpu() for w in W])
 with open(P/(tag+".jsonl"),"w",encoding="utf8") as f:
  for x in out:f.write(json.dumps(x,ensure_ascii=False)+"\n")
 if attn:
  import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
  for j,W in enumerate(att):
   plt.figure(figsize=(8,5));plt.imshow(torch.stack(W).numpy(),aspect="auto",cmap="viridis");plt.colorbar();plt.xlabel("source position");plt.ylabel("generated step");plt.tight_layout();plt.savefig(F/(tag+"_att"+str(j)+".png"),dpi=140);plt.close()
 b=sacrebleu.metrics.BLEU();score=b.corpus_score(hy,[refs]);ch=sacrebleu.corpus_chrf(hy,[refs]);res={"model":"attention" if attn else "baseline","seed":seed,"best_epoch":len(hist),"epochs_ran":len(hist),"val_loss":best,"test_loss":testloss/len(test.dataset),"bleu":score.score,"chrf":ch.score,"signature":str(b.get_signature()),"params":sum(x.numel() for x in m.parameters()),"seconds":time.time()-start,"n_test":len(out)};json.dump(res,open(R/(tag+".json"),"w"),indent=2);return res,hist
def main():
 allr=[]
 for seed in CFG["seeds"]:
  for attn in [False,True]:
   res,h=one(attn,seed);allr.append(res);print(json.dumps(res))
 with open(R/"all_runs.csv","w",newline="",encoding="utf8") as f:
  w=csv.DictWriter(f,fieldnames=allr[0].keys());w.writeheader();w.writerows(allr)
 keys=["bleu","chrf","test_loss","params","seconds","best_epoch","epochs_ran"]
 with open(R/"summary.csv","w",newline="",encoding="utf8") as f:
  w=csv.writer(f);w.writerow(["model","metric","mean","std"])
  for model in ["baseline","attention"]:
   rr=[x for x in allr if x["model"]==model]
   for k in keys:
    v=[float(x[k]) for x in rr];w.writerow([model,k,sum(v)/len(v),(sum((q-sum(v)/len(v))**2 for q in v)/len(v))**.5])
 groups=[]
 for tag in ["baseline","attention"]:
  pp=[json.loads(x) for x in open(P/(tag+"_seed42.jsonl"),encoding="utf8")]
  for lo,hi in [(1,5),(6,10),(11,15),(16,999)]:
   q=[x for x in pp if lo<=x["src_len"]<=hi];hs=[x["hyp"] for x in q];rs=[x["ref"] for x in q];groups.append({"model":tag,"group":f"{lo}-{hi if hi<999 else 'plus'}","n":len(q),"bleu":sacrebleu.corpus_bleu(hs,[rs]).score if q else 0,"chrf":sacrebleu.corpus_chrf(hs,[rs]).score if q else 0})
 with open(R/"length_analysis.csv","w",newline="",encoding="utf8") as f:w=csv.DictWriter(f,fieldnames=groups[0].keys());w.writeheader();w.writerows(groups)
 base=[json.loads(x) for x in open(P/"baseline_seed42.jsonl",encoding="utf8")];att=[json.loads(x) for x in open(P/"attention_seed42.jsonl",encoding="utf8")]
 with open(R/"examples.md","w",encoding="utf8") as f:
  f.write("# 真实测试案例（seed 42）\n\n")
  for i,(a,b) in enumerate(zip(base[:8],att[:8]),1):f.write(f"## Case {i}\n- Source: {a['src']}\n- Reference: {a['ref']}\n- Baseline: {a['hyp']}\n- Attention: {b['hyp']}\n\n")
 with open(ROOT/"EXPERIMENT_REPORT.md","w",encoding="utf8") as f:f.write("# 注意力机制对Seq2Seq机器翻译性能的影响研究与实践\n\n正式实验已完成。请结合 results/all_runs.csv、results/summary.csv、results/length_analysis.csv 和 results/examples.md 撰写结论。BLEU为语料级指标，不是逐句正确率；注意力权重用于译文分析，不直接构成因果解释。\n")
if __name__=="__main__":main()
