import os,re,json,time,random,unicodedata,zipfile,urllib.request,argparse
from pathlib import Path
from collections import Counter
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sacrebleu
ROOT=Path("/root/autodl-tmp/seq2seq_attention_course");D=ROOT/"data";L=ROOT/"logs";C=ROOT/"checkpoints";P=ROOT/"predictions";F=ROOT/"figures";R=ROOT/"results"
for x in [D,L,C,P,F,R]:x.mkdir(parents=True,exist_ok=True)
URL="https://download.pytorch.org/tutorial/data.zip";MAXLEN=20;SP=["<pad>","<unk>","<sos>","<eos>"]
def norm(s):
 s=unicodedata.normalize("NFKC",s.strip().lower());s=re.sub(r"([.!?,;:()\"'])",r" \1 ",s);return re.sub(r"\s+"," ",s)
def prepare():
 z=D/"data.zip";raw=D/"eng-fra.txt"
 if not z.exists():urllib.request.urlretrieve(URL,z)
 with zipfile.ZipFile(z) as q:
  n=next(x for x in q.namelist() if x.endswith("eng-fra.txt"))
  with q.open(n) as a,open(raw,"wb") as b:b.write(a.read())
 seen=set();ps=[];lines=0
 for line in open(raw,encoding="utf8",errors="replace"):
  lines+=1
  if "\t" not in line:continue
  fr,en=line.rstrip("\n").split("\t")[:2];fr,en=norm(fr),norm(en)
  if not fr or not en or len(fr.split())>MAXLEN or len(en.split())>MAXLEN or (fr,en) in seen:continue
  seen.add((fr,en));ps.append({"src":fr,"tgt":en})
 r=random.Random(42);r.shuffle(ps);n=len(ps);a=int(.8*n);b=int(.9*n);sets=[ps[:a],ps[a:b],ps[b:]]
 for name,rows in zip(["train","valid","test"],sets):
  with open(D/(name+".jsonl"),"w",encoding="utf8") as f:
   for x in rows:f.write(json.dumps(x,ensure_ascii=False)+"\n")
 def voc(rows,k):
  c=Counter(w for x in rows for w in x[k].split());itos=SP+sorted(c);return {"itos":itos,"stoi":{w:i for i,w in enumerate(itos)}}
 sv=voc(sets[0],"src");tv=voc(sets[0],"tgt");json.dump(sv,open(D/"src_vocab.json","w"));json.dump(tv,open(D/"tgt_vocab.json","w"))
 st={"url":URL,"download_date":time.strftime("%Y-%m-%d"),"raw_lines":lines,"pairs":len(ps),"train":a,"valid":b-a,"test":n-b,"src_vocab":len(sv["itos"]),"tgt_vocab":len(tv["itos"]),"max_tokens":MAXLEN,"split_seed":42};json.dump(st,open(D/"stats.json","w"),indent=2);print(json.dumps(st,indent=2))
class DS(Dataset):
 def __init__(self,rows,sv,tv):
  self.r=[([sv.get(w,1) for w in x["src"].split()]+[3],[tv.get(w,1) for w in x["tgt"].split()]+[3],x) for x in rows]
 def __len__(self):return len(self.r)
 def __getitem__(self,i):return self.r[i]
def coll(b):
 xs,ys,m=zip(*b);sx=torch.zeros(len(b),max(map(len,xs)),dtype=torch.long);sy=torch.zeros(len(b),max(map(len,ys)),dtype=torch.long)
 for i,(x,y,_) in enumerate(zip(xs,ys,m)):sx[i,:len(x)]=torch.tensor(x);sy[i,:len(y)]=torch.tensor(y)
 return sx,sy,m
class M(nn.Module):
 def __init__(self,sv,tv,attn):
  super().__init__();e=64;h=128;self.a=attn;self.e=nn.Embedding(len(sv["itos"]),e,padding_idx=0);self.g=nn.GRU(e,h,batch_first=True);self.d=nn.Embedding(len(tv["itos"]),e,padding_idx=0);self.dg=nn.GRU(e+(h if attn else 0),h,batch_first=True);self.o=nn.Linear(h+(h if attn else 0),len(tv["itos"]));self.q=nn.Linear(h,h,bias=False);self.k=nn.Linear(h,h,bias=False);self.v=nn.Linear(h,1,bias=False)
 def st(self,y,h,e,mask):
  x=self.d(y).unsqueeze(1);w=None
  if self.a:
   s=self.v(torch.tanh(self.k(e)+self.q(h[-1]).unsqueeze(1))).squeeze(-1).masked_fill(~mask,-1e9);w=torch.softmax(s,-1);c=torch.bmm(w.unsqueeze(1),e);x=torch.cat([x,c],-1)
  o,h=self.dg(x,h);o=o.squeeze(1)
  if self.a:o=torch.cat([o,c.squeeze(1)],-1)
  return self.o(o),h,w
 def forward(self,s,t,tf):
  e,h=self.g(self.e(s));mask=s.ne(0);y=t[:,0];O=[];W=[]
  for i in range(1,t.size(1)):
   o,h,w=self.st(y,h,e,mask);O.append(o);W.append(w);y=t[:,i] if random.random()<tf else o.argmax(-1)
  return torch.stack(O,1),W
 @torch.no_grad()
 def gen(self,s):
  e,h=self.g(self.e(s));mask=s.ne(0);y=torch.full((s.size(0),),2,dtype=torch.long,device=s.device);O=[];W=[]
  for _ in range(22):
   o,h,w=self.st(y,h,e,mask);y=o.argmax(-1);O.append(y);W.append(w)
  return torch.stack(O,1),W
def ce(o,t):return nn.functional.cross_entropy(o.reshape(-1,o.size(-1)),t[:,1:o.size(1)+1].reshape(-1),ignore_index=0)
def run(attn=False):
 rows=[[json.loads(x) for x in open(D/(n+".jsonl"),encoding="utf8")] for n in ["train","valid","test"]];rows=[rows[0][:2048],rows[1][:256],rows[2][:256]];sv=json.load(open(D/"src_vocab.json"));tv=json.load(open(D/"tgt_vocab.json"));dev=torch.device("cuda" if torch.cuda.is_available() else "cpu");m=M(sv,tv,attn).to(dev);opt=torch.optim.Adam(m.parameters(),lr=.001);tr=DataLoader(DS(rows[0],sv["stoi"],tv["stoi"]),64,shuffle=True,collate_fn=coll);va=DataLoader(DS(rows[1],sv["stoi"],tv["stoi"]),64,collate_fn=coll);tag=("attention" if attn else "baseline")+"_seed42_smoke";t0=time.time()
 m.train();tl=0
 for s,t,_ in tr:
  s,t=s.to(dev),t.to(dev);opt.zero_grad();o,_=m(s,t,.5);z=ce(o,t);z.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();tl+=z.item()*s.size(0)
 m.eval();vl=0
 with torch.no_grad():
  for s,t,_ in va:s,t=s.to(dev),t.to(dev);o,_=m(s,t,0);vl+=ce(o,t).item()*s.size(0)
 torch.save({"model":m.state_dict()},C/(tag+".pt"))
 m.load_state_dict(torch.load(C/(tag+".pt"),map_location=dev)["model"]);te=DataLoader(DS(rows[2],sv["stoi"],tv["stoi"]),64,collate_fn=coll);hy=[];re=[];outs=[];att=[]
 with torch.no_grad():
  for s,t,meta in te:
   pr,W=m.gen(s.to(dev))
   for i,x in enumerate(meta):
    def dec(ids):
     z=[]
     for j in ids:
      w=tv["itos"][int(j)]
      if w=="<eos>":break
      if w not in SP:z.append(w)
     return " ".join(z)
    h=dec(pr[i].cpu());hy.append(h);re.append(x["tgt"]);outs.append({"src":x["src"],"ref":x["tgt"],"hyp":h,"src_len":len(x["src"].split())})
    if attn and len(att)<4:att.append([w[i].cpu() for w in W])
 with open(P/(tag+".jsonl"),"w",encoding="utf8") as f:
  for x in outs:f.write(json.dumps(x,ensure_ascii=False)+"\n")
 if attn:
  for j,W in enumerate(att):
   plt.figure(figsize=(8,5));plt.imshow(torch.stack(W).numpy(),aspect="auto",cmap="viridis");plt.colorbar();plt.tight_layout();plt.savefig(F/(tag+"_att"+str(j)+".png"));plt.close()
 bm=sacrebleu.metrics.BLEU();b=bm.corpus_score(hy,[re]);c=sacrebleu.corpus_chrf(hy,[re]);res={"model":"attention" if attn else "baseline","seed":42,"best_epoch":1,"train_loss":tl/len(tr.dataset),"val_loss":vl/len(va.dataset),"bleu":b.score,"chrf":c.score,"signature":str(bm.get_signature()),"params":sum(x.numel() for x in m.parameters()),"seconds":time.time()-t0,"n_test":len(outs)};json.dump(res,open(R/(tag+".json"),"w"),indent=2);print(json.dumps(res,indent=2))
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--prepare",action="store_true");p.add_argument("--smoke",action="store_true");p.add_argument("--attn",action="store_true");a=p.parse_args()
 if a.prepare:prepare()
 if a.smoke:run(a.attn)
