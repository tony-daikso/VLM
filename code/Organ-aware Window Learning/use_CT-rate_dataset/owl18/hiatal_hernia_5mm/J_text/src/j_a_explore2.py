import os; os.environ["OMP_NUM_THREADS"]="2"
import pandas as pd, re, collections
exec(open("src/j_a_explore.py").read().split("def sents")[0])
def sents(t): return re.split(r"(?<=[.;])\s+|\|\|",t)
pats=[("esoph",r"esophag|oesophag"),("dilat",r"(esophag\w*|oesophag\w*)[^.]{0,50}(dilat|ectas|patul|enlarg|wide|expan|fluid|air)|(dilat|ectas|patul|enlarg|wide|expan|fluid|air)\w*[^.]{0,40}esophag"),
("ach",r"achala|megaesoph|mega-esoph"),("surg",r"fundopl|nissen|esophagect|oesophagect|pull.?up|gastric (tube|conduit)|conduit|gastric transposition|gastroesophageal anast|esophagogastr\w* anast|hiatal repair|hiatoplast|cruroplast|gastrect"),
("stomach",r"stomach|gastric|fundus"),("diaph",r"diaphragm[^.]{0,60}(defect|eventr|herni|elevat)|bochdalek|morgagni"),("egj",r"esophagogastric|gastroesophageal|cardia|gej|lower end of the esophagus")]
for key,pat in pats:
  for grp,sub in [("POS",d[d.pos]),("NEG",d[d.st_hiatal_hernia.isin(["unmentioned","absent"])])]:
    c=collections.Counter(); ncase=0
    for t in sub.txt:
      h=0
      for s in sents(t):
        if re.search(pat,s,re.I):
          w=re.sub(r"\d+","#",s.lower().strip())[:110]; c[w]+=1; h=1
      ncase+=h
    print("=====",key,grp,"cases",ncase,"of",len(sub),"sent",sum(c.values()))
    for w,n in c.most_common(18 if key in("esoph","stomach") else 30): print(n,"|",w)
