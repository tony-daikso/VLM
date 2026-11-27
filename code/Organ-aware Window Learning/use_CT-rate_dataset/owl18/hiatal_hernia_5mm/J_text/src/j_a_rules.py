"""J_text / agent A: rule-based report text search for indirect hiatal-hernia cues among v6 negatives.
Text statistics only: no labels changed, no label file written, no model scores used.
Reads train_reports.csv only (dev is a split of train). Official validation (test_locked) never opened."""
import os; os.environ["OMP_NUM_THREADS"]="2"
import pandas as pd, re, numpy as np
OUT="/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/J_text"
R="/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv"
U="/media/daikso/Tony/CT-rate/owl18/all5mm/heads/U5_opt6/data5mm"
B="/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm/A_baseline/baseline_scores.csv"
r=pd.read_csv(R); r["volume"]=r.VolumeName.str.replace(".nii.gz","",regex=False)
a=pd.read_csv(U+"/opt6_aux_traindev.csv",usecols=["volume","split","st_hiatal_hernia"])
b=pd.read_csv(B,usecols=["case_id","split","label"])
assert not a.volume.str.startswith("valid").any() and not b.case_id.str.startswith("valid").any()
assert set(a.volume)==set(b.case_id)
d=a.merge(r[["volume","Findings_EN","Impressions_EN"]],on="volume",how="left")
d=d.merge(b.rename(columns={"case_id":"volume","split":"split_b"}),on="volume")
assert (d.split==d.split_b).all()
print("missing report text:",d.Findings_EN.isna().sum(), d.Impressions_EN.isna().sum())
d["patient"]=d.volume.str.rsplit("_",n=2).str[0]
d["grp"]=d.st_hiatal_hernia.map({"present":"pos","probable":"probable","absent":"neg","unmentioned":"neg"})
print(pd.crosstab([d.split,d.st_hiatal_hernia],d.label))

def sents(t):
    if not isinstance(t,str): return []
    t=t.replace("\n"," ")
    return [s.strip() for s in re.split(r"(?<=[.;?!])\s+|(?<=[.;])(?=[A-Za-z])",t) if s.strip()]

NEG_PRE=re.compile(r"\b(no|not|without|none|neither|nor|negative for|free of|absence of|absent|rule out|ruled out|exclude|excluded)\b",re.I)
TERM=re.compile(r"\b(was|were|is|are|detected|observed|seen|noted|identified|present|but|however|which|that)\b",re.I)
NEG_POST=re.compile(r"\b(not (been )?(observed|detected|seen|present|evident|identified|found|noted|visualized|monitored|followed|considered|evaluated in favor)|(was|were|is|are) not\b|absent|ruled out|excluded|no longer)",re.I)
CLAUSE_PRE=re.compile(r"[,;:(]|\bbut\b|\bhowever\b|\bwhereas\b|\band\b|\bwhile\b",re.I)
CLAUSE_POST=re.compile(r"[,;:)]|\bbut\b|\bhowever\b|\bwhereas\b|\bwhile\b|\.",re.I)
UNCERT=re.compile(r"\?|suspic|possib|probab|equivocal|questionable|may be|might|cannot be excluded|could not be excluded|differential|in favor of",re.I)

def negated(s,st,en):
    pre=s[:st]; cut=0
    for m in CLAUSE_PRE.finditer(pre): cut=m.end()
    pre=pre[cut:]
    toks=list(re.finditer(r"\S+",pre))[-7:]
    win=pre[toks[0].start():] if toks else ""
    nm=None
    for m in NEG_PRE.finditer(win): nm=m
    if nm is not None and not TERM.search(win[nm.end():]): return True
    post=s[en:]; m=CLAUSE_POST.search(post); post=post[:m.start()] if m else post
    post=" ".join(post.split()[:9])
    return bool(NEG_POST.search(post))

ES=r"\b(?:o)?esophag\w*"
CAT={
 "1a_stomach_intrathoracic":[r"intrathoracic (stomach|gastric)|upside[- ]down stomach|thoracic stomach|\bparaesophageal (diaphragmatic )?(hernia|herniation|type)|para-esophageal hern|rolling (type )?hern",
     r"\b(stomach|gastric|fundus|gastric corpus|stomach corpus|esophagogastric junction|gastroesophageal junction|cardio-?esophageal junction|egj)\b[^.;]{0,60}(herniat|\bhernia|displac\w* (into|towards|to) the (thora|mediast|chest|hemithorax)|(into|towards|to) the (thora|mediast|chest|hemithorax)|above the diaphragm|supradiaphragm|\bin the (thora|mediast|hemithorax)|at the (thoracic|mediastinal) level|intrathoracic)",
     r"\b(herniat\w*|hernia)\b[^.;]{0,30}\b(stomach|gastric|fundus)\b"],
 "1b_bochdalek":[r"bochdal\w*"],
 "1c_morgagni":[r"morgagn\w*"],
 "1d_other_diaphragm_hernia_defect":[r"diaphragm\w*[^.;]{0,40}(hernia|herniat|defect)|(hernia|herniat\w*|defect)[^.;]{0,40}diaphragm|\bcrus\b[^.;]{0,40}(defect|herni)|(defect|herni\w*)[^.;]{0,30}\bcrus\b"],
 "2_hiatus_wide":None,  # custom
 "3a_esoph_dilat_fluid":[ES+r"[^.;]{0,50}\b(dilat|ectas|ectatic|patul|distend|distension|distant|enlarg|increase in (its )?calib|calibration increase|increased calib|wide lumen|air-fluid|fluid level|fluid-level|fluid leveling|fluid retention|secretion|retention|debris|food)",
     r"\b(dilat\w*|ectas\w*|ectatic|patulous|distension|distended|enlarg\w*|air-fluid level\w*|fluid level\w*|fluid leveling|fluid retention|secretions?)\b[^.;]{0,40}"+ES],
 "3b_distal_esoph_wall_thick":[r"(\b(distal|lower (end|part|third|segment|portion)|mid-distal)\b[^.;]{0,25}\b(o)?esophag\w*|\besophagogastric\b|\bgastroesophageal\b|\bcardio-?esophageal\b|\bcardia\b)[^.;]{0,60}(wall thick|thicken|mural)",
     r"(wall thick\w*|thickening)[^.;]{0,60}(distal (part of the |end of the )?(o)?esophag|lower (end|part|third) of the (o)?esophag|esophagogastric|gastroesophageal|\bcardia\b)"],
 "3c_achalasia":[r"achalas\w*|mega-? ?esophag\w*"],
 "4a_antireflux_hiatal_surgery":[r"fundoplicat\w*|\bnissen\b|\btoupet\b|hiatal (hernia )?repair|hiatoplast\w*|cruroplast\w*|hernia repair[^.;]{0,30}(hiat|esoph)|(hiat|esoph)\w*[^.;]{0,30}hernia repair"],
 "4b_esophagectomy_pullup_conduit":[r"(o)?esophagectom\w*|gastric pull|pull[- ]up|(?<!naso)(?<!naso-)(?<!oro)\bgastric (tube|conduit)|conduit[^.;]{0,30}(gastr|esoph)|\b(gastr|esoph)\w*[^.;]{0,30}conduit|gastric transposition|esophago-?gastr\w* anastomos\w*|gastro-?esophag\w* anastomos\w*|esophagogastrostom\w*|ivor lewis|mckeown|transhiatal"],
 "4c_gastrectomy":[r"gastrectom\w*"],
 "5a_hernia_wording_hiatal_site":None, # custom
 "5b_hernia_unspecified_site":None,
 "5c_hiatus_mention_no_hernia":None,
}
SITE=re.compile(r"\b(hiat\w*|(o)?esophag\w*|gastroesophag\w*|esophagogastr\w*|stomach|gastric|fundus|paraesophag\w*|sliding|cardia|egj)\b",re.I)
VARIANT=re.compile(r"hiat\w* ?hern|hiatus hern|hiatal herniat|hiatial|hiatel|hiyatal|hyatal|hiatual|sliding (type )?(\w+ )?hern",re.I)
OTHER=re.compile(r"inguinal|umbilical|ventral|epigastric|incisional|subxiphoid|xiphoid|abdominal wall|anterior abdominal|bochdal|morgagn|\bdis[ck]\b|nucleus|schmorl|\blung\b|pulmonary|spinal|vertebra|femoral|spigelian|parastomal|diaphragm|\bcrus\b|intercostal|chest wall|thoracic wall|subcutaneous|midline|linea|paraumbilical|lumbar|hernia sac|mesenteric|omental|fat herniation|adipose",re.I)
HERN=re.compile(r"\bherni\w*",re.I)
HIAT=re.compile(r"\bhiat\w*",re.I)
WIDE=re.compile(r"wide|widen\w*|enlarg\w*|\blax\w*|larg\w*|expan\w*|dilat\w*|prominen\w*|loose|insufficien\w*|patulous",re.I)
NORMAL=re.compile(r"normal|natural|unremarkable|\bno\b|\bnot\b|without|\bnone\b",re.I)
LOWER=re.compile(r"esophagogastric|gastroesophageal|lower end|distal (part of the )?(o)?esophag|\bhiat\w*|\bcardia\b|\begj\b",re.I)
NORM_LOWER=re.compile(r"(esophagogastric junction|gastroesophageal junction|lower end of the (o)?esophagus|distal (part of the )?(o)?esophagus|esophageal hiatus|\bhiatus)[^.;]{0,40}(normal|natural|unremarkable)|(normal|natural)[^.;]{0,30}(esophagogastric junction|gastroesophageal junction|distal (part of the )?(o)?esophagus|esophageal hiatus)|\bno [^.;]{0,40}patholog[^.;]{0,40}(distal (part of the )?(o)?esophagus|esophagogastric junction)",re.I)
CAT={k:([re.compile(p,re.I) for p in v] if v else None) for k,v in CAT.items()}

def aortic(s,m):
    return bool(re.search(r"aort\w*\s*$",s[:m.start()][-20:],re.I)) or bool(re.match(r"\w*\s+aortic",s[m.start():],re.I))

def case_hits(text):
    hits=[]  # (cat, sentence, matched, negated, uncertain)
    for s in sents(text):
        for k,pats in CAT.items():
            if pats is None: continue
            for p in pats:
                for m in p.finditer(s):
                    if k=="1d_other_diaphragm_hernia_defect" and re.search(r"bochdal|morgagn|eventr",s,re.I): continue
                    if k=="3a_esoph_dilat_fluid" and re.search(r"hiat\w*\s+(is|was)?\s*(wide|enlarg)",s,re.I): pass
                    hits.append((k,s,m.group(0),negated(s,m.start(),m.end()),bool(UNCERT.search(s)))); break
                else: continue
                break
        # 2 hiatus wide: hiat* token, not aortic, not followed by hernia; widening word within 40 chars either side
        for m in HIAT.finditer(s):
            if aortic(s,m) or re.match(r"\w*\s+(\w+\s+)?hern",s[m.start():],re.I): continue
            win=s[max(0,m.start()-40):m.end()+40]
            w=WIDE.search(win)
            if w:
                hits.append(("2_hiatus_wide",s,win.strip(),negated(s,m.start(),m.end()) or negated(win,w.start(),w.end()),bool(UNCERT.search(s)))); break
        # 5 hernia wording
        hm=list(HERN.finditer(s)); vm=VARIANT.search(s)
        if vm or (hm and SITE.search(s)):
            mm=vm or hm[0]
            hits.append(("5a_hernia_wording_hiatal_site",s,mm.group(0),negated(s,mm.start(),mm.end()),bool(UNCERT.search(s))))
        elif hm and not OTHER.search(s):
            hits.append(("5b_hernia_unspecified_site",s,hm[0].group(0),negated(s,hm[0].start(),hm[0].end()),bool(UNCERT.search(s))))
        if not hm:
            for m in HIAT.finditer(s):
                if not aortic(s,m):
                    hits.append(("5c_hiatus_mention_no_hernia",s,m.group(0),False,bool(UNCERT.search(s)))); break
        # 6 esophagus evaluated normal
        if re.search(ES,s,re.I) and NORMAL.search(s) and not HERN.search(s):
            hits.append(("6_esoph_normal",s,"esophag+normal",False,False))
        m6=NORM_LOWER.search(s)
        if m6 and not HERN.search(s):
            hits.append(("6b_lower_esoph_egj_normal",s,m6.group(0),False,False))
    return hits

rows=[]
for v,sp,st,g,pt,f,im in d[["volume","split","st_hiatal_hernia","grp","patient","Findings_EN","Impressions_EN"]].itertuples(index=False):
    for sec,t in (("findings",f),("impression",im)):
        for k,s,mt,ng,un in case_hits(t):
            rows.append(dict(case_id=v,split=sp,status=st,grp=g,patient=pt,category=k,section=sec,negated=int(ng),uncertain=int(un),matched_text=mt,matched_sentence=s))
H=pd.DataFrame(rows)
H=H[~((H.category=='4b_esophagectomy_pullup_conduit')&H.matched_text.str.contains('gastric tube',case=False)&H.matched_sentence.str.contains('in the stomach',case=False))]
# cat 6 must not be counted where the same case has a non-negated esophageal abnormality in the same sentence
ab=H[(H.negated==0)&H.category.str.match(r"3|5a|2_")][["case_id","matched_sentence"]].drop_duplicates()
k6=H.category.str.startswith("6")
H6=H[k6].merge(ab.assign(_bad=1),on=["case_id","matched_sentence"],how="left")
H=pd.concat([H[~k6],H6[H6._bad.isna()].drop(columns="_bad")],ignore_index=True)
H.to_pickle(OUT+"/work/work_a_hits_all.pkl")
print(H.groupby(["category","grp","negated"]).case_id.nunique().unstack([1,2]).fillna(0).astype(int))
