p="src/j_a_rules.py"; s=open(p).read()
s=s.replace(r"""r"\b(stomach|gastric|fundus|corpus|esophagogastric junction|gastroesophageal junction|egj)\b[""", r"""r"\b(stomach|gastric|fundus|gastric corpus|stomach corpus|esophagogastric junction|gastroesophageal junction|cardio-?esophageal junction|egj)\b[""")
s=s.replace(r"""ES+r"[^.;]{0,50}(dilat|ectas""", r"""ES+r"[^.;]{0,50}\b(dilat|ectas""")
s=s.replace(r"""r"(dilat\w*|ectas\w*|ectatic""", r"""r"\b(dilat\w*|ectas\w*|ectatic""")
i0=s.index(' "3b_distal_esoph_wall_thick":'); i1=s.index(' "3c_achalasia"')
new_3b=r''' "3b_distal_esoph_wall_thick":[r"(\b(distal|lower (end|part|third|segment|portion)|mid-distal)\b[^.;]{0,25}\b(o)?esophag\w*|\besophagogastric\b|\bgastroesophageal\b|\bcardio-?esophageal\b|\bcardia\b)[^.;]{0,60}(wall thick|thicken|mural)",
     r"(wall thick\w*|thickening)[^.;]{0,60}(distal (part of the |end of the )?(o)?esophag|lower (end|part|third) of the (o)?esophag|esophagogastric|gastroesophageal|\bcardia\b)"],
'''
s=s[:i0]+new_3b+s[i1:]
i0=s.index("        # 6 esophagus evaluated normal"); i1=s.index("    return hits")
new6='''        # 6 esophagus evaluated normal
        if re.search(ES,s,re.I) and NORMAL.search(s) and not HERN.search(s):
            hits.append(("6_esoph_normal",s,"esophag+normal",False,False))
        m6=NORM_LOWER.search(s)
        if m6 and not HERN.search(s):
            hits.append(("6b_lower_esoph_egj_normal",s,m6.group(0),False,False))
'''
s=s[:i0]+new6+s[i1:]
NL=r'''NORM_LOWER=re.compile(r"(esophagogastric junction|gastroesophageal junction|lower end of the (o)?esophagus|distal (part of the )?(o)?esophagus|esophageal hiatus|\bhiatus)[^.;]{0,40}(normal|natural|unremarkable)|(normal|natural)[^.;]{0,30}(esophagogastric junction|gastroesophageal junction|distal (part of the )?(o)?esophagus|esophageal hiatus)|\bno [^.;]{0,40}patholog[^.;]{0,40}(distal (part of the )?(o)?esophagus|esophagogastric junction)",re.I)
'''
s=s.replace("CAT={k:(",NL+"CAT={k:(",1)
s=s.replace("H=pd.DataFrame(rows)\n","H=pd.DataFrame(rows)\nH=H[~((H.category=='4b_esophagectomy_pullup_conduit')&H.matched_text.str.contains('gastric tube',case=False)&H.matched_sentence.str.contains('in the stomach',case=False))]\n",1)
s=s.replace('H.to_pickle(OUT+"/work_a_hits_all.pkl")','H.to_pickle(OUT+"/work/work_a_hits_all.pkl")')
open(p,"w").write(s)
