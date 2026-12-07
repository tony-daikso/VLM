import sys, json, numpy as np, pandas as pd
sys.path.insert(0,"/mnt/home/tony.tu/Tony/merlin_m4/oof5_split/code")
import importlib.util
src=open("/mnt/home/tony.tu/Tony/merlin_m4/oof5_split/code/s5b_cs.py").read()
src=src.replace("lab = pd.read_csv(OUT / \"labels/labels_cs_fracture_trval.csv\")","lab = pd.read_csv(\"/mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/strict_label/labels_cs_strict_trval.csv\")")
src=src.replace("(\"cs_fracture\", \"y_cs\", \"fracture\")","(\"cs_strict\", \"y_cs_strict\", \"fracture\")")
src=src.replace("OUT / \"check_cs_fracture.csv\"","SO / \"check_cs_strict.csv\"").replace("OUT / \"scores_cs_fracture_trval.csv\"","SO / \"scores_cs_strict_trval.csv\"")
src=src.replace("OUT = M5 / \"oof5_split\"","OUT = M5 / \"oof5_split\"; SO = M5 / \"fracture_improve/strict_label\"")
src=src.rstrip()
assert src.endswith("main()"); src=src[:-6]+"main()"
exec(compile(src,"s5b_cs_strict","exec"))
