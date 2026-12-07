p="/mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/head/exp_cpu.py";t=open(p).read()
t=t.replace("    for C in (0.01,):\n","    for C in [float(c) for c in __import__(\"os\").environ.get(\"CS\",\"0.01\").split(\",\")]:\n")
t=t.replace("np.save(H/\"scores/B_units.npy\"","np.save(H/f\"scores/B_units_C{C}.npy\"").replace("res.to_csv(H/\"unit_auc.csv\")","res.to_csv(H/f\"unit_auc_C{C}.csv\")")
open(p,"w").write(t)
