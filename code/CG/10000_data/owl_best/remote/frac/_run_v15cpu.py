import sys
exec(open("/home/advantech/Desktop/Tony/VLM/OWL/cg10k_best/frac/_run_v15_oof_0.log.py").read().split("import vert15_probe")[0])
import vert15_probe as _S
sys.argv = ["vert15_probe.py", "--stage", "oof", "--out", "/home/advantech/Desktop/Tony/VLM/OWL/cg10k_best/frac/v15cpu", "--cfgs", "add", "--lr", "0.001", "--wd", "0.0001", "--seeds", "0", "--device", "cpu", "--threads", "4"]
_S.main()
