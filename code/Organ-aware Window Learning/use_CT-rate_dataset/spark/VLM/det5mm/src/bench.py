import os, sys, time
sys.path.insert(0, os.path.expanduser("~/Desktop/Tony/VLM/det5mm/src"))
os.environ["NE_TASK"] = os.path.expanduser("~/Desktop/Tony/VLM/det5mm/ts913/Dataset913_lung_nodules/nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring__nnUNetPlans__3d_fullres")
import torch, ne_stage2_copy as NE
enc = NE.Enc(0.5); net = enc.net
x = torch.randn(4, 1, 128, 192, 192, device="cuda")
def run(bs, n=6, cl=False):
    m = net
    xi = x[:bs].contiguous(memory_format=torch.channels_last_3d) if cl else x[:bs]
    with torch.inference_mode(), torch.autocast("cuda", enabled=True):
        for _ in range(2): m(xi)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(n): m(xi)
        torch.cuda.synchronize()
    return (time.time() - t) / n / bs
print("default bs1", run(1)); print("default bs2", run(2)); print("bs4", run(4))
torch.backends.cudnn.benchmark = True
print("bench bs1", run(1)); print("bench bs2", run(2))
net.to(memory_format=torch.channels_last_3d)
print("bench+CL bs1", run(1, cl=True)); print("bench+CL bs2", run(2, cl=True))
print("cudnn", torch.backends.cudnn.version(), "bf16?", torch.cuda.is_bf16_supported())
