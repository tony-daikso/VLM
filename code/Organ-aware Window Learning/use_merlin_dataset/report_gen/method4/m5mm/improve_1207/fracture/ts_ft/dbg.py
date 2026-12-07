import sys; sys.path.insert(0,"/mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/ts_ft")
from tsft_common import *
tr,va=get_split(0); print(tr.y_cs.isna().sum(), tr.y_cs.unique()[:5])
x=torch.from_numpy(read_case(tr.study_id.iloc[0],True))[None,None].cuda(); print("x",x.isnan().any().item(),x.min().item(),x.max().item())
m=TSCls().cuda().eval()
with torch.no_grad():
    print("fp32",m(x).item())
    with torch.autocast("cuda",torch.bfloat16): print("bf16",m(x).item())
    sk=m.encoder(x); print([ (s.isnan().any().item(), s.abs().max().item()) for s in sk])
