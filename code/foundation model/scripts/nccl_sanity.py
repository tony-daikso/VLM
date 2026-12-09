"""跨節點 NCCL 健全性測試：all_reduce 32MB x N 次，印出平均耗時與等效 busbw。"""
import os, sys, time, datetime, torch, torch.distributed as dist
lr = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(lr)
dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=150), device_id=torch.device("cuda", lr))
r, w = dist.get_rank(), dist.get_world_size()
x = torch.ones(8_011_264, device="cuda")  # 同 DDP 實際 bucket 大小
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 300):
    if i == 20: torch.cuda.synchronize(); t = time.time()
    dist.all_reduce(x); x.div_(w)
    if r == 0 and i in (0, 20, 100): print("iter", i, flush=True)
torch.cuda.synchronize(); n = (int(sys.argv[1]) if len(sys.argv) > 1 else 300) - 20; dt = (time.time() - t) / n
if r == 0: print(f"SANITY_OK world={w} allreduce {x.numel()*4/1e6:.0f}MB avg {dt*1000:.2f} ms busbw {2*(w-1)/w*x.numel()*4/dt/1e9:.1f} GB/s", flush=True)
dist.barrier(device_ids=[lr]); dist.destroy_process_group()
