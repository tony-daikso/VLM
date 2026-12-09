"""診斷用：包裝 train_mae.py，N 秒後把本 rank 所有 Python 執行緒的堆疊寫到 $STACK_DIR/stack_rank{r}.txt。"""
import faulthandler, os, runpy, sys
d = os.environ["STACK_DIR"]; os.makedirs(d, exist_ok=True)
f = open(f"{d}/stack_rank{os.environ.get('RANK','0')}.txt", "w")
faulthandler.dump_traceback_later(int(os.environ.get("STACK_AFTER", "70")), repeat=False, file=f)
sys.argv = [os.path.join(os.path.dirname(__file__), "train_mae.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
