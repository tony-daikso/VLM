cd ~/Desktop/Tony/VLM/ctrate_owl18/owl_probe; PY=../venv_xgb/bin/python; T=$(date +%s)
$PY owl_probe.py stack --tag debug --debug --name stack_radar5_owlbest > debug/logs/stack_radar5_owlbest.log 2>&1 || echo FAIL1
echo "stack1 $(( $(date +%s)-T ))s"
$PY owl_probe.py stack --tag debug --debug --name stack_radarlin_owlbest --bases radar:lin_gate owl:best > debug/logs/stack_radarlin_owlbest.log 2>&1 || echo FAIL2
$PY owl_probe.py report --tag debug --debug > debug/logs/report.log 2>&1 || echo FAIL3
echo "TAIL_DONE $(( $(date +%s)-T ))s"
