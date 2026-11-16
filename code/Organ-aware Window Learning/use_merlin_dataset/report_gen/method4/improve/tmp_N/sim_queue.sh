# simulate the runner's pick order (same loop as gpu_queue.sh / eval_queue.sh, read-only)
F=/home/advantech/Desktop/Tony/VLM/OWL/report_gen/m4/improve
echo "-- gpu pick order (pending, in order):"
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  name=${line%%|*}
  [ -e "$F/state/$name.ok" ] || [ -e "$F/state/$name.failed" ] && continue
  st=pending; [ -e "$F/state/$name.running" ] && st=RUNNING
  echo "   $name  [$st]"
done < "$F/jobs.txt"
echo "-- eval order (not evaluated yet):"
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  IFS='|' read -r name gen dep <<< "$line"
  [ -e "$F/state/eval_$name.ok" ] || [ -e "$F/state/eval_$name.failed" ] && continue
  echo "   $name  (waits for $dep$( [ -e "$F/state/$dep.ok" ] && echo ': ok'))"
done < "$F/evals.txt"
tail -c 1 "$F/jobs.txt" | xxd | head -1; tail -c 1 "$F/evals.txt" | xxd | head -1
