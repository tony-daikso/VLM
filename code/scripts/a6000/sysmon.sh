#!/bin/bash
# Lightweight system monitor for diagnosing freezes on the IGX.
# Every INTERVAL seconds, appends one line with GPU / SoC temperatures, power, clocks, memory and load,
# and fsyncs the file right away, so the last state before a hard freeze survives on disk.
#
#   nohup ./sysmon.sh > /dev/null 2>&1 &      # started at boot from the user's crontab (@reboot)
#   tail -n 20 ~/Desktop/Tony/logs/sysmon/sysmon-$(date +%F).log
INTERVAL=${INTERVAL:-30}
REMOTE_LOG_HOST=192.168.0.95   # Spark, runs netconsole_receiver.py -> ~/igx_logs/netconsole.log
REMOTE_LOG_PORT=6666
DIR=/home/advantech/Desktop/Tony/logs/sysmon
KEEP_DAYS=14
mkdir -p $DIR

# SoC thermal zone names (cpu, gpu, soc0, tj, ...) in a fixed order
ZONES=$(for z in /sys/class/thermal/thermal_zone*; do echo "$(cat $z/type 2>/dev/null)=$z"; done | sort)

while true; do
    f=$DIR/sysmon-$(date +%F).log
    [ -s $f ] || echo "# time | dGPU: temp C, power W, util %, mem MiB, sm MHz, throttle | SoC temps C | NVMe temps C (warn 76 / crit 84) | mem avail MiB, swap used MiB | load1 | top procs" > $f

    gpu=$(nvidia-smi --query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used,clocks.sm,clocks_throttle_reasons.active \
          --format=csv,noheader,nounits 2>&1 | head -1 | tr -d ' ')
    soc=$(for kv in $ZONES; do n=${kv%%=*}; t=$(cat ${kv#*=}/temp 2>/dev/null); [ -n "$t" ] && printf "%s=%d " $n $((t / 1000)); done)
    # NVMe (Micron 7450) sensors: composite / s2 / s3 / s4 -- the drive was found idling at 75/97/82 C
    nvme=$(for t in /sys/class/nvme/nvme0/hwmon*/temp*_input; do printf "%d," $(( $(cat $t) / 1000 )); done 2>/dev/null)
    mem=$(awk '/MemAvailable/{a=$2} /SwapTotal/{t=$2} /SwapFree/{f=$2} END{printf "%d,%d", a/1024, (t-f)/1024}' /proc/meminfo)
    load=$(cut -d' ' -f1 /proc/loadavg)
    top=$(ps -eo pcpu,comm --sort=-pcpu --no-headers | head -3 | awk '{printf "%s:%s ", $2, $1}')

    line="$(date +%T) | $gpu | $soc| nvme=${nvme%,} | $mem | $load | $top"
    echo "$line" >> $f
    sync $f   # flush to disk now, so it is not lost if the machine freezes
    # Also send a copy to the Spark's netconsole receiver. bash's /dev/udp needs no binary from disk,
    # so this keeps working after the NVMe (root filesystem) has dropped out.
    echo "[sysmon] $line" > /dev/udp/$REMOTE_LOG_HOST/$REMOTE_LOG_PORT 2>/dev/null

    find $DIR -name 'sysmon-*.log' -mtime +$KEEP_DAYS -delete
    sleep $INTERVAL
done
