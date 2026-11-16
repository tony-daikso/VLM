"""Receive the IGX's kernel log over UDP (netconsole) on the Spark and append it to a file.

netconsole sends printk output straight from the kernel's network driver, so the IGX's last kernel
messages still arrive here when its NVMe (which holds the root filesystem and /var/log) has dropped out.

  nohup python3 netconsole_receiver.py > /dev/null 2>&1 &     # on the Spark; also started @reboot
"""
import datetime
import os
import socket

PORT = 6666
OUT = os.path.expanduser("~/igx_logs/netconsole.log")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", PORT))
with open(OUT, "a", buffering=1) as f:
    f.write(f"# receiver started {datetime.datetime.now().isoformat(timespec='seconds')}\n")
    while True:
        data, addr = sock.recvfrom(65535)
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for line in data.decode(errors="replace").splitlines():
            f.write(f"{now} {addr[0]} {line}\n")
