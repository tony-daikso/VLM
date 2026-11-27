#!/bin/bash
# mux-only ssh to nano5b: uses the existing ControlMaster socket; if the mux refuses, the fallback "direct" connection goes to
# 127.0.0.1:9 (refused) so nano5 authentication is never attempted.
exec ssh -o ControlPath=$HOME/.ssh/cm-u3254574@nano5.nchc.org.tw:22 -o ControlMaster=no -o BatchMode=yes \
  -o HostName=127.0.0.1 -o Port=9 -o ConnectTimeout=5 "$@"
