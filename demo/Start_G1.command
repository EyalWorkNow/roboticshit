#!/bin/zsh
set -eu
cd "${0:A:h:h}"
if curl -fsS --max-time 1 http://127.0.0.1:8765/ | grep -q 'USK / G1 live learning lab'; then
    open http://127.0.0.1:8765/
else
    export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
    exec python3.11 -B tools/live_press_server.py --open
fi
