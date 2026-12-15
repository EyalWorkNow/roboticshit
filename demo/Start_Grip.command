#!/bin/zsh
set -eu
cd "${0:A:h:h}"
if curl -fsS --max-time 1 http://127.0.0.1:8766/ | grep -q 'USK / Grip lab'; then
    open http://127.0.0.1:8766/
else
    export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
    exec python3.11 -B tools/live_grip_server.py --open
fi
