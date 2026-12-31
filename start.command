#!/bin/bash
# Double-click to start the glasses try-on. Close the window to stop it.
cd "$(dirname "$0")" || exit 1
(sleep 1; open "http://localhost:5180") &
exec python3 -m http.server 5180 --bind 127.0.0.1
