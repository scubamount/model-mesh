#!/bin/sh
# Run Model Mesh all the time on macOS: two launchd agents of the current user, one
# for the server and one for the discovery pass.
#
# Run it again after an update. It finds the agents that it made before and keeps
# their names and their folder. Other names would start a second server on the same
# port and leave the results behind.
#
# Variables, all optional:
#   MESH_LABEL_PREFIX         start of the agents' names (local)
#   MESH_HOME                 folder for settings, key, results and logs (~/.model-mesh)
#   MESH_ENGINE               python, or native for the Blood server in native/ (python).
#                             native needs the blood compiler, but no Python.
#   MESH_HOST, MESH_PORT      address for a new config.yaml (127.0.0.1, 8002)
#   MESH_PYTHON               Python for the virtual environment (first 3.12 or newer)
#   MESH_DISCOVER_INTERVAL_S  seconds between two passes (21600). Keep it well below
#                             19 hours, or evidence gets too old between them.
set -eu

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PLIST_DIR="$HOME/Library/LaunchAgents"

# Agents that are there already keep their names and their folder.
EXISTING_PLIST=""
for p in "$PLIST_DIR"/*.model-mesh.plist; do
  [ -e "$p" ] || continue
  EXISTING_PLIST="$p"
  break
done

ADOPTED_PREFIX=""
ADOPTED_HOME=""
ADOPTED_ENGINE=""
if [ -n "$EXISTING_PLIST" ]; then
  b="$(basename "$EXISTING_PLIST" .model-mesh.plist)"
  ADOPTED_PREFIX="$b"
  # The log is in that folder, so its path names it.
  logline="$(/usr/libexec/PlistBuddy -c 'Print :StandardOutPath' "$EXISTING_PLIST" 2>/dev/null || true)"
  [ -n "$logline" ] && ADOPTED_HOME="$(dirname "$logline")"
  # An update must not put the Python server back in the place of a native one.
  case "$(/usr/libexec/PlistBuddy -c 'Print :ProgramArguments:0' "$EXISTING_PLIST" 2>/dev/null || true)" in
    */native/build/model-mesh) ADOPTED_ENGINE=native ;;
  esac
fi

MESH_LABEL_PREFIX="${MESH_LABEL_PREFIX:-${ADOPTED_PREFIX:-local}}"
MESH_HOME="${MESH_HOME:-${ADOPTED_HOME:-$HOME/.model-mesh}}"
MESH_ENGINE="${MESH_ENGINE:-${ADOPTED_ENGINE:-python}}"
MESH_HOST="${MESH_HOST:-127.0.0.1}"
MESH_PORT="${MESH_PORT:-8002}"
MESH_DISCOVER_INTERVAL_S="${MESH_DISCOVER_INTERVAL_S:-21600}"

LABEL_DAEMON="$MESH_LABEL_PREFIX.model-mesh"
LABEL_DISCOVER="$MESH_LABEL_PREFIX.model-mesh-discover"

case "$MESH_ENGINE" in
  python) SERVER="$REPO_DIR/.venv/bin/model-mesh" ;;
  native) SERVER="$REPO_DIR/native/build/model-mesh" ;;
  *) echo "MESH_ENGINE is python or native, not $MESH_ENGINE" >&2; exit 1 ;;
esac

if [ -n "$EXISTING_PLIST" ]; then
  echo "adopting existing install: $LABEL_DAEMON (state: $MESH_HOME)"
else
  echo "fresh install: $LABEL_DAEMON (state: $MESH_HOME)"
fi

mkdir -p "$MESH_HOME" "$PLIST_DIR"

if [ "$MESH_ENGINE" = native ]; then
  command -v blood >/dev/null 2>&1 || { echo "MESH_ENGINE=native needs the blood compiler on the PATH" >&2; exit 1; }
  mkdir -p "$REPO_DIR/native/build"
  # Build beside the old file: macOS stops a server whose own file changes.
  (cd "$REPO_DIR/native" && blood build mesh.main -o build/model-mesh.new)
else
  # A virtual environment, with the first Python that is new enough.
  if [ ! -x "$REPO_DIR/.venv/bin/python" ]; then
    BOOTSTRAP_PY="${MESH_PYTHON:-}"
    if [ -z "$BOOTSTRAP_PY" ]; then
      for c in python3.15 python3.14 python3.13 python3.12 python3; do
        if command -v "$c" >/dev/null 2>&1; then BOOTSTRAP_PY="$(command -v "$c")"; break; fi
      done
    fi
    [ -n "$BOOTSTRAP_PY" ] || { echo "no python3.12+ found; set MESH_PYTHON" >&2; exit 1; }
    "$BOOTSTRAP_PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3,12) else 1)' || {
      echo "$BOOTSTRAP_PY is older than 3.12; set MESH_PYTHON" >&2; exit 1; }
    echo "making a virtual environment with $BOOTSTRAP_PY"
    env -u PYTHONPATH "$BOOTSTRAP_PY" -m venv "$REPO_DIR/.venv"
  fi
  # Each time, since the code may be newer than the environment.
  "$REPO_DIR/.venv/bin/pip" -q install -e "$REPO_DIR"
fi

# The address is in the settings and nowhere else. An existing file stays as it is.
if [ ! -f "$MESH_HOME/config.yaml" ]; then
  printf 'listen:\n  host: %s\n  port: %s\n' "$MESH_HOST" "$MESH_PORT" > "$MESH_HOME/config.yaml"
  echo "wrote $MESH_HOME/config.yaml (listen $MESH_HOST:$MESH_PORT)"
else
  echo "keeping existing $MESH_HOME/config.yaml: edit it to change the address"
fi

# The pass has to call the address that the server really uses.
if [ "$MESH_ENGINE" = native ]; then
  EFFECTIVE="$(MESH_HOME="$MESH_HOME" "$SERVER.new" --address)"
  mv -f "$SERVER.new" "$SERVER"
else
  EFFECTIVE="$(MESH_HOME="$MESH_HOME" "$SERVER" --address)"
fi

# In XML, & and < in the name of a folder need another form.
xml() { printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g'; }
XML_REPO="$(xml "$REPO_DIR")"
XML_HOME="$(xml "$MESH_HOME")"
XML_SERVER="$(xml "$SERVER")"

# The server
cat > "$PLIST_DIR/$LABEL_DAEMON.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL_DAEMON</string>
  <key>ProgramArguments</key><array>
    <string>$XML_SERVER</string>
  </array>
  <key>EnvironmentVariables</key><dict>
    <key>MESH_HOME</key><string>$XML_HOME</string>
  </dict>
  <key>WorkingDirectory</key><string>$XML_REPO</string>
  <key>KeepAlive</key><true/>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$XML_HOME/mesh.log</string>
  <key>StandardErrorPath</key><string>$XML_HOME/mesh.log</string>
</dict></plist>
EOF

# The pass. StartInterval and not a time of day: launchd skips a time of day while the
# computer sleeps, but makes up for an interval when it wakes. At login the server may
# not listen yet, so curl tries for a minute.
cat > "$PLIST_DIR/$LABEL_DISCOVER.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL_DISCOVER</string>
  <key>ProgramArguments</key><array>
    <string>/usr/bin/curl</string>
    <string>-s</string><string>-m</string><string>1800</string>
    <string>--retry</string><string>6</string>
    <string>--retry-delay</string><string>10</string>
    <string>--retry-connrefused</string>
    <string>-X</string><string>POST</string>
    <string>http://$EFFECTIVE/mesh/probe</string>
  </array>
  <key>StartInterval</key><integer>$MESH_DISCOVER_INTERVAL_S</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$XML_HOME/discover.log</string>
  <key>StandardErrorPath</key><string>$XML_HOME/discover.log</string>
</dict></plist>
EOF

# The key is not written here. The server reads it from the environment or from .env.
launchctl unload "$PLIST_DIR/$LABEL_DAEMON.plist" 2>/dev/null || true
launchctl load "$PLIST_DIR/$LABEL_DAEMON.plist"
launchctl unload "$PLIST_DIR/$LABEL_DISCOVER.plist" 2>/dev/null || true
launchctl load "$PLIST_DIR/$LABEL_DISCOVER.plist"

echo "model-mesh ($MESH_ENGINE) loaded on $EFFECTIVE (labels: $LABEL_DAEMON, $LABEL_DISCOVER)"
echo "discovery runs every $((MESH_DISCOVER_INTERVAL_S / 3600))h"
echo "Verify: curl -s http://$EFFECTIVE/health"
