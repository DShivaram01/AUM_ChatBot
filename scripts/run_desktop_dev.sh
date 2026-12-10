#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT/desktop/client"

SANDBOX_HELPER=node_modules/electron/dist/chrome-sandbox
userns_restricted() {
  [ "$(sysctl -n kernel.apparmor_restrict_unprivileged_userns 2>/dev/null || echo 0)" = 1 ] ||
    [ "$(sysctl -n kernel.unprivileged_userns_clone 2>/dev/null || echo 1)" = 0 ]
}
helper_configured() {
  [ -u "$SANDBOX_HELPER" ] && [ "$(stat -c %u "$SANDBOX_HELPER")" = 0 ]
}

ELECTRON_ARGS=()
# Ubuntu 24.04+ blocks Chromium's namespace sandbox, and only an admin can set up chrome-sandbox instead.
if userns_restricted && ! helper_configured; then
  echo "Note: starting Electron with --no-sandbox; this OS blocks Chromium's sandbox for non-admin users (see README)." >&2
  ELECTRON_ARGS+=(--no-sandbox)
fi
exec conda run --no-capture-output --name aum_chatbot npm start -- "${ELECTRON_ARGS[@]}"
