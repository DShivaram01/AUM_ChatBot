#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT/desktop/client"
exec conda run --no-capture-output --name aum_chatbot npm start
