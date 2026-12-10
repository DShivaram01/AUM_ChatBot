#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export AUM_CHATBOT_HOME="$ROOT"
test -f "$ROOT/data/cos_data.jsonl"
test -f "$ROOT/data/AUM-Housing-Community-Standards.pdf"
conda run --no-capture-output --name aum_chatbot python -m py_compile "$ROOT/config.py" "$ROOT/main.py" "$ROOT/server/api_server.py"
conda run --no-capture-output --name aum_chatbot python -c "import torch,faiss,fastapi,gradio,pdfplumber,rank_bm25,sentence_transformers,transformers; print('dependencies import successfully'); print('CUDA available:',torch.cuda.is_available())"
(cd "$ROOT/desktop/client" && conda run --no-capture-output --name aum_chatbot bash -c 'node --check renderer.js && node --check main.js && node --check preload.js')

if ! conda run --no-capture-output --name aum_chatbot hf auth whoami >/dev/null 2>&1 \
   && ! conda run --no-capture-output --name aum_chatbot huggingface-cli whoami >/dev/null 2>&1; then
  cat >&2 <<'EOF'
Not logged in to Hugging Face. The LLM (mistralai/Mistral-7B-Instruct-v0.3)
is a gated model and scripts/run_api.sh will fail to download it without this.
No admin/sudo access is needed for any of these steps:

1. Create a free account at https://huggingface.co
2. Open https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3 and accept
   the license to request access (usually granted instantly).
3. Create a read-access token at https://huggingface.co/settings/tokens
4. Run: conda run --name aum_chatbot hf auth login
   (or, on older huggingface_hub versions: huggingface-cli login)
   and paste the token when prompted.

Then re-run scripts/verify_install.sh.
EOF
  exit 1
fi
echo "Hugging Face login OK."
