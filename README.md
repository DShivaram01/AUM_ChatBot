# AUM Academic Assistant

Reproducible local deployment of the AUM Academic Assistant prototype: COS research and Housing policy answers through FastAPI, Gradio, and Electron. Open-ended mode uses local Mistral pretrained knowledge and is explicitly disclosed.

## Fresh-clone commands

Only Conda/Miniforge is required on the machine beforehand -- Node/npm for
the desktop client are installed into the `aum_chatbot` conda env itself
(see environment.yml), so no system-wide/admin install is needed for them.

1. git clone -c advice.detachedHead=false --branch lab-v1 https://github.com/DShivaram01/AUM_ChatBot.git
2. cd AUM_ChatBot
3. git describe --tags
4. bash scripts/setup_lab.sh
5. bash scripts/verify_install.sh
6. bash scripts/install_launcher.sh

Step 5 adds an "AUM Chatbot" icon to the dock and the applications menu (no
sudo). Clicking it starts the API server in the background if it isn't
already running, waits for it, and opens the desktop app; the server keeps
running after the window closes, so the next launch is instant. Server output
goes to `logs/api_server.log`. Re-run step 5 if you move or re-clone the
folder, since the icon points at this folder's path.

To run the pieces by hand instead: `bash scripts/run_api.sh`, then in another
terminal `bash scripts/run_desktop_dev.sh`.

The API runs at http://127.0.0.1:8000. First launch downloads Hugging Face models and creates local ignored retrieval indexes.

### Feedback Google Sheet

Thumbs-up/down feedback is always logged locally, and is also sent to the
project's Google Sheet. The sheet's webhook URL is in
`scripts/lab_feedback.env`, which `run_api.sh` (and so the dock launcher)
reads on startup; tests and other direct Python runs don't read it.

That URL is committed on purpose for the pilot, which makes it public:
anyone who reads this repo can post rows to the sheet. Planned replacement:
an admin-installed relay that keeps the URL in a root-only file. Until then,
to revoke a leaked URL, archive the deployment (Apps Script > Deploy > Manage
deployments) and commit the new URL.

To override it on one machine, or turn it off with an empty value, put
`GOOGLE_SHEETS_WEBHOOK_URL=...` in `~/.config/aum-chatbot/env`; that file
is read after `lab_feedback.env`. Restart the server after changing either.

No Hugging Face login is needed for the default models; they are public.
If you switch `LLM_ID` in config.py to a gated model, `verify_install.sh`
stops and prints the login steps (`conda run --name aum_chatbot hf auth login`).

### Electron sandbox on Ubuntu 24.04+

Ubuntu 24.04 and later block the user namespaces that Chromium's sandbox
uses, and the fallback (`chrome-sandbox` owned by root with mode 4755)
needs sudo. Without it Electron aborts with "The SUID sandbox helper
binary was found, but is not configured correctly". `run_desktop_dev.sh`
detects this and starts Electron with `--no-sandbox` instead. The app only
loads its local `index.html` and shows model output as plain text, so the
exposure is small. If you have admin rights and want the sandbox on:

    sudo chown root:root desktop/client/node_modules/electron/dist/chrome-sandbox
    sudo chmod 4755 desktop/client/node_modules/electron/dist/chrome-sandbox

## Layout

- server, pipeline, models: Python application
- desktop/client: Electron source
- data: versioned input data
- scripts: lab setup, verification, and launch commands
- docs: architecture, guides, decisions, and frozen baseline manifest
- archive: legacy material, not the active build

## Packaging

Build Electron with: cd desktop/client && conda run --no-capture-output -n aum_chatbot npm run dist

(Node/npm come from the `aum_chatbot` conda env, not the system; alternatively run `conda activate aum_chatbot` first and then plain `npm run dist`.)

On Ubuntu 24.04+ the built AppImage hits the same sandbox restriction; start it with `--no-sandbox` (see above).

Optional flash-attn can be installed manually with the active lab version: python -m pip install --no-build-isolation flash-attn==2.8.3.post1. The copied source now falls back to PyTorch SDPA when it is unavailable.

Review data provenance and redistribution rights before public release. See docs/project_guides/source_provenance_and_versioning.md.

## New here, or new to LLMs/RAG?

Start with `docs/project_guides/student_guide_rag_llm_quiz_and_summarizer.md` --
a from-scratch explanation of what an LLM and RAG are, how this app's
quiz and document-summarizer features work and why they were built the
way they were, and the context-window benchmark that backs the current
token limits. Assumes zero prior AI/ML background.
