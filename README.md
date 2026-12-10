# AUM Academic Assistant

Reproducible local deployment of the AUM Academic Assistant prototype: COS research and Housing policy answers through FastAPI, Gradio, and Electron. Open-ended mode uses local Mistral pretrained knowledge and is explicitly disclosed.

## Fresh-clone commands

Only Conda/Miniforge is required on the machine beforehand -- Node/npm for
the desktop client are installed into the `aum_chatbot` conda env itself
(see environment.yml), so no system-wide/admin install is needed for them.

1. git clone https://github.com/DShivaram01/AUM_ChatBot.git
2. cd AUM_ChatBot
3. bash scripts/setup_lab.sh
4. Hugging Face login (one-time, no admin rights needed): create a free
   account at https://huggingface.co, accept the license at
   https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3 to request
   access, create a read token at https://huggingface.co/settings/tokens,
   then run `conda run --name aum_chatbot hf auth login` (or, on older
   huggingface_hub versions, `huggingface-cli login`) and paste the token.
   The LLM is a gated model and downloads will fail with a 401 until this
   is done.
5. bash scripts/verify_install.sh
6. bash scripts/run_api.sh
7. In another terminal: bash scripts/run_desktop_dev.sh

The API runs at http://127.0.0.1:8000. First launch downloads Hugging Face models and creates local ignored retrieval indexes.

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

Optional flash-attn can be installed manually with the active lab version: python -m pip install --no-build-isolation flash-attn==2.8.3.post1. The copied source now falls back to PyTorch SDPA when it is unavailable.

Review data provenance and redistribution rights before public release. See docs/project_guides/source_provenance_and_versioning.md.

## New here, or new to LLMs/RAG?

Start with `docs/project_guides/student_guide_rag_llm_quiz_and_summarizer.md` --
a from-scratch explanation of what an LLM and RAG are, how this app's
quiz and document-summarizer features work and why they were built the
way they were, and the context-window benchmark that backs the current
token limits. Assumes zero prior AI/ML background.
