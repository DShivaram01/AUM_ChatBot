import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from huggingface_hub import get_hf_file_metadata, hf_hub_url
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

try:
    get_hf_file_metadata(hf_hub_url(config.LLM_ID, "config.json"))
except (GatedRepoError, RepositoryNotFoundError) as exc:
    print(
        f"Cannot access {config.LLM_ID} ({type(exc).__name__}). This model needs a\n"
        "Hugging Face login (no admin/sudo needed):\n"
        "  1. Create a free account at https://huggingface.co\n"
        f"  2. Accept the model's terms at https://huggingface.co/{config.LLM_ID}\n"
        "  3. Create a read token at https://huggingface.co/settings/tokens\n"
        "  4. Run: conda run --name aum_chatbot hf auth login   (older versions: huggingface-cli login)\n"
        "Then re-run scripts/verify_install.sh.",
        file=sys.stderr,
    )
    sys.exit(1)
except Exception as exc:
    print(
        f"Warning: could not reach Hugging Face to check {config.LLM_ID} ({type(exc).__name__}: {exc}).\n"
        "That's fine if the model is already in your local cache; otherwise check your network.",
        file=sys.stderr,
    )
else:
    print(f"LLM reachable on Hugging Face: {config.LLM_ID}")
