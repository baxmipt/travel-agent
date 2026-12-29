import argparse
import subprocess
import sys

from huggingface_hub import snapshot_download

from travel_agent.agent.mcp_clients import ROOT
from travel_agent.rag.embeddings import E5_MODEL, E5_REVISION


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    cache = ROOT / ".runtime/hf/hub"
    cache.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        E5_MODEL, revision=E5_REVISION, cache_dir=str(cache),
        allow_patterns=["*.json", "*.txt", "*.safetensors", "sentencepiece.bpe.model", "1_Pooling/*"],
    )
    subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "homework/rag-mcp/ingest.py"),
                    *(["--reset"] if args.reset else [])], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
