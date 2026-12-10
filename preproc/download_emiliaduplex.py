"""Download selected gated EmiliaDuplex parquet shards to an explicit local directory."""
import argparse
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO = "AmphionLive/EmiliaDuplex"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local-dir", "--local_dir", required=True, type=Path)
    p.add_argument("--config", choices=["default", "validation", "filtered_out"], default="default")
    p.add_argument("--split", choices=["qa", "delegation", "tool_use"], default="qa")
    p.add_argument("--revision", default="main")
    p.add_argument("--max-shards", type=int, default=1, help="0 downloads all matching shards")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.max_shards < 0:
        p.error("--max-shards must be nonnegative")
    api = HfApi()
    revision = api.dataset_info(REPO, revision=a.revision, token=True).sha
    prefix = ("data" if a.config == "default" else a.config) + "/" + a.split + "/"
    paths = sorted(x for x in api.list_repo_files(REPO, repo_type="dataset", revision=revision, token=True)
                   if x.startswith(prefix) and x.endswith(".parquet"))
    if not paths:
        raise SystemExit("No matching shards: " + prefix)
    selected = paths[:a.max_shards] if a.max_shards else paths
    print(f"Revision: {revision}; selected {len(selected)}/{len(paths)} shards; local_dir={a.local_dir}")
    for path in selected:
        print(path, flush=True)
        if not a.dry_run:
            hf_hub_download(REPO, filename=path, repo_type="dataset", revision=revision,
                            local_dir=a.local_dir, token=True)
    if not a.dry_run:
        a.local_dir.mkdir(parents=True, exist_ok=True)
        (a.local_dir / "emiliaduplex_revision.txt").write_text(revision + "\n")

if __name__ == "__main__":
    main()
