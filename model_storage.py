from __future__ import annotations

import os
from pathlib import Path


def resolve_model_file(
    local_env: str,
    repo_env: str,
    filename_env: str,
    default_path: str | Path | None = None,
) -> Path | None:
    local_value = os.getenv(local_env)
    if local_value:
        path = Path(local_value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{local_env} tidak menunjuk file: {path}")
        return path

    repo_id = os.getenv(repo_env)
    if repo_id:
        filename = os.getenv(filename_env)
        if not filename:
            raise ValueError(f"{filename_env} wajib diatur bersama {repo_env}.")
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="model",
            token=os.getenv("HF_TOKEN") or None,
        )
        return Path(downloaded)

    if default_path is None:
        return None
    default = Path(default_path).expanduser().resolve()
    return default if default.is_file() else None


def resolve_model_directory(
    local_env: str,
    repo_env: str,
) -> Path | None:
    local_value = os.getenv(local_env)
    if local_value:
        path = Path(local_value).expanduser().resolve()
        if not path.is_dir():
            raise NotADirectoryError(f"{local_env} bukan folder: {path}")
        return path

    repo_id = os.getenv(repo_env)
    if not repo_id:
        return None
    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        token=os.getenv("HF_TOKEN") or None,
    )
    return Path(downloaded)
