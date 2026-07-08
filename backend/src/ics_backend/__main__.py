"""backend のエントリポイント。`python -m ics_backend` または `ics-backend` で起動する。"""

from __future__ import annotations

import uvicorn

from .config import get_settings
from .env_isolation import apply_backend_isolation


def main() -> None:
    """uvicornでFastAPIアプリを起動する。"""
    settings = get_settings()
    # huggingface_hub 等の利用前に、バックエンドプロセス自身のキャッシュを data_dir 配下へ隔離する
    # (hf_hub_download の Xet キャッシュ/ログが ~/.cache/huggingface へ漏れるのを防ぐ)。
    apply_backend_isolation(settings)
    uvicorn.run(
        "ics_backend.app:app",
        host=settings.host,
        port=settings.port,
        log_config=None,  # 独自のロギング設定(logging_setup)を使う
    )


if __name__ == "__main__":
    main()
