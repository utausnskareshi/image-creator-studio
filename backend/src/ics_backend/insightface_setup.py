"""InstantID(顔固定)が要求する InsightFace antelopev2 を ComfyUI 標準 models 配下へ配置する。

ComfyUI_InstantID(cubiq)は INSIGHTFACE_DIR=<ComfyUI>/models/insightface を
folder_paths.models_dir 基準で直接参照し、extra_model_paths(data_dir/models)を見ない。
未配置のまま InstantIDFaceAnalysis を実行すると insightface が GitHub から antelopev2.zip を
自動DLしようとするが、これはオフライン環境や二重ネスト展開で壊れやすく、検出モデルが読めずに
`assert 'detection' in self.models`(face_analysis.py)で AssertionError となり顔固定が動かない。

そこで data_dir 側に導入済みの antelopev2 onnx を ComfyUI 標準の
models/insightface/models/antelopev2 へフラットに複製する(冪等)。壊れた二重ネスト/zip があれば
除去して自己修復する。ComfyUI 起動時と「顔生成の投入直前」の双方から呼ぶことで、アプリ起動後に
モデルを導入したケース(起動時コピーが空振りした場合)にも配置が追随する。
"""

from __future__ import annotations

import logging
import shutil

from .config import Settings

logger = logging.getLogger(__name__)


def ensure_insightface_models(settings: Settings) -> None:
    """導入済み antelopev2 onnx を ComfyUI 標準 models 配下へ複製・自己修復する(冪等)。

    src(data_dir/models/insightface/models/antelopev2)に onnx が無ければ未導入とみなし何もしない
    (顔画面はゲートで導入必須のため通常は到達しない)。失敗してもアプリ動作は止めない(警告のみ)。
    """
    src = settings.models_dir / "insightface" / "models" / "antelopev2"
    onnx_files = sorted(src.glob("*.onnx")) if src.is_dir() else []
    if not onnx_files:
        return  # 未導入(顔画面はゲートで導入必須のため通常は到達しない)
    dst = settings.comfyui_dir / "models" / "insightface" / "models" / "antelopev2"
    try:
        dst.mkdir(parents=True, exist_ok=True)
        for onnx in onnx_files:
            target = dst / onnx.name
            # 未コピー、またはサイズ相違(破損/中断)時のみ複製する。
            if not target.exists() or target.stat().st_size != onnx.stat().st_size:
                shutil.copy2(onnx, target)
        # insightface 自動DLが作る壊れた二重ネスト(antelopev2/antelopev2)/zip を除去する。
        nested = dst / "antelopev2"
        if nested.is_dir():
            shutil.rmtree(nested, ignore_errors=True)
        bad_zip = dst.parent / "antelopev2.zip"
        if bad_zip.exists():
            bad_zip.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("InsightFace モデルの配置に失敗しました: %s", exc)
