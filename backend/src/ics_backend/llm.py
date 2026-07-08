"""ローカルLLMによる日本語→英語プロンプト生成(公式 llama.cpp サーバ経由)。

CPU専用の公式 llama.cpp バイナリ(llama-server.exe)を data_dir 配下へ配置し、サブプロセスとして
起動して OpenAI 互換 API(/v1/chat/completions)でプロンプトを生成する。GPUは使わない。

なぜ Python バインディング(llama-cpp-python)でなく公式バイナリか:
- abetlen の prebuilt CPU ホイールは AVX-512 でビルドされており、AVX-512 非対応CPU
  (12〜14世代Intelの民生機や Zen4 以前の AMD 等)ではモデル読込時に不正命令(0xc000001d)で落ちる。
- 公式 llama.cpp の CPU ビルドは実行時に最適なISA(AVX2/AVX-512等)を選ぶため、どの x64 でも動く。

モデル(GGUF)の DL/削除は既存のモデル管理(catalog: type=prompt_llm)を流用する。
バイナリ自体の DL/配置は llm_runtime.py が担う。
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import httpx

from .config import Settings
from .models.registry import load_catalog
from .models.types import ModelEntry, ModelType

logger = logging.getLogger(__name__)

# CPUで現実的な短いプロンプト生成向けのパラメータ。
_CTX = 4096
_MAX_TOKENS = 320
_TEMPERATURE = 0.5
# サーバ起動後の準備完了(モデル読込含む)待ち。
_HEALTH_TIMEOUT_S = 90.0
# 生成1回のHTTPタイムアウト(CPU推論)。
_GEN_TIMEOUT_S = 180.0
# 一定時間未使用ならサーバを停止してRAMを解放する。
_IDLE_STOP_SECONDS = 600.0
# Windowsでコンソールウィンドウを出さないフラグ(CREATE_NO_WINDOW)。
_CREATE_NO_WINDOW = 0x0800_0000

# サーバの起動/停止/差し替えを保護する。
_server_lock = threading.Lock()
_last_used = 0.0
_watcher_started = False


class LlmError(RuntimeError):
    """プロンプト生成が行えない/失敗したことを表す(未導入・空入力・生成失敗等)。"""


@dataclass(frozen=True)
class PromptGuide:
    """画面(kind)ごとのプロンプト生成チューニング指針。"""

    role: str
    with_negative: bool
    example_input: str
    example_prompt: str
    example_negative: str
    # 自然言語が本来適する画面か(i2v=Wan)。text2img/img2img は選択モデルの族で切り替える。
    natural: bool = False
    # 自然言語モード用の1ショット例(未設定なら example_prompt を流用する)。
    natural_example_prompt: str = ""


# タグ系モデル(SDXL / Illustrious / SD1.5)向けの基本指示(Danbooru風タグ列)。
_BASE_TAGS = (
    "You are an expert prompt engineer for Stable Diffusion (SDXL / Illustrious / SD1.5) "
    "image and video generation. The user describes what they want in Japanese. "
    "Translate and rewrite it into a single high-quality ENGLISH prompt. "
    "Always output English only, never Japanese. Use concise comma-separated "
    "Danbooru-style tags and short descriptive phrases. Be specific about subject, "
    "key details, composition, lighting and art style. Keep it focused "
    "(roughly 40-70 tokens)."
)

# 自然言語系モデル(FLUX / Z-Image / Wan)向けの基本指示(流れる英文。タグ列や品質語は避ける)。
_BASE_NATURAL = (
    "You are an expert prompt writer for modern text-to-image / video models "
    "(FLUX, Z-Image, Wan) that understand natural language. The user describes what they "
    "want in Japanese. Rewrite it into a single vivid ENGLISH description written as "
    "flowing natural sentences, NOT comma-separated tags. Do NOT add booru tags or quality "
    "boosters like 'masterpiece, best quality' (they do not help these models). Always "
    "output English only, never Japanese. Be specific about subject, key details, "
    "composition, lighting and style. Keep it concise (roughly 40-80 words)."
)


def _is_natural_language_family(family: str) -> bool:
    """自然言語プロンプトが最適な族か(FLUX / Z-Image)を判定する。

    これらは蒸留により cfg=1 で動かすため negative は評価されず、タグ列より自然文が適する。
    """
    normalized = family.strip().upper()
    return normalized.startswith("FLUX") or normalized == "Z-IMAGE"

# 画面種別(フロントの PresetBar/PromptComposer の kind と一致させること)。
KIND_GUIDES: dict[str, PromptGuide] = {
    "text2img": PromptGuide(
        role=(
            "Goal: a vivid text-to-image prompt. Include subject, key details, "
            "composition, lighting, art style and quality boosters "
            "(e.g. masterpiece, best quality, highly detailed)."
        ),
        with_negative=True,
        example_input="夕暮れの海辺に立つ少女、風になびく長い髪、写実的に",
        example_prompt=(
            "RAW photo, a young woman standing on the seaside at sunset, long hair "
            "flowing in the wind, golden hour, warm rim light, ocean waves, detailed "
            "face, shallow depth of field, photorealistic, highly detailed, sharp focus"
        ),
        example_negative=(
            "lowres, worst quality, low quality, bad anatomy, bad hands, missing "
            "fingers, extra digits, cropped, watermark, signature, text, blurry, deformed"
        ),
        natural_example_prompt=(
            "A photorealistic photo of a young woman standing on the seaside at sunset, her "
            "long hair flowing in the wind. Warm golden-hour light rims her figure while "
            "gentle ocean waves roll behind her, with a soft shallow depth of field and "
            "sharp focus on her face."
        ),
    ),
    "img2img": PromptGuide(
        role=(
            "Goal: describe the TARGET look/style for transforming an existing image "
            "(the composition comes from the input image). Emphasize style, medium, "
            "color and quality. Do not describe a brand new scene."
        ),
        with_negative=True,
        example_input="写真を水彩イラスト風にしたい",
        example_prompt=(
            "watercolor painting, soft wash, wet-on-wet bleeding edges, delicate "
            "pigment gradients, visible paper texture, light pastel palette, "
            "hand-painted illustration, masterpiece, best quality"
        ),
        example_negative=(
            "photorealistic, 3d render, harsh outlines, oversaturated, lowres, worst "
            "quality, low quality, jpeg artifacts, watermark, signature, text"
        ),
        natural_example_prompt=(
            "Transform the image into a delicate watercolor illustration with soft washes "
            "and wet-on-wet bleeding edges, gentle pigment gradients and visible paper "
            "texture, using a light pastel palette while keeping the original composition."
        ),
    ),
    "pose": PromptGuide(
        role=(
            "Goal: describe the PERSON, their outfit/appearance and art style. The body "
            "pose comes from a reference image, so do NOT describe a specific pose. "
            "Use full body framing and quality tags."
        ),
        with_negative=True,
        example_input="赤いイブニングドレスの上品な女性、写実的に",
        example_prompt=(
            "RAW photo, full body, an elegant young woman wearing a flowing red evening "
            "gown, fair skin, long wavy hair, satin fabric with subtle sheen, cinematic "
            "lighting, photorealistic, ultra detailed, sharp focus"
        ),
        example_negative=(
            "lowres, worst quality, low quality, bad anatomy, bad hands, missing "
            "fingers, extra digits, deformed, extra limbs, watermark, signature, "
            "cartoon, anime, 3d render"
        ),
    ),
    "face": PromptGuide(
        role=(
            "Goal: describe a portrait scene, outfit, lighting and art style for a "
            "person. The face identity comes from a reference image, so do NOT describe "
            "specific facial features. Use portrait or upper body framing."
        ),
        with_negative=True,
        example_input="宇宙飛行士の肖像、ドラマチックな照明",
        example_prompt=(
            "portrait, upper body, a person wearing a white astronaut space suit, "
            "helmet under the arm, space station interior background, dramatic lighting, "
            "photorealistic, high detail skin texture, sharp focus"
        ),
        example_negative=(
            "lowres, worst quality, low quality, deformed face, disfigured, mutated, "
            "extra digits, cropped, watermark, signature, text, blurry"
        ),
    ),
    "inpaint": PromptGuide(
        role=(
            "Goal: describe ONLY the content to paint inside a masked region so it "
            "blends with the surrounding photo. Keep it focused; match the scene "
            "perspective and lighting."
        ),
        with_negative=True,
        example_input="手元に花束を追加",
        example_prompt=(
            "a vibrant bouquet of fresh flowers held in the hands, roses and "
            "eucalyptus, soft natural light, photorealistic, detailed petals, matching "
            "the scene perspective and lighting"
        ),
        example_negative=(
            "lowres, worst quality, low quality, jpeg artifacts, bad hands, extra "
            "fingers, seams, visible mask edges, inconsistent lighting, watermark, text"
        ),
    ),
    "i2v": PromptGuide(
        role=(
            "Goal: an English image-to-video motion prompt for Wan2.2. Describe subject "
            "motion and camera movement (e.g. slow push-in, pan, orbit) and mood. "
            "Do not include a negative prompt."
        ),
        with_negative=False,
        natural=True,  # Wan は自然文の動き描写が適する(タグ列にしない)
        example_input="ゆっくりズームインして髪が風に揺れる",
        example_prompt=(
            "slow steady camera push-in toward the subject, hair gently swaying in the "
            "breeze, subtle depth of field shift, soft cinematic lighting, calm "
            "and intimate atmosphere"
        ),
        example_negative="",
    ),
    "flipbook": PromptGuide(
        role=(
            "Goal: a prompt for a SHORT LOOPING ANIMATION (AnimateDiff). Describe ONE coherent "
            "scene: the subject, setting, art style, and especially the MOTION/action (what moves "
            "and how). Do NOT mention grids, panels, sprite sheets, frames or 'walk cycle frames' "
            "- the model animates a single scene. Add smooth-motion and quality boosters."
        ),
        with_negative=True,
        example_input="子猫が歩く、横向き、尻尾を揺らす",
        example_prompt=(
            "a cute kitten walking, side view, tail swaying gently, soft natural lighting, "
            "anime style, smooth motion, seamless loop, masterpiece, best quality, highly detailed"
        ),
        example_negative=(
            "lowres, worst quality, low quality, bad anatomy, bad hands, flickering, distorted, "
            "morphing artifacts, blurry, watermark, signature, text, multiple subjects, grid, panels"
        ),
    ),
}


# ===== カタログ/選択モデルの解決 =====
def llm_entries() -> list[ModelEntry]:
    """カタログ上のプロンプト生成用LLM(type=prompt_llm)の一覧を返す。"""
    return [entry for entry in load_catalog() if entry.type is ModelType.prompt_llm]


def model_path(settings: Settings, entry: ModelEntry) -> Path:
    """LLMモデル(単一GGUF)の保存先絶対パス。"""
    file = entry.files[0]
    return settings.models_dir / file.dest_subdir / file.filename


def read_selected(settings: Settings) -> str | None:
    """設定ファイルから使用モデルIDを読む(無ければ None)。"""
    path = settings.llm_config_file
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    selected = data.get("selected") if isinstance(data, dict) else None
    return selected if isinstance(selected, str) else None


def write_selected(settings: Settings, model_id: str) -> None:
    """使用モデルIDを設定ファイルへ永続化する(tmp+os.replace で原子的に確定)。"""
    path = settings.llm_config_file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"selected": model_id}), encoding="utf-8")
    try:
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def selected_entry(settings: Settings) -> ModelEntry | None:
    """実際に使用するLLMエントリを解決する(導入済みのうち選択優先、無ければ先頭の導入済み)。"""
    installed = [entry for entry in llm_entries() if model_path(settings, entry).exists()]
    if not installed:
        return None
    sel = read_selected(settings)
    for entry in installed:
        if entry.id == sel:
            return entry
    return installed[0]


# ===== llama.cpp バイナリ/サーバ =====
def server_exe(settings: Settings) -> Path | None:
    """配置済み llama-server.exe を探して返す(無ければ None)。"""
    base = settings.llamacpp_dir
    if not base.exists():
        return None
    for candidate in base.rglob("llama-server.exe"):
        return candidate
    return None


def runtime_available(settings: Settings) -> bool:
    """LLMランタイム(llama.cpp サーバ)が配置済みか。"""
    return server_exe(settings) is not None


@dataclass
class _Server:
    proc: subprocess.Popen[bytes]
    model_id: str
    base_url: str
    log: IO[bytes]
    # health 応答確認済みか。起動直後は False で、health 待ち(ロック外)完了後に True にする。
    # 同一モデルの再利用要求は ready のときのみ即返し、未 ready なら同じサーバの health を待ち合流する。
    ready: bool = False


_server: _Server | None = None

# 削除処理中で起動を禁止する model_id 集合(_server_lock で保護)。削除↔プロンプト生成の競合で、
# サーバ停止後・ファイル削除前の隙に _ensure_server が同一モデルのサーバを再起動し、GGUF を mmap で
# 開き直して削除を 500 失敗させる(=完全アンインストールが破れ GGUF が残る)のを防ぐ。
_blocked_models: set[str] = set()


def _touch() -> None:
    global _last_used
    _last_used = time.monotonic()


def _terminate_proc(proc: subprocess.Popen[bytes]) -> None:
    """llama-server プロセスを terminate→wait→kill で確実に終了させる(失敗は警告のみ)。

    terminate だけではモデル読込中などでシグナルを無視され孤児化しうるため、待機後に kill へ昇格し、
    ポート占有プロセスを残さない。
    """
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                # kill 後の回収待ち。TimeoutExpired/OSError とも抑止し、本関数の意図(警告のみ)を守る
                # (呼出側の log.close()/LlmError を隠さない)。
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=5)
    except OSError:
        logger.debug("llama-server プロセスの終了に失敗しましたが継続します", exc_info=True)


def _stop_server_locked() -> None:
    """起動中サーバを停止する(_server_lock 保持前提)。"""
    global _server
    if _server is None:
        return
    _terminate_proc(_server.proc)
    with contextlib.suppress(OSError):
        _server.log.close()
    _server = None


def shutdown_server() -> None:
    """起動中の llama-server を停止する(アプリ終了時に呼ぶ)。"""
    with _server_lock:
        _stop_server_locked()


def block_server_for(model_id: str) -> None:
    """当該モデルの稼働中サーバを停止し、以後の _ensure_server による起動を禁止する(削除前に呼ぶ)。

    単に停止するだけでは、停止後・ファイル削除前の隙に別スレッドのプロンプト生成が _ensure_server で
    同一モデルのサーバを再起動し、GGUF を掴んで削除を 500 失敗(=痕跡が残る)させうる。起動禁止フラグで
    削除ウィンドウ中の再起動を確実に止める。別モデルを稼働中のサーバは止めない(進行中の生成を巻き込み、
    次回もモデル再読込からやり直しになるのを避ける)ため model_id 一致時に限定する。対で unblock を呼ぶ。
    """
    with _server_lock:
        _blocked_models.add(model_id)
        if _server is not None and _server.model_id == model_id:
            _stop_server_locked()


def unblock_server_for(model_id: str) -> None:
    """削除処理の完了時に起動禁止を解除する(block_server_for と対で使う)。"""
    with _server_lock:
        _blocked_models.discard(model_id)


def _wait_health(base_url: str, timeout_s: float) -> bool:
    """llama-server の /health が 200 を返すまで待つ。"""
    deadline = time.monotonic() + timeout_s
    with httpx.Client(timeout=3.0) as client:
        while time.monotonic() < deadline:
            try:
                if client.get(f"{base_url}/health").status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
    return False


def _ensure_watcher() -> None:
    """アイドル停止の監視スレッドを一度だけ起動する(_server_lock 保持中に呼ぶ)。"""
    global _watcher_started
    if _watcher_started:
        return
    _watcher_started = True

    def _loop() -> None:
        while True:
            time.sleep(60)
            try:
                with _server_lock:
                    if _server is not None and time.monotonic() - _last_used >= _IDLE_STOP_SECONDS:
                        _stop_server_locked()
            except Exception:
                logger.debug("アイドル停止チェックに失敗しましたが継続します", exc_info=True)

    threading.Thread(target=_loop, daemon=True, name="llm-idle-stop").start()


def _ensure_server(settings: Settings, entry: ModelEntry) -> str:
    """選択モデルの llama-server を起動済みにし、base_url を返す(別モデルなら差し替え)。

    health 待ち(最大 _HEALTH_TIMEOUT_S 秒)は _server_lock を保持したまま行わない。読込中に
    shutdown_server / block_server_for やモデル切替がロックを取得できず最長90秒ブロックするのを防ぐため、
    ロック内では proc 起動と _server への登録のみ行い、health 待ちはロックを解放して実施する。待機中に
    停止要求が来れば shutdown 系がロックを取得し、登録済みの proc を terminate できる。
    """
    global _server
    with _server_lock:
        # 削除処理中モデルは起動しない(削除↔生成の競合でGGUFを掴み削除を失敗させないため)。
        if entry.id in _blocked_models:
            raise LlmError("モデルは削除処理中です。完了後に再度お試しください。")
        if _server is not None and _server.model_id == entry.id and _server.proc.poll() is None:
            existing = _server
            if existing.ready:
                _touch()
                return existing.base_url
            # 起動中(別要求が health 待ち中)。同じサーバの health をロック外で待って合流する。
            target = existing
            spawned = False
        else:
            _stop_server_locked()  # 別モデル/停止済み → 起動し直す
            exe = server_exe(settings)
            if exe is None:
                raise LlmError("LLMランタイムが未導入です。設定でダウンロードしてください。")
            gguf = model_path(settings, entry)
            if not gguf.exists():
                raise LlmError("選択中のローカルLLMが見つかりません。設定で再ダウンロードしてください。")

            settings.logs_dir.mkdir(parents=True, exist_ok=True)
            base_url = f"http://{settings.llm_host}:{settings.llm_port}"
            args = [
                str(exe),
                "-m",
                str(gguf),
                "--host",
                settings.llm_host,
                "--port",
                str(settings.llm_port),
                "-c",
                str(_CTX),
            ]
            creationflags = _CREATE_NO_WINDOW if sys.platform == "win32" else 0
            log = (settings.logs_dir / "llm-server.log").open("ab")
            try:
                proc = subprocess.Popen(
                    args, stdout=log, stderr=subprocess.STDOUT, creationflags=creationflags
                )
            except OSError as exc:
                log.close()
                raise LlmError(f"LLMランタイムの起動に失敗しました: {exc}") from exc
            # health 待ち前に _server へ登録する(待機中も shutdown 系がロックを取得して proc を
            # terminate でき即応答できる。ready=False の間は同一モデルの再利用要求もここで合流待ちする)。
            target = _Server(proc=proc, model_id=entry.id, base_url=base_url, log=log)
            _server = target
            _touch()
            spawned = True

    # --- ロック外で health を待つ(最大 _HEALTH_TIMEOUT_S 秒。この間ロックは空いている) ---
    healthy = _wait_health(target.base_url, _HEALTH_TIMEOUT_S)

    with _server_lock:
        if _server is not target:
            # 待機中に別モデル要求/shutdown が介入し、この起動はもう正規サーバでない。自分が起動した
            # proc/log のみ後始末する(shutdown 済みなら terminate は no-op)。
            if spawned:
                _terminate_proc(target.proc)
                with contextlib.suppress(OSError):
                    target.log.close()
            raise LlmError("LLMサーバの起動が中断されました。もう一度お試しください。")
        if not healthy:
            _stop_server_locked()  # _server(=target)を確実に停止・後始末する
            raise LlmError("LLMランタイムの起動がタイムアウトしました(モデル読込に失敗した可能性)。")
        if target.proc.poll() is not None:
            # /health は応答するが起動した自プロセスは終了 = 別プロセス(前回の残存等)が固定ポートを
            # 占有している。異なるモデルへ誤接続しないよう起動失敗として扱う。
            _stop_server_locked()
            raise LlmError(
                "LLMサーバのポートが既に使用されています(前回の残存プロセスの可能性)。"
                "アプリを再起動してください。"
            )
        target.ready = True
        _touch()
        _ensure_watcher()
        return target.base_url


# ===== プロンプト生成 =====
def _build_messages(
    guide: PromptGuide, japanese_text: str, *, natural: bool, with_negative: bool
) -> list[dict[str, str]]:
    """system + 1ショット例 + ユーザー入力 のチャットメッセージを組み立てる。

    natural=True(FLUX/Z-Image/Wan)は自然文ベース＋タグ列を避けた例、False(SDXL/SD1.5)はタグ列。
    with_negative=False(FLUX/Z-Image は cfg=1 で negative 無効、i2v は UI 非対応)では negative を
    要求も返却もしない。
    """
    base = _BASE_NATURAL if natural else _BASE_TAGS
    example_prompt = (
        (guide.natural_example_prompt or guide.example_prompt) if natural else guide.example_prompt
    )
    no_fence = " Output raw JSON only, without any markdown code fences."
    if with_negative:
        fmt = (
            'Respond ONLY with a JSON object: {"prompt": "...", "negative_prompt": "..."}.' + no_fence
        )
        example_assistant = json.dumps(
            {"prompt": example_prompt, "negative_prompt": guide.example_negative},
            ensure_ascii=False,
        )
    else:
        fmt = 'Respond ONLY with a JSON object: {"prompt": "..."}.' + no_fence
        example_assistant = json.dumps({"prompt": example_prompt}, ensure_ascii=False)
    system = f"{base}\n{guide.role}\n{fmt}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": guide.example_input},
        {"role": "assistant", "content": example_assistant},
        {"role": "user", "content": japanese_text},
    ]


def _translate_messages(text: str) -> list[dict[str, str]]:
    """日本語→英語の素直な翻訳(タグ/品質語を足さない)メッセージ。"""
    system = (
        "You translate Japanese into natural English for image generation prompts. "
        "Output ONLY the English translation as a comma-separated prompt fragment. "
        "Do not add quality boosters or extra tags. English only. "
        'Respond ONLY with a JSON object: {"prompt": "..."}.'
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "夕暮れの海辺に立つ少女、風になびく髪"},
        {
            "role": "assistant",
            "content": json.dumps(
                {"prompt": "a girl standing on the seaside at sunset, hair flowing in the wind"},
                ensure_ascii=False,
            ),
        },
        {"role": "user", "content": text},
    ]


def _refine_messages(text: str) -> list[dict[str, str]]:
    """既存の英語プロンプトを言い換え・改善するメッセージ(text に現在のプロンプトを渡す)。"""
    system = (
        "You refine and rephrase an English Stable Diffusion prompt. Keep the same subject "
        "and intent, improve the wording and add a few helpful descriptive and quality tags, "
        "comma-separated. English only. "
        'Respond ONLY with a JSON object: {"prompt": "..."}.'
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "a cat on a sofa"},
        {
            "role": "assistant",
            "content": json.dumps(
                {
                    "prompt": (
                        "a fluffy cat lounging on a cozy sofa, soft indoor lighting, "
                        "detailed fur, photorealistic, highly detailed, sharp focus"
                    )
                },
                ensure_ascii=False,
            ),
        },
        {"role": "user", "content": text},
    ]


def _sanitize(text: str) -> str:
    """生成結果を英語プロンプトの体裁へ整える(改行→カンマ・空白/カンマの正規化)。"""
    cleaned = text.replace("\n", ", ").strip().strip('"').strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
    cleaned = re.sub(r"(?:,\s*){2,}", ", ", cleaned)
    return cleaned.strip(" ,")


def _extract_json_object(content: str) -> dict[str, object] | None:
    """モデル出力から JSON オブジェクト(dict)を取り出す(dictでなければ None)。

    response_format=json_object を指定しても一部モデル(qwen 等)は出力を ```json ... ``` の
    マークダウンフェンスで囲んだり、前後に説明文や末尾カンマを付けることがある。素の解釈・フェンス
    除去・「最初の{〜最後の}」抽出・末尾カンマ除去を順に試し、最初に成功した dict を返す。
    """
    stripped = content.strip()
    candidates = [stripped]
    if stripped.startswith("```"):
        # 先頭の ```json 等と末尾の ``` を除去する。
        inner = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", stripped)
        candidates.append(re.sub(r"\s*```$", "", inner).strip())
    # 前後に地の文やフェンス残りがあっても、最初の { から最後の } を抜き出す。
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        # 末尾カンマ(例: {"a": 1,})は JSON では不正なため除去してから解釈する。
        cleaned = re.sub(r",(\s*[}\]])", r"\1", candidate)
        try:
            data = json.loads(cleaned)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _parse(content: str, with_negative: bool) -> dict[str, str]:
    """モデル出力(JSON想定)を prompt/negative_prompt へ解釈する。"""
    prompt = ""
    negative = ""
    data = _extract_json_object(content)
    if data is not None:
        # 値が文字列のときのみ採用する。モデルが prompt を配列/オブジェクト等で返した場合に str() で
        # Python repr("['a', 'b']" 等)へ変換すると、壊れた英語プロンプトがそのまま画像生成へ渡るため、
        # 非文字列は空扱い(→下の空チェックで LlmError もしくは content 全体フォールバック)にする。
        raw_prompt = data.get("prompt", "")
        prompt = _sanitize(raw_prompt) if isinstance(raw_prompt, str) else ""
        if with_negative:
            raw_negative = data.get("negative_prompt", "")
            negative = _sanitize(raw_negative) if isinstance(raw_negative, str) else ""
    else:
        prompt = _sanitize(content)  # JSONとして解釈できなければ全体を prompt として扱う(保険)
    if not prompt:
        raise LlmError("プロンプトの生成に失敗しました(空の出力)。")
    return {"prompt": prompt, "negative_prompt": negative}


def _chat_completion(base_url: str, messages: list[dict[str, str]]) -> str:
    """llama-server の OpenAI 互換 chat completions を呼び、本文(content)を返す。"""
    payload: dict[str, object] = {
        "messages": messages,
        "temperature": _TEMPERATURE,
        "max_tokens": _MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }
    with httpx.Client(timeout=_GEN_TIMEOUT_S) as client:
        resp = client.post(f"{base_url}/v1/chat/completions", json=payload)
    resp.raise_for_status()
    data = resp.json()
    message = data["choices"][0]["message"]
    content = message.get("content")
    # content が JSON null(生成空・length切れ・フィルタ等で None)や非文字列のとき、str() で 'None'
    # 等の壊れた文字列を採用しない。空文字へ寄せて _parse の空チェックで LlmError にし、無言の誤
    # プロンプト('None')投入を防ぐ。
    return content if isinstance(content, str) else ""


def generate_prompt(
    settings: Settings, kind: str, text: str, mode: str = "compose", family: str = ""
) -> dict[str, str]:
    """テキストから、画面(kind)/モード(mode)/選択モデルの族(family)に応じた英語の
    prompt/negative_prompt を生成する。

    mode: compose(画面別生成) / translate(翻訳のみ) / refine(既存プロンプトの言い換え)。
    family: 選択中モデルの族(例 SDXL/FLUX.1/Z-Image/SD1.5)。text2img/img2img は同一 kind で
        複数アーキを扱うため、族で「自然文 vs タグ列」と negative の要否を切り替える(compose のみ)。

    Raises:
        LlmError: 未対応kind/mode・空入力・ランタイム/モデル未導入・生成失敗の場合。
    """
    source = text.strip()
    if not source:
        raise LlmError("テキストを入力してください。")
    if not runtime_available(settings):
        raise LlmError("ローカルLLMランタイムが未導入です。設定でダウンロードしてください。")
    entry = selected_entry(settings)
    if entry is None:
        raise LlmError("使用するローカルLLMが導入/選択されていません。設定でダウンロードしてください。")

    if mode == "compose":
        guide = KIND_GUIDES.get(kind)
        if guide is None:
            raise LlmError(f"未対応の画面種別です: {kind}")
        natural_family = _is_natural_language_family(family)
        # FLUX/Z-Image は cfg=1 で negative を無視するため生成しない(i2v は guide 側で無効)。
        with_negative = guide.with_negative and not natural_family
        # 自然文が適する族(FLUX/Z-Image)または画面(i2v=Wan)は流れる英文で書かせる。
        natural = guide.natural or natural_family
        messages = _build_messages(guide, source, natural=natural, with_negative=with_negative)
    elif mode == "translate":
        messages = _translate_messages(source)
        with_negative = False
    elif mode == "refine":
        messages = _refine_messages(source)
        with_negative = False
    else:
        raise LlmError(f"未対応のモードです: {mode}")

    base_url = _ensure_server(settings, entry)
    try:
        content = _chat_completion(base_url, messages)
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise LlmError(f"プロンプト生成に失敗しました: {exc}") from exc
    _touch()
    return _parse(content, with_negative)
