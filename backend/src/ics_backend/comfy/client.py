"""ComfyUI のREST/WebSocket APIクライアント。

ワークフロー投入・履歴取得・画像取得・中断・進捗購読(WebSocket)を提供する。
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import cast

import httpx
import websockets

from ..config import Settings
from ..errors import InputValidationError

logger = logging.getLogger(__name__)

# JSONオブジェクトの型。Any を明示的に使わない方針のため object 値で表す。
JsonObject = dict[str, object]


def new_client_id() -> str:
    """ComfyUIのWebSocket購読に使うクライアントIDを生成する。"""
    return uuid.uuid4().hex


# モデル参照系の入力名。value_not_in_list がこれらで起きた場合は「モデル未導入」とみなす。
# それ以外(sampler_name/scheduler 等の enum)は未導入と断定せず中立的に伝える。
_MODEL_INPUT_NAMES = {
    "ckpt_name",
    "lora_name",
    "vae_name",
    "control_net_name",
    "model_name",
    "unet_name",
    "clip_name",
    "clip_name1",
    "clip_name2",
    "style_model_name",
    "instantid_file",
    "ipadapter_file",
    "upscale_model_name",
}


def _format_prompt_validation_error(resp_text: str) -> str:
    """ComfyUI の /prompt 検証エラーを、原因が分かる日本語メッセージへ整形する。

    - モデル参照入力の value_not_in_list は「未導入の可能性」として導入を促す。
    - それ以外の検証エラー(enum不正・必須入力欠落等)は中立的なメッセージで伝える。
    - 解析できない場合は元のテキストを含めて返す(情報を失わない)。
    """
    try:
        data: object = json.loads(resp_text)
    except (ValueError, TypeError):
        return f"ワークフロー検証エラー: {resp_text}"
    if not isinstance(data, dict):
        return f"ワークフロー検証エラー: {resp_text}"

    missing_models: list[str] = []
    other_issues: list[str] = []
    node_errors = data.get("node_errors")
    if isinstance(node_errors, dict):
        for node in node_errors.values():
            if not isinstance(node, dict):
                continue
            class_type = node.get("class_type")
            cls = class_type if isinstance(class_type, str) and class_type else "?"
            errors = node.get("errors")
            if not isinstance(errors, list):
                continue
            for err in errors:
                if not isinstance(err, dict):
                    continue
                extra = err.get("extra_info")
                input_name = extra.get("input_name") if isinstance(extra, dict) else None
                received = extra.get("received_value") if isinstance(extra, dict) else None
                message = err.get("message")
                if (
                    err.get("type") == "value_not_in_list"
                    and isinstance(input_name, str)
                    and input_name in _MODEL_INPUT_NAMES
                    and isinstance(received, str)
                    and received
                ):
                    missing_models.append(received)
                elif isinstance(input_name, str) and isinstance(received, (str, int, float)):
                    other_issues.append(f"ノード『{cls}』の入力『{input_name}』の値『{received}』は不正です")
                elif isinstance(input_name, str):
                    # required_input_missing 等(received_value なし)はノード名・入力名を明示する。
                    detail = message if isinstance(message, str) and message else "入力が不正です"
                    other_issues.append(f"ノード『{cls}』の入力『{input_name}』: {detail}")
                elif isinstance(message, str) and message:
                    other_issues.append(f"ノード『{cls}』: {message}")

    parts: list[str] = []
    if missing_models:
        names = "、".join(dict.fromkeys(missing_models))
        parts.append(
            f"必要なモデルが見つかりません(未導入の可能性): {names}。"
            "『モデル管理』から該当モデルを導入してください。"
        )
    if other_issues:
        parts.append("ワークフロー検証エラー: " + "、".join(dict.fromkeys(other_issues)))
    if parts:
        return " / ".join(parts)

    error = data.get("error")
    message = error.get("message") if isinstance(error, dict) else None
    if isinstance(message, str) and message:
        return f"ワークフロー検証エラー: {message}"
    return f"ワークフロー検証エラー: {resp_text}"


class ComfyClient:
    """ComfyUI と通信するクライアント。"""

    def __init__(self, settings: Settings, timeout: float = 30.0) -> None:
        self._base_url = settings.comfy_base_url
        self._ws_url = f"ws://{settings.comfy_host}:{settings.comfy_port}/ws"
        self._timeout = timeout

    async def is_alive(self) -> bool:
        """ComfyUIが応答するかを確認する(短いタイムアウト)。"""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self._base_url}/system_stats")
                return resp.status_code == httpx.codes.OK
        except httpx.HTTPError:
            return False

    async def system_stats(self) -> JsonObject:
        """ComfyUIのシステム情報(VRAM等)を取得する。"""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.get(f"{self._base_url}/system_stats")
            resp.raise_for_status()
            return cast(JsonObject, resp.json())

    async def queue_prompt(self, workflow: JsonObject, client_id: str) -> str:
        """ワークフローを実行キューへ投入し prompt_id を返す。"""
        payload: JsonObject = {"prompt": workflow, "client_id": client_id}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self._base_url}/prompt", json=payload)
            if resp.status_code == httpx.codes.BAD_REQUEST:
                # ComfyUIはワークフロー不正時に error/node_errors を返す。
                # 参照モデル未導入(value_not_in_list)等を分かりやすい日本語へ整形する。
                raise InputValidationError(_format_prompt_validation_error(resp.text))
            resp.raise_for_status()
            data = cast(JsonObject, resp.json())
        prompt_id = data.get("prompt_id")
        if not isinstance(prompt_id, str):
            raise RuntimeError(f"prompt_id を取得できませんでした: {data}")
        return prompt_id

    async def get_history(self, prompt_id: str) -> JsonObject:
        """指定プロンプトの実行履歴(出力情報)を取得する。"""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.get(f"{self._base_url}/history/{prompt_id}")
            resp.raise_for_status()
            return cast(JsonObject, resp.json())

    async def get_image(self, filename: str, subfolder: str, folder_type: str) -> bytes:
        """生成画像のバイト列を取得する。"""
        params = {"filename": filename, "subfolder": subfolder, "type": folder_type}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.get(f"{self._base_url}/view", params=params)
            resp.raise_for_status()
            return resp.content

    async def interrupt(self) -> None:
        """実行中の生成を中断する。"""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self._base_url}/interrupt")
            resp.raise_for_status()

    async def get_queue(self) -> JsonObject:
        """実行キュー(queue_running / queue_pending)を取得する。"""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.get(f"{self._base_url}/queue")
            resp.raise_for_status()
            return cast(JsonObject, resp.json())

    async def upload_image(self, filename: str, data: bytes) -> str:
        """画像をComfyUIへアップロードし、保存名を返す(img2img等の入力用)。"""
        files = {"image": (filename, data, "image/png")}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self._base_url}/upload/image", files=files)
            resp.raise_for_status()
            result = cast(JsonObject, resp.json())
        name = result.get("name")
        if not isinstance(name, str):
            raise RuntimeError(f"アップロード結果から名前を取得できませんでした: {result}")
        subfolder = result.get("subfolder")
        # ComfyUIがサブフォルダに保存した場合は LoadImage 用に "subfolder/name" を組み立てる
        if isinstance(subfolder, str) and subfolder:
            return f"{subfolder}/{name}"
        return name

    async def listen_progress(self, client_id: str) -> AsyncIterator[JsonObject]:
        """WebSocketで実行イベント(progress/executing/executed)を購読する。"""
        url = f"{self._ws_url}?clientId={client_id}"
        async with websockets.connect(url) as connection:
            async for message in connection:
                if isinstance(message, bytes):
                    continue  # プレビュー画像等のバイナリは無視する
                event = cast(JsonObject, json.loads(message))
                yield event
