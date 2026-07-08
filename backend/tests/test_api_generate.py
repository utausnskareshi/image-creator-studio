"""api/generate.py のAPI層テスト(TestClient)。

現状 API 層は無テストのため、ドメイン例外→HTTP ステータスの写像
(EngineBusyError→409 / InputValidationError→422 / httpx.ConnectError→503 / その他→502)、
result のエラー時 200+state=="error"、image のパストラバーサル/type検証(400)、
fetch_image の接続失敗(503)を、実サービスをスタブ化して検証する。

注意:
- get_service は Depends 経由でなく関数内で直接呼ばれるため、dependency_overrides ではなく
  ics_backend.api.generate.get_service を monkeypatch で差し替える。
- create_app() の lifespan(seed_default_presets 等の副作用)は TestClient を with で
  起動した場合のみ実行される。ここでは with を使わないため副作用は発生しない。
"""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from ics_backend.app import create_app
from ics_backend.errors import EngineBusyError, InputValidationError
from ics_backend.generation import GenerationResult, ImageRef

# text2img の JSON ボディ(GenerationParams の必須項目 prompt/checkpoint を満たす)
_VALID_BODY = {"prompt": "a cat", "checkpoint": "model.safetensors"}


class _FakeService:
    """GenerationService の差し替え用スタブ。

    submit_text2img は「与えた例外を送出する awaitable」を返し、
    result / fetch_image は与えたコールバックの結果を返す(または例外送出)。
    """

    def __init__(
        self,
        *,
        submit_exc: BaseException | None = None,
        result_impl: Any = None,  # テスト用の任意コールバック
        fetch_impl: Any = None,  # テスト用の任意コールバック
    ) -> None:
        self._submit_exc = submit_exc
        self._result_impl = result_impl
        self._fetch_impl = fetch_impl

    def submit_text2img(self, params: object) -> Awaitable[str]:
        """例外を送出する awaitable を返す(API層は coro を await するため)。"""

        async def _coro() -> str:
            if self._submit_exc is not None:
                raise self._submit_exc
            return "prompt-123"

        return _coro()

    async def result(self, prompt_id: str) -> GenerationResult:
        """result の実装を呼ぶ(例外を送出する場合もある)。"""
        assert self._result_impl is not None
        result: GenerationResult = await self._result_impl(prompt_id)
        return result

    async def fetch_image(self, filename: str, subfolder: str, folder_type: str) -> bytes:
        """fetch_image の実装を呼ぶ(例外を送出する場合もある)。"""
        assert self._fetch_impl is not None
        data: bytes = await self._fetch_impl(filename, subfolder, folder_type)
        return data


def _client_with_service(monkeypatch: pytest.MonkeyPatch, service: _FakeService) -> TestClient:
    """get_service を与えたスタブへ差し替えた TestClient を返す(lifespanは起動しない)。"""
    monkeypatch.setattr("ics_backend.api.generate.get_service", lambda: service)
    return TestClient(create_app())


def test_text2img_engine_busy_returns_409(monkeypatch: pytest.MonkeyPatch) -> None:
    """別ジョブ実行中(EngineBusyError)は 409。"""
    client = _client_with_service(
        monkeypatch, _FakeService(submit_exc=EngineBusyError("実行中"))
    )
    resp = client.post("/generate/text2img", json=_VALID_BODY)
    assert resp.status_code == 409


def test_text2img_input_validation_returns_422(monkeypatch: pytest.MonkeyPatch) -> None:
    """入力検証失敗(InputValidationError)は 422。"""
    client = _client_with_service(
        monkeypatch, _FakeService(submit_exc=InputValidationError("範囲外"))
    )
    resp = client.post("/generate/text2img", json=_VALID_BODY)
    assert resp.status_code == 422


def test_text2img_connect_error_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    """ComfyUI未接続(httpx.ConnectError)は 503。"""
    client = _client_with_service(
        monkeypatch, _FakeService(submit_exc=httpx.ConnectError("refused"))
    )
    resp = client.post("/generate/text2img", json=_VALID_BODY)
    assert resp.status_code == 503


def test_text2img_other_exception_returns_502(monkeypatch: pytest.MonkeyPatch) -> None:
    """その他の通信失敗(一般 Exception)は 502。"""
    client = _client_with_service(
        monkeypatch, _FakeService(submit_exc=RuntimeError("boom"))
    )
    resp = client.post("/generate/text2img", json=_VALID_BODY)
    assert resp.status_code == 502


def test_result_error_state_on_exception_returns_200(monkeypatch: pytest.MonkeyPatch) -> None:
    """result は想定外の例外でも 500 にせず 200 + state=="error" を返す(ポーリング継続)。"""

    async def _raise(_prompt_id: str) -> GenerationResult:
        raise RuntimeError("取得失敗")

    client = _client_with_service(monkeypatch, _FakeService(result_impl=_raise))
    resp = client.get("/generate/prompt-123/result")
    assert resp.status_code == 200
    body = resp.json()
    assert body["state"] == "error"
    assert body["images"] == []


def test_result_completed_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    """result は正常時に state/images をそのまま返す(写像の正常系)。"""

    async def _ok(_prompt_id: str) -> GenerationResult:
        return GenerationResult(
            state="completed",
            images=[ImageRef(filename="a.png", subfolder="", type="output")],
        )

    client = _client_with_service(monkeypatch, _FakeService(result_impl=_ok))
    resp = client.get("/generate/prompt-123/result")
    assert resp.status_code == 200
    body = resp.json()
    assert body["state"] == "completed"
    assert body["images"][0]["filename"] == "a.png"


def test_image_invalid_type_returns_400(monkeypatch: pytest.MonkeyPatch) -> None:
    """許可外の type(=bad)は 400(_ALLOWED_FOLDER_TYPES 外)。"""

    async def _never_called(*_args: object) -> bytes:  # pragma: no cover - 呼ばれない想定
        raise AssertionError("fetch_image は呼ばれてはならない")

    client = _client_with_service(monkeypatch, _FakeService(fetch_impl=_never_called))
    resp = client.get("/generate/image", params={"filename": "a.png", "type": "bad"})
    assert resp.status_code == 400


def test_image_path_traversal_returns_400(monkeypatch: pytest.MonkeyPatch) -> None:
    """type=output でも filename にパストラバーサル("../x")があれば 400。"""

    async def _never_called(*_args: object) -> bytes:  # pragma: no cover - 呼ばれない想定
        raise AssertionError("fetch_image は呼ばれてはならない")

    client = _client_with_service(monkeypatch, _FakeService(fetch_impl=_never_called))
    resp = client.get(
        "/generate/image", params={"filename": "../x", "type": "output"}
    )
    assert resp.status_code == 400


def test_image_fetch_connect_error_returns_503(monkeypatch: pytest.MonkeyPatch) -> None:
    """fetch_image が httpx.ConnectError を送出したら 503。"""

    async def _raise(_filename: str, _subfolder: str, _folder_type: str) -> bytes:
        raise httpx.ConnectError("refused")

    client = _client_with_service(monkeypatch, _FakeService(fetch_impl=_raise))
    resp = client.get(
        "/generate/image", params={"filename": "a.png", "type": "output"}
    )
    assert resp.status_code == 503
