"""プロンプト生成用ローカルLLM(llm モジュール)のテスト。

実バイナリ/llama-server/HTTP には依存せず、サーバ確保(_ensure_server)と
HTTP呼び出し(_chat_completion)をモックしてパイプラインを検証する。
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import cast

import httpx
import pytest

from ics_backend import llm, llm_runtime
from ics_backend.config import Settings

# フロントの各画面が渡す kind と一致していること。
EXPECTED_KINDS = {"text2img", "img2img", "pose", "face", "inpaint", "i2v", "flipbook"}


def test_kind_guides_cover_all_screens() -> None:
    """6画面ぶんの指針があり、i2v のみネガティブ無し。"""
    assert set(llm.KIND_GUIDES.keys()) == EXPECTED_KINDS
    assert llm.KIND_GUIDES["i2v"].with_negative is False
    for kind in EXPECTED_KINDS - {"i2v"}:
        assert llm.KIND_GUIDES[kind].with_negative is True


def test_catalog_has_two_llm_entries() -> None:
    """カタログに prompt_llm が2件(1.5B/3B)登録されている。"""
    ids = {entry.id for entry in llm.llm_entries()}
    assert ids == {"qwen2.5-1.5b-instruct-gguf", "qwen2.5-3b-instruct-gguf"}


def test_sanitize_normalizes_whitespace_and_commas() -> None:
    assert llm._sanitize("a cat,,  masterpiece\n best quality ") == "a cat, masterpiece, best quality"
    assert llm._sanitize('  "1girl, solo"  ') == "1girl, solo"


def test_blocked_model_is_not_started(tmp_path: Path) -> None:
    """削除処理中(block_server_for)のモデルは _ensure_server が起動を拒否する。

    削除↔プロンプト生成の競合で、停止後・ファイル削除前の隙に同一モデルのサーバが再起動し、
    GGUF を掴んで削除を失敗(=痕跡が残る)させる事象を防ぐガードを固定する。
    """
    entry = next(e for e in llm.llm_entries() if e.id == "qwen2.5-1.5b-instruct-gguf")
    settings = Settings(data_dir=tmp_path)
    llm.block_server_for(entry.id)
    try:
        # 起動禁止中は(ランタイム/GGUF 確認より前に)即 LlmError。実サーバは起動しない。
        with pytest.raises(llm.LlmError, match="削除処理中"):
            llm._ensure_server(settings, entry)
    finally:
        llm.unblock_server_for(entry.id)


def test_parse_valid_json_with_negative() -> None:
    out = llm._parse('{"prompt": "a cat", "negative_prompt": "lowres"}', with_negative=True)
    assert out == {"prompt": "a cat", "negative_prompt": "lowres"}


def test_parse_without_negative_ignores_negative() -> None:
    out = llm._parse('{"prompt": "slow zoom in", "negative_prompt": "x"}', with_negative=False)
    assert out == {"prompt": "slow zoom in", "negative_prompt": ""}


def test_parse_non_json_falls_back_to_prompt() -> None:
    out = llm._parse("a cat, masterpiece", with_negative=True)
    assert out["prompt"] == "a cat, masterpiece"


def test_parse_strips_markdown_json_fence() -> None:
    """```json ... ``` で囲まれても JSON を取り出す(実機 qwen で観測した崩れの回帰防止)。

    フェンス除去に失敗すると、生の ```json {...}``` テキストがそのまま prompt に採用され、
    negative が空になる(SDXL/SD1.5 の最多ケースで壊れたプロンプトになっていた)。
    """
    content = '```json\n{"prompt": "RAW photo, a cat", "negative_prompt": "lowres, blurry"}\n```'
    out = llm._parse(content, with_negative=True)
    assert out == {"prompt": "RAW photo, a cat", "negative_prompt": "lowres, blurry"}


def test_parse_tolerates_trailing_comma() -> None:
    """末尾カンマ付きの不正 JSON でも解釈できる。"""
    out = llm._parse('{"prompt": "a cat",}', with_negative=False)
    assert out["prompt"] == "a cat"


def test_parse_extracts_json_with_surrounding_text() -> None:
    """前後に地の文が付いても最初の{〜最後の}を取り出す。"""
    content = 'Here you go:\n{"prompt": "a dog", "negative_prompt": "lowres"}\nHope it helps!'
    out = llm._parse(content, with_negative=True)
    assert out == {"prompt": "a dog", "negative_prompt": "lowres"}


def test_parse_empty_raises() -> None:
    with pytest.raises(llm.LlmError):
        llm._parse('{"prompt": ""}', with_negative=True)


def test_parse_non_string_prompt_is_rejected() -> None:
    """prompt が配列/オブジェクト等の非文字列なら repr 化(str())せず空扱い→空で LlmError にすること。

    以前は str(['a','b']) → "['a', 'b']" のような Python repr がそのまま画像生成プロンプトへ渡っていた。
    """
    with pytest.raises(llm.LlmError):
        llm._parse('{"prompt": ["a", "b"]}', with_negative=False)
    with pytest.raises(llm.LlmError):
        llm._parse('{"prompt": {"x": 1}}', with_negative=True)


def test_parse_non_string_negative_becomes_empty() -> None:
    """negative_prompt が非文字列でも repr 化せず空にすること(prompt は正常に返す)。"""
    out = llm._parse('{"prompt": "a cat", "negative_prompt": [1, 2]}', with_negative=True)
    assert out["prompt"] == "a cat"
    assert out["negative_prompt"] == ""


def test_selected_persistence_roundtrip(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    assert llm.read_selected(settings) is None
    llm.write_selected(settings, "qwen2.5-3b-instruct-gguf")
    assert llm.read_selected(settings) == "qwen2.5-3b-instruct-gguf"


def test_write_selected_is_atomic_no_tmp_left(tmp_path: Path) -> None:
    """write_selected は tmp+os.replace で原子的に確定し、一時ファイルを残さない(破損防止)。"""
    settings = Settings(data_dir=tmp_path)
    llm.write_selected(settings, "qwen2.5-1.5b-instruct-gguf")
    assert list(settings.llm_config_file.parent.glob("*.tmp")) == []
    # 上書きも読める(直近の値を反映)。
    llm.write_selected(settings, "qwen2.5-3b-instruct-gguf")
    assert llm.read_selected(settings) == "qwen2.5-3b-instruct-gguf"
    assert list(settings.llm_config_file.parent.glob("*.tmp")) == []


def test_write_selected_atomicity_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """os.replace 失敗時: 既存の選択は無傷で読め、書込済み .tmp も残さない(原子性の回帰検出)。

    直接 write_text 実装へ戻すと os.replace を呼ばず OSError が発生しないため、本テストは失敗する。
    """
    settings = Settings(data_dir=tmp_path)
    llm.write_selected(settings, "qwen2.5-1.5b-instruct-gguf")

    def _boom(src: object, dst: object) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError):
        llm.write_selected(settings, "qwen2.5-3b-instruct-gguf")

    # 既存の選択は壊れず読める(原子性)。失敗時に .tmp を残さない。
    assert llm.read_selected(settings) == "qwen2.5-1.5b-instruct-gguf"
    assert list(settings.llm_config_file.parent.glob("*.tmp")) == []


def test_terminate_proc_escalates_to_kill_and_swallows_timeout() -> None:
    """terminate で終わらない(wait が TimeoutExpired)場合、kill へ昇格し例外を呼出側へ漏らさない。

    post-kill の wait(5) の TimeoutExpired 抑止を戻すと、_terminate_proc が送出して本テストが失敗する。
    """
    events: list[str] = []

    class _StubbornProc:
        def poll(self) -> None:
            return None  # 稼働中

        def terminate(self) -> None:
            events.append("terminate")

        def wait(self, *args: object, **kwargs: object) -> int:
            events.append("wait")
            raise subprocess.TimeoutExpired(cmd="llama-server", timeout=10)

        def kill(self) -> None:
            events.append("kill")

    # 例外を送出しないこと(送出すると呼出側の log.close()/LlmError が隠れる)。
    llm._terminate_proc(cast("subprocess.Popen[bytes]", _StubbornProc()))
    assert events[0] == "terminate"
    assert "kill" in events


def _install_model(settings: Settings, model_id: str) -> None:
    """指定LLMの GGUF が存在する状態を作る(中身はダミー)。"""
    entry = next(e for e in llm.llm_entries() if e.id == model_id)
    path = llm.model_path(settings, entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"dummy")


def test_selected_entry_resolution(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    assert llm.selected_entry(settings) is None  # 未導入

    _install_model(settings, "qwen2.5-1.5b-instruct-gguf")
    resolved = llm.selected_entry(settings)
    assert resolved is not None and resolved.id == "qwen2.5-1.5b-instruct-gguf"

    # 3B を選択しても未導入なら導入済みの 1.5B が使われる。
    llm.write_selected(settings, "qwen2.5-3b-instruct-gguf")
    resolved = llm.selected_entry(settings)
    assert resolved is not None and resolved.id == "qwen2.5-1.5b-instruct-gguf"

    _install_model(settings, "qwen2.5-3b-instruct-gguf")
    resolved = llm.selected_entry(settings)
    assert resolved is not None and resolved.id == "qwen2.5-3b-instruct-gguf"


def test_runtime_available_detects_binary(tmp_path: Path) -> None:
    """llama-server.exe の有無で runtime_available が決まる。"""
    settings = Settings(data_dir=tmp_path)
    assert llm.runtime_available(settings) is False
    exe = settings.llamacpp_dir / "llama-server.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"x")
    assert llm.runtime_available(settings) is True


def _mock_ready(monkeypatch: pytest.MonkeyPatch, content: str) -> None:
    """ランタイム導入済み＋サーバ確保＋HTTP応答をモックする。"""
    monkeypatch.setattr(llm, "runtime_available", lambda _s: True)
    monkeypatch.setattr(llm, "_ensure_server", lambda _s, _e: "http://127.0.0.1:8799")
    monkeypatch.setattr(llm, "_chat_completion", lambda _url, _msgs: content)


def test_generate_prompt_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(data_dir=tmp_path)
    _install_model(settings, "qwen2.5-1.5b-instruct-gguf")
    _mock_ready(monkeypatch, '{"prompt": "a cat, masterpiece", "negative_prompt": "lowres, blurry"}')
    out = llm.generate_prompt(settings, "text2img", "猫の絵")
    assert out == {"prompt": "a cat, masterpiece", "negative_prompt": "lowres, blurry"}


def test_generate_prompt_i2v_has_no_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_dir=tmp_path)
    _install_model(settings, "qwen2.5-1.5b-instruct-gguf")
    _mock_ready(monkeypatch, '{"prompt": "slow camera push-in"}')
    out = llm.generate_prompt(settings, "i2v", "ゆっくりズーム")
    assert out == {"prompt": "slow camera push-in", "negative_prompt": ""}


def test_generate_prompt_flux_family_drops_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FLUX 族(text2img)は cfg=1 で negative を無視するため、生成しても捨てて返さない。"""
    settings = Settings(data_dir=tmp_path)
    _install_model(settings, "qwen2.5-1.5b-instruct-gguf")
    # モデルが negative を返しても、FLUX では with_negative=False のため空になる。
    _mock_ready(monkeypatch, '{"prompt": "a serene lake at dawn", "negative_prompt": "lowres"}')
    out = llm.generate_prompt(settings, "text2img", "夜明けの湖", family="FLUX.1")
    assert out == {"prompt": "a serene lake at dawn", "negative_prompt": ""}


def test_generate_prompt_sdxl_family_keeps_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SDXL 族(既定)は negative を生成・返却する(family 未指定時も同じ扱い)。"""
    settings = Settings(data_dir=tmp_path)
    _install_model(settings, "qwen2.5-1.5b-instruct-gguf")
    _mock_ready(monkeypatch, '{"prompt": "a cat, masterpiece", "negative_prompt": "lowres, blurry"}')
    out = llm.generate_prompt(settings, "text2img", "猫", family="SDXL")
    assert out["negative_prompt"] == "lowres, blurry"


def test_is_natural_language_family() -> None:
    """FLUX/Z-Image のみ自然言語族と判定される(大小・表記ゆれ許容)。"""
    assert llm._is_natural_language_family("FLUX.1") is True
    assert llm._is_natural_language_family("flux") is True
    assert llm._is_natural_language_family("Z-Image") is True
    assert llm._is_natural_language_family("SDXL") is False
    assert llm._is_natural_language_family("SD1.5") is False
    assert llm._is_natural_language_family("") is False


def test_build_messages_natural_uses_prose_and_no_negative() -> None:
    """自然言語モードは自然文ベース・タグ不使用・例に negative を含まない・prose例を使う。"""
    guide = llm.KIND_GUIDES["text2img"]
    msgs = llm._build_messages(guide, "猫", natural=True, with_negative=False)
    system = msgs[0]["content"]
    assert "natural" in system.lower()
    assert "Danbooru" not in system
    example = json.loads(msgs[2]["content"])
    assert "negative_prompt" not in example
    assert example["prompt"] == guide.natural_example_prompt


def test_build_messages_tags_uses_danbooru_and_negative() -> None:
    """タグモードは Danbooru タグ指示・例に negative を含む・タグ例を使う。"""
    guide = llm.KIND_GUIDES["text2img"]
    msgs = llm._build_messages(guide, "猫", natural=False, with_negative=True)
    system = msgs[0]["content"]
    assert "Danbooru" in system
    example = json.loads(msgs[2]["content"])
    assert "negative_prompt" in example
    assert example["prompt"] == guide.example_prompt


def test_generate_prompt_translate_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(data_dir=tmp_path)
    _install_model(settings, "qwen2.5-1.5b-instruct-gguf")
    _mock_ready(monkeypatch, '{"prompt": "a girl at sunset"}')
    out = llm.generate_prompt(settings, "text2img", "夕暮れの少女", mode="translate")
    assert out == {"prompt": "a girl at sunset", "negative_prompt": ""}


def test_generate_prompt_refine_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(data_dir=tmp_path)
    _install_model(settings, "qwen2.5-1.5b-instruct-gguf")
    _mock_ready(monkeypatch, '{"prompt": "a fluffy cat on a cozy sofa, detailed"}')
    out = llm.generate_prompt(settings, "text2img", "a cat on a sofa", mode="refine")
    assert out["negative_prompt"] == ""
    assert "cat" in out["prompt"]


def test_generate_prompt_rejects_unknown_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_dir=tmp_path)
    _install_model(settings, "qwen2.5-1.5b-instruct-gguf")
    _mock_ready(monkeypatch, "{}")
    with pytest.raises(llm.LlmError):
        llm.generate_prompt(settings, "text2img", "x", mode="bogus")


def test_generate_prompt_requires_installed_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_dir=tmp_path)  # 未導入
    monkeypatch.setattr(llm, "runtime_available", lambda _s: True)
    with pytest.raises(llm.LlmError):
        llm.generate_prompt(settings, "text2img", "猫")


def test_generate_prompt_rejects_unknown_kind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(data_dir=tmp_path)
    _install_model(settings, "qwen2.5-1.5b-instruct-gguf")
    monkeypatch.setattr(llm, "runtime_available", lambda _s: True)
    with pytest.raises(llm.LlmError):
        llm.generate_prompt(settings, "unknown", "猫")


def test_generate_prompt_wraps_generation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """生成本体(HTTP)の失敗は LlmError へ変換される(API層で422になる)。"""

    def _raise(_url: str, _msgs: object) -> str:
        raise httpx.ConnectError("boom")

    settings = Settings(data_dir=tmp_path)
    _install_model(settings, "qwen2.5-1.5b-instruct-gguf")
    monkeypatch.setattr(llm, "runtime_available", lambda _s: True)
    monkeypatch.setattr(llm, "_ensure_server", lambda _s, _e: "http://127.0.0.1:8799")
    monkeypatch.setattr(llm, "_chat_completion", _raise)
    with pytest.raises(llm.LlmError):
        llm.generate_prompt(settings, "text2img", "猫")


def test_runtime_installer_state_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installer = llm_runtime.LlmRuntimeInstaller(Settings(data_dir=tmp_path))
    monkeypatch.setattr(llm_runtime, "runtime_available", lambda _s: True)
    assert installer.state is llm_runtime.RuntimeState.available


def test_runtime_installer_state_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    installer = llm_runtime.LlmRuntimeInstaller(Settings(data_dir=tmp_path))
    monkeypatch.setattr(llm_runtime, "runtime_available", lambda _s: False)
    assert installer.state is llm_runtime.RuntimeState.absent
