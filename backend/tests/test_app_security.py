"""app.py のローカル専用ガード(Host/Origin 検証)のテスト。

ローカル専用APIを外部Webページ(DNSリバインディング/クロスオリジンCSRF)から保護するため、
Host ヘッダを 127.0.0.1/localhost に限定し、許可外 Origin の要求を拒否することを検証する。

create_app() の lifespan は with を使わないため起動せず、seed 等の副作用は発生しない。
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from ics_backend.app import create_app


def _client() -> TestClient:
    return TestClient(create_app())


def test_default_host_allowed() -> None:
    """TestClient 既定の Host(testserver)・Origin なしは許可され /health は 200。"""
    res = _client().get("/health")
    assert res.status_code == 200


def test_rejects_untrusted_host() -> None:
    """攻撃者ドメインの Host(DNSリバインディング相当)は 400 で拒否する。"""
    res = _client().get("/health", headers={"host": "evil.example.com"})
    assert res.status_code == 400


def test_rejects_cross_origin_request() -> None:
    """許可外 Origin(外部ページからのクロスオリジン要求)は 403 で拒否する。"""
    res = _client().get("/health", headers={"origin": "http://evil.example.com"})
    assert res.status_code == 403


def test_allows_known_origin() -> None:
    """アプリ/開発フロントの許可オリジンは通す。"""
    res = _client().get("/health", headers={"origin": "http://localhost:1420"})
    assert res.status_code == 200


def test_allows_same_origin() -> None:
    """自オリジン(バックエンド自身)からの要求は通す(/docs の Try it out の同一オリジンPOST等)。

    Chromium系は同一オリジンでも POST に Origin を付与するため、許可オリジン列挙のみだと
    403 になる。バックエンドの実ポート(既定8787)への同一オリジンを許可することを固定する。
    """
    res = _client().get("/health", headers={"origin": "http://127.0.0.1:8787"})
    assert res.status_code == 200


def test_rejects_testserver_origin() -> None:
    """Origin: http://testserver は 403 で拒否する(Host許可値を Origin へ流用しない)。

    testserver は TestClient の既定 Host としてのみ安全な値。Origin(=要求ページの掲載元)としては
    同一LANで単一ラベル名として詐称されうる(LLMNR/NBNS)ため、Origin 判定で許可してはならない。
    ホスト部一致で通すと外部ページからの副作用CSRFを許す退行になる(その固定)。
    """
    res = _client().get("/health", headers={"origin": "http://testserver"})
    assert res.status_code == 403


def test_rejects_other_localhost_port_origin() -> None:
    """同じ localhost でもバックエンド以外のポートの Origin は拒否する(別ローカルWebアプリ対策)。

    同一オリジン許可はスキーム+ホスト+ポートの完全一致に限る。localhost の別ポート(例: 別の
    ローカル開発サーバ)からのクロスオリジン副作用要求を通さないことを固定する。
    """
    res = _client().get("/health", headers={"origin": "http://localhost:3000"})
    assert res.status_code == 403
