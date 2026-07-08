"""生成サービスのドメイン例外。

API層(api/generate.py)で適切な HTTP ステータスへマップするために使う。
握りつぶさず、原因が分かるメッセージを添えて送出する方針。
"""

from __future__ import annotations


class InputValidationError(ValueError):
    """入力が制限(VRAM8GB上限など)に反する。API層で HTTP 422 にマップする。"""


class EngineBusyError(RuntimeError):
    """別の生成が実行中のため受け付けられない。API層で HTTP 409 にマップする。"""
