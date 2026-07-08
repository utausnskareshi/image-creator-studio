# Image Creator Studio

VRAM 8GB クラスの Windows PC で、**ローカル**かつ**オフライン**（初回セットアップ後）で画像・動画を生成するデスクトップアプリです。推論エンジンとして [ComfyUI](https://github.com/comfyanonymous/ComfyUI) を内蔵し、モデルの導入から生成までを 1 つの GUI で完結できます。

- すべての実行環境・モデル・生成物・キャッシュ・ログは `%LOCALAPPDATA%\ImageCreatorStudio` 配下にのみ保存され、システムを汚しません。
- アンインストール時にこれらを（任意で）完全に削除でき、痕跡を残しません。

> ⚠️ 生成される画像・動画の利用にあたっては、各モデルのライセンスと商用可否、および各国の法令・第三者の権利を、利用者ご自身の責任でご確認ください。

## 主な機能

- **画像生成 (text-to-image)** / **画像変換 (img2img)**
- **動画生成** / **パラパラ動画 (flipbook)**
- **ポーズ指定** / **顔入れ替え** / **部分修正 (inpaint)**
- **アップスケール** / **背景除去**
- **モデル管理**: カタログからの導入・削除。対応画面・VRAM 目安・商用可否を表示
- **プロンプト補助**: ローカル LLM（llama.cpp）による日本語からのプロンプト生成
- **プリセット**: よく使う設定・作風をワンクリックで適用
- **高速化 LoRA 対応**: 選択時にステップ・CFG を自動調整（速度重視／画質重視を選択可能）

## 動作環境

- Windows 11 (x64)
- NVIDIA GPU（VRAM 8GB 以上を推奨）
- 空きディスク容量: モデルにより数 GB〜数十 GB
- 初回セットアップ時のみインターネット接続（ComfyUI 本体・ランタイム・選択したモデルを取得）

## インストール

1. [Releases](../../releases) から最新のインストーラ `Image Creator Studio_x.y.z_x64-setup.exe` をダウンロードします。
2. 実行してインストールします（インストール先は選択可能）。
3. 初回起動時に、内蔵 ComfyUI と Python ランタイムを自動でセットアップします（数分〜。ネットワーク接続が必要）。
4. 「モデル管理」から使用するモデルをダウンロードすると、各生成画面が使えるようになります。

## データの保存場所とアンインストール

- データルート: `%LOCALAPPDATA%\ImageCreatorStudio`（モデル・ComfyUI 本体・生成物・キャッシュ・ログ）
- アンインストーラの「アプリケーションデータを削除する」チェックで、上記データを残すか完全削除するかを選べます。
- 完全削除を選ぶと、レジストリ・WebView2 データを含め痕跡を残しません（チェックを外せばモデル等は保持し、再インストールで再利用できます）。

## ライセンス

本アプリ**本体のコード**は [MIT License](LICENSE) で提供します。

### 第三者コンポーネントについて

本アプリは、以下の第三者ソフトウェア・モデルを**リポジトリには同梱せず**、初回セットアップ時やモデル導入時に**利用者の環境へダウンロード**して利用します。それぞれ**元のライセンスが適用**されます。

| コンポーネント | 用途 | ライセンス |
| --- | --- | --- |
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | 推論エンジン（別プロセスで起動し HTTP 経由で制御） | GPL-3.0 |
| [PyTorch](https://pytorch.org/) 等 | ComfyUI の依存 | BSD-3-Clause 他 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp)（llama-server） | プロンプト生成 LLM ランタイム | MIT |
| [uv](https://github.com/astral-sh/uv)（Astral） | Python 環境構築 | Apache-2.0 / MIT |
| 各生成モデル（[Hugging Face](https://huggingface.co/) 等） | 画像・動画生成 | モデルごとに異なる |

- 生成モデルの**ライセンス・商用可否はアプリ内「モデル管理」に表示**します。利用者は各モデルの利用規約（特に商用利用条件）を自身で確認・遵守してください。
- ビルド時に利用する主な依存: [Tauri](https://tauri.app/)（MIT / Apache-2.0）、[React](https://react.dev/)（MIT）、[FastAPI](https://fastapi.tiangolo.com/)（MIT）等。各ライセンスに従います。

## ソースからのビルド（開発者向け）

前提: Windows 11 (x64) / Node.js 20+ / pnpm 10+ / Rust (stable)。Python は uv が自動取得するため個別インストール不要です。

```sh
pnpm install

# 開発起動（フロント + バックエンド）
pnpm --filter @ics/desktop tauri dev

# インストーラをビルド（dist/bundle/nsis に生成）
pnpm --filter @ics/desktop tauri build
```

テスト・検証:

```sh
# フロントエンド
pnpm --filter @ics/desktop test

# バックエンド（backend ディレクトリ）
cd backend
./.venv/Scripts/python.exe -m ruff check src tests
./.venv/Scripts/python.exe -m mypy src tests
./.venv/Scripts/python.exe -m pytest -q
```

構成の概要:

- `apps/desktop` — Tauri 2 + React 19 / TypeScript のデスクトップシェル
- `backend` — FastAPI 製オーケストレーション層（ComfyUI の管理・モデル管理・生成 API）
- `scripts/prepare-backend-bundle.ps1` — 配布用同梱物（uv・backend wheel）の準備
