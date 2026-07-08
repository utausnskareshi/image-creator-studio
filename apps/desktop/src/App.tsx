import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

import { api } from "./lib/api";
import { BusyContext } from "./lib/busyContext";
import type { EngineRunning, ModelStatus, SystemInfo } from "./lib/types";
import {
  GENERATION_VIEW_KEYS,
  hasRequiredModels,
  indexInstalled,
  isViewAvailable,
  unavailableHint,
  UTILITY_VIEW_KEYS,
  VIEWS,
  type ViewKey,
} from "./lib/viewModels";
import { BackgroundView } from "./views/BackgroundView";
import { FaceView } from "./views/FaceView";
import { FilesView } from "./views/FilesView";
import { FlipbookView } from "./views/FlipbookView";
import { GenerateView } from "./views/GenerateView";
import { HelpView } from "./views/HelpView";
import { ImageToImageView } from "./views/ImageToImageView";
import { InpaintView } from "./views/InpaintView";
import { ModelsView } from "./views/ModelsView";
import { PoseView } from "./views/PoseView";
import { SettingsView } from "./views/SettingsView";
import { UpscaleView } from "./views/UpscaleView";
import { VideoView } from "./views/VideoView";
import "./App.css";

/** backend への接続状態。 */
type BackendState = "connecting" | "ready" | "error";

/** Rust から通知される backend 準備状態(phase と表示メッセージ)。 */
type SetupStatus = { phase: string; message: string };

function App() {
  const [backend, setBackend] = useState<BackendState>("connecting");
  const [sysInfo, setSysInfo] = useState<SystemInfo | null>(null);
  // インストール済みを含む全モデル一覧(画面の利用可否判定の元データ)。null=未取得。
  const [models, setModels] = useState<ModelStatus[] | null>(null);
  // エンジン(ComfyUI)の稼働状態。生成系画面はAPI応答可能なときのみ表示できる。
  const [running, setRunning] = useState<EngineRunning | null>(null);
  // 表示中の画面。null=初期画面が未決定(モデル取得後に決定する)。
  const [view, setView] = useState<ViewKey | null>(null);
  // 生成系画面が実行中か(生成中はナビゲーションを無効化し、画面切り替えを防ぐ)。
  const [busy, setBusy] = useState(false);
  // backend 準備状態(初回セットアップの venv 構築など)。null=通常起動で未通知。
  const [setup, setSetup] = useState<SetupStatus | null>(null);
  // 接続待ちが一定時間を超えたか(イベント取りこぼし時もセットアップ表示へ切り替える保険)。
  const [connectingLong, setConnectingLong] = useState(false);
  // health ポーリングの試行回数と、初回venv構築中フラグ(構築中は打ち切りを延ばす)、
  // および確定失敗でポーリングを止めるフラグ。
  const attemptsRef = useRef(0);
  const setupActiveRef = useRef(false);
  const haltRef = useRef(false);
  // ポーリング再開トリガ。打ち切り後に進捗イベントで復帰させるため、bump で poll useEffect を再実行する。
  const [pollNonce, setPollNonce] = useState(0);
  // イベント購読(初回のみ)のクロージャから現在の backend 状態を参照するためのミラー。
  const backendRef = useRef<BackendState>("connecting");
  useEffect(() => {
    backendRef.current = backend;
  }, [backend]);
  // backend-status イベントを1件でも受信したか。初回の backend_status 取得(取りこぼし補完)を、
  // イベントが流れている場合は適用しないためのフラグ(下記の到着順レース対策)。
  const statusEventSeenRef = useRef(false);

  // backend 準備状態イベントを購読する(Rust 側のブートストラップ進捗/失敗の通知)。
  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    const apply = (payload: SetupStatus): void => {
      setSetup(payload);
      if (payload.phase === "error") {
        // 構築/起動の確定失敗。ポーリングを止めて即エラー表示する。
        haltRef.current = true;
        setBackend("error");
      } else {
        // 進捗があればカウンタをリセットして待ち続ける。
        attemptsRef.current = 0;
        // 長時間かかる処理(初回venv構築=数分・更新時のwheel再導入)のみ打ち切り上限を延ばす。
        // starting(通常起動)は既定の60sで十分。
        if (
          payload.phase === "building-venv" ||
          payload.phase === "installing-backend" ||
          payload.phase === "updating-backend"
        ) {
          setupActiveRef.current = true;
        }
        // ポーリングが既に打ち切られていても、進捗イベントを機に再開する。依存DLが打ち切り上限を
        // 超えて一旦 error になった後に starting 等が届く場合でも、起動完了を取りこぼさない。
        if (backendRef.current === "error") {
          haltRef.current = false;
          // 復帰中はセットアップ全画面を維持する。connectingLong は error 化で false に戻って
          // いるため、これを立てないと復帰〜接続完了(最大4秒)の間メインシェルがフラッシュする。
          setConnectingLong(true);
          setBackend("connecting");
          setPollNonce((n) => n + 1);
        }
      }
    };
    void listen<SetupStatus>("backend-status", (event) => {
      statusEventSeenRef.current = true;
      apply(event.payload);
    }).then((fn) => {
      // 購読確立前にアンマウントされた場合は即解除する。
      if (disposed) {
        fn();
      } else {
        unlisten = fn;
      }
    });
    // リスナー登録前に emit された状態を補完する。特に更新時の updating-backend は起動直後
    // (~200ms)に1回だけ発火するため、購読だけでは高確率で取りこぼし、打ち切り上限が延長されずに
    // 60秒超の更新で偽エラー表示になる。Rust 側が保持する直近状態を取得して同じ処理に通す。
    // ただしイベントを既に受信している場合は適用しない。invoke 応答とイベントは別チャネルで到着順が
    // 保証されず、新しいイベント適用後に(コマンド実行時点の)古い状態が届いて巻き戻る/error からの
    // 誤復帰を起こしうるため、本 invoke は「イベントを一度も受信していない取りこぼし時のみ」の補完に限定する。
    void invoke<SetupStatus | null>("backend_status")
      .then((current) => {
        if (!disposed && current && !statusEventSeenRef.current) {
          apply(current);
        }
      })
      .catch(() => {
        // コマンド未実装(旧バイナリ)等でも起動フローは継続する(従来どおりイベント頼み)。
      });
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  // backend の起動完了を待つ。通常は最大60秒、初回セットアップ(venv構築)中は最大~10分待つ。
  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const poll = async (): Promise<void> => {
      try {
        await api.health();
        if (!cancelled) {
          setBackend("ready");
        }
      } catch {
        // 確定失敗(error イベント受信)後は再試行しない。
        if (cancelled || haltRef.current) {
          return;
        }
        attemptsRef.current += 1;
        // 初回セットアップ(依存DL・構築)中は時間がかかるため、打ち切り上限を延ばす。
        const cap = setupActiveRef.current ? 600 : 60;
        if (attemptsRef.current > cap) {
          setBackend("error");
          return;
        }
        timer = setTimeout(() => void poll(), 1000);
      }
    };

    void poll();
    return () => {
      // アンマウント時(および pollNonce 更新での再実行時)に進行中のリトライタイマーを確実に破棄する。
      cancelled = true;
      if (timer !== undefined) {
        clearTimeout(timer);
      }
    };
  }, [pollNonce]);

  // 接続待ちが4秒を超えたら、イベント取りこぼし時でもセットアップ表示へ切り替える。
  useEffect(() => {
    if (backend !== "connecting") {
      setConnectingLong(false);
      return;
    }
    const timer = setTimeout(() => setConnectingLong(true), 4000);
    return () => clearTimeout(timer);
  }, [backend]);

  // 各定期取得は世代トークンで整流化する。3秒間隔だが応答は最大8秒(running)かかりうるため、同種
  // リクエストが多重発火して到着順が逆転すると、古い応答が新しい値/失敗カウンタを上書きしうる。await
  // 直前に世代を発番し、解決時に最新世代でなければ結果を破棄する(on-demand の取得も最新が勝つ)。
  const sysGenRef = useRef(0);
  const modelsGenRef = useRef(0);
  const runningGenRef = useRef(0);

  // システム情報(VRAM含む)を取得する。
  const refreshSys = useCallback(async (): Promise<void> => {
    const gen = ++sysGenRef.current;
    try {
      const info = await api.systemInfo();
      if (gen === sysGenRef.current) {
        setSysInfo(info);
      }
    } catch {
      // 一時的な取得失敗は無視し、次の間隔で再取得する。
    }
  }, []);

  // インストール済みモデル一覧を取得する(画面の利用可否に反映)。
  const refreshModels = useCallback(async (): Promise<void> => {
    const gen = ++modelsGenRef.current;
    try {
      const list = await api.models.list();
      if (gen === modelsGenRef.current) {
        setModels(list);
      }
    } catch {
      // 一時的な取得失敗は無視し、次の間隔で再取得する。
    }
  }, []);

  // エンジン(ComfyUI)の稼働状態を取得する。失敗時は直前の値を保持する。
  // ただし連続失敗が続く場合は backend 恒久ダウンとみなし running=null へ落とす(下記)。
  const runningFailRef = useRef(0);
  const refreshRunning = useCallback(async (): Promise<void> => {
    const gen = ++runningGenRef.current;
    try {
      const next = await api.engine.running();
      if (gen !== runningGenRef.current) {
        return; // 後発リクエストが発番済み → 古い応答は破棄(値・失敗カウンタを上書きしない)
      }
      runningFailRef.current = 0;
      setRunning(next);
    } catch {
      if (gen !== runningGenRef.current) {
        return;
      }
      // 一過性の失敗は直前値を保持(チラつき防止)。ただし連続失敗が閾値を超えたら backend プロセスの
      // 恒久ダウン(クラッシュ/強制終了)とみなし running=null(ヘッダ「エンジン確認中…」)へ落とす。
      // 最後の成功値(api_ready=true)のまま「エンジン稼働中」を表示し続ける誤解を防ぐ。
      runningFailRef.current += 1;
      if (runningFailRef.current >= 3) {
        setRunning(null);
      }
    }
  }, []);

  // backend 準備完了後、システム情報・モデル一覧・エンジン状態を定期取得する。
  useEffect(() => {
    if (backend !== "ready") {
      return;
    }
    void refreshSys();
    void refreshModels();
    void refreshRunning();
    const id = setInterval(() => {
      void refreshSys();
      void refreshModels();
      void refreshRunning();
    }, 3000);
    return () => clearInterval(id);
  }, [backend, refreshSys, refreshModels, refreshRunning]);

  // 導入済みモデルの判定インデックス(種別・具体ID・種別×族)。画面の利用可否判定に使う。
  const idx = useMemo(() => indexInstalled(models ?? []), [models]);
  // 生成系画面への「入場可否」は API 応答可能(api_ready)を厳格に要求する。
  // process_alive だけ(=起動中)ではヘッダ「エンジン起動中…」の通り ComfyUI API が未応答で、
  // 入っても生成投入に失敗する。現在画面からの「退避」はモデル要件のみで判定し(hasRequiredModels)
  // エンジン状態に依存しないため、エンジンの一過性ダウンで作業中画面から追い出されることはない。
  const apiReady = running?.api_ready === true;

  // 初期画面の決定と、利用不可になった画面からの退避。
  // - モデル取得前(null)は何もしない。
  // - 既に画面選択済みなら「必要モデルが無くなった時」のみ退避する(エンジン一過性ダウンでは退避しない)。
  // - 未選択(初回)はエンジン状態も加味し、未起動なら「設定」を初期表示する。
  useEffect(() => {
    if (models === null) {
      return;
    }
    setView((current) => {
      // 生成中は実行中画面を維持する(自動退避による生成ジョブの中断・結果取りこぼしを防ぐ)。
      if (busy && current !== null) {
        return current;
      }
      if (current !== null) {
        if (hasRequiredModels(current, idx)) {
          return current;
        }
        if (!models.some((m) => m.installed)) {
          return "settings";
        }
        // 生成系が1つも満たせない場合は、常時利用可能な files(生成物の確認)へ退避する。
        return GENERATION_VIEW_KEYS.find((k) => hasRequiredModels(k, idx)) ?? "files";
      }
      if (!models.some((m) => m.installed)) {
        return "settings";
      }
      return GENERATION_VIEW_KEYS.find((k) => isViewAvailable(k, idx, apiReady)) ?? "settings";
    });
  }, [models, idx, apiReady, busy]);

  // 全画面案内を出す条件:
  // - error: 構築/起動の失敗、またはポーリング打ち切り。
  // - connecting かつ 長時間処理中(初回venv構築=数分/更新時のwheel再導入): セットアップ進捗を表示。
  // - connecting かつ 4秒超過: 取りこぼし/遅延時の保険(通常起動が速ければ従来のシェルを維持)。
  const isLongSetup =
    setup?.phase === "building-venv" ||
    setup?.phase === "installing-backend" ||
    setup?.phase === "updating-backend";
  if (backend === "error" || (backend === "connecting" && (isLongSetup || connectingLong))) {
    return <SetupScreen backend={backend} setup={setup} />;
  }

  return (
    <BusyContext.Provider value={setBusy}>
    <div className="app">
      <Header backend={backend} running={running} sysInfo={sysInfo} />
      <div className="body">
        <nav className="sidebar">
          {VIEWS.map((n, i) => {
            const isActive = view === n.key;
            const available = isViewAvailable(n.key, idx, apiReady);
            // 生成中は実行中の画面以外への切り替えを禁止する(生成ジョブの中断/取り違え防止)。
            const lockedByBusy = busy && !isActive;
            const disabled = !available || lockedByBusy;
            // 表示中の画面(active)は、エンジン一過性ダウンで disabled でもバッジ/ヒントを出さない
            // (退避はモデル欠如時のみ行うため、表示中画面に「要:」が出る不整合を避ける)。
            const missing =
              !available && !isActive ? unavailableHint(n.key, idx, apiReady) : "";
            const title = lockedByBusy
              ? "生成中は画面を切り替えできません"
              : missing
                ? `この画面を使うには次が必要です: ${missing}`
                : n.desc;
            // 生成系画面と、常時有効なユーティリティ群(ファイル/モデル管理/設定)の境界に区切り線を出す。
            const showDivider =
              i > 0 &&
              UTILITY_VIEW_KEYS.includes(n.key) &&
              !UTILITY_VIEW_KEYS.includes(VIEWS[i - 1].key);
            return (
              <Fragment key={n.key}>
                {showDivider && <div className="nav-divider" aria-hidden="true" />}
                <button
                  className={`nav-item${isActive ? " active" : ""}`}
                  onClick={() => {
                    if (!disabled) {
                      setView(n.key);
                    }
                  }}
                  type="button"
                  disabled={disabled}
                  title={title}
                >
                  <span className="nav-icon">{n.icon}</span>
                  <span className="nav-label">{n.label}</span>
                  {missing && <span className="nav-req">要: {missing}</span>}
                </button>
              </Fragment>
            );
          })}
        </nav>
        <main className="main">
          {view === null ? (
            <div className="view">
              <p className="view-desc">読み込み中…</p>
            </div>
          ) : view === "files" ? (
            <FilesView />
          ) : view === "generate" ? (
            <GenerateView />
          ) : view === "img2img" ? (
            <ImageToImageView />
          ) : view === "i2v" ? (
            <VideoView />
          ) : view === "pose" ? (
            <PoseView />
          ) : view === "face" ? (
            <FaceView />
          ) : view === "upscale" ? (
            <UpscaleView />
          ) : view === "inpaint" ? (
            <InpaintView />
          ) : view === "removebg" ? (
            <BackgroundView />
          ) : view === "flipbook" ? (
            <FlipbookView />
          ) : view === "models" ? (
            <ModelsView models={models} onRefresh={refreshModels} />
          ) : view === "settings" ? (
            <SettingsView sysInfo={sysInfo} running={running} onRefreshRunning={refreshRunning} />
          ) : (
            <HelpView />
          )}
        </main>
      </div>
    </div>
    </BusyContext.Provider>
  );
}

/** 初回セットアップ(backend-venv 構築)や接続失敗を全画面で案内する。 */
function SetupScreen({
  backend,
  setup,
}: {
  backend: BackendState;
  setup: SetupStatus | null;
}) {
  const isError = backend === "error";
  // 初回venv構築中(数分)・アプリ更新中・通常起動(数秒)でタイトル・補足を切り替える。
  const isFirstRunBuild =
    setup?.phase === "building-venv" || setup?.phase === "installing-backend";
  const isUpdating = setup?.phase === "updating-backend";
  const title = isError
    ? "起動できませんでした"
    : isUpdating
      ? "アプリを更新しています…"
      : isFirstRunBuild
        ? "初回セットアップ中"
        : "起動しています…";
  // メッセージ選択:
  // - エラー時は Rust の error イベントの文言のみ採用する。ポーリング打ち切りによる error では
  //   setup に「構築中」等の進捗メッセージが残っているため、それを流用すると矛盾するので使わない。
  // - 非エラー時は Rust の進捗文言を優先し、無ければ既定文言。
  const errorMessage =
    setup?.phase === "error"
      ? setup.message
      : "バックエンドに接続できませんでした。ネットワーク接続を確認のうえ、アプリを再起動してください。";
  const message = isError ? errorMessage : (setup?.message ?? "バックエンドの準備をしています…");
  return (
    <div className="setup-screen">
      <div className="setup-card">
        <div className="brand">
          <span className="brand-mark">◆</span> Image Creator Studio
        </div>
        {!isError && <div className="setup-spinner" aria-hidden="true" />}
        <h2 className={`setup-title${isError ? " error" : ""}`}>{title}</h2>
        <p className="setup-message">{message}</p>
        {!isError && isFirstRunBuild && (
          <p className="setup-hint">
            初回起動時は実行環境の構築のためネットワークからダウンロードします。数分かかることがあります。
          </p>
        )}
      </div>
    </div>
  );
}

/** 上部ヘッダー(ブランド名・接続状態・VRAMゲージ)。 */
function Header({
  backend,
  running,
  sysInfo,
}: {
  backend: BackendState;
  running: EngineRunning | null;
  sysInfo: SystemInfo | null;
}) {
  const gpu = sysInfo?.gpus[0];
  const usedPct = gpu && gpu.total_mib > 0 ? Math.round((gpu.used_mib / gpu.total_mib) * 100) : 0;
  // ヘッダの状態表示は backend 接続だけでなく ComfyUI エンジンの稼働状態を反映する。
  let statusText: string;
  let statusClass: string;
  if (backend === "error") {
    statusText = "未接続";
    statusClass = "error";
  } else if (backend === "connecting") {
    statusText = "接続中…";
    statusClass = "connecting";
  } else if (running === null) {
    statusText = "エンジン確認中…";
    statusClass = "connecting";
  } else if (running.api_ready) {
    statusText = "エンジン稼働中";
    statusClass = "ready";
  } else if (running.process_alive) {
    statusText = "エンジン起動中…";
    statusClass = "connecting";
  } else {
    statusText = "エンジン停止中";
    statusClass = "";
  }

  return (
    <header className="header">
      <div className="brand">
        <span className="brand-mark">◆</span> Image Creator Studio
      </div>
      <div className="status">
        <span className={`dot ${statusClass}`} />
        <span className="status-text">{statusText}</span>
        {gpu && (
          <div className="vram" title={`${gpu.name} VRAM使用率 ${usedPct}%`}>
            <span className="vram-name">{gpu.name}</span>
            <div className="vram-bar">
              <div className="vram-fill" style={{ width: `${usedPct}%` }} />
            </div>
            <span className="vram-text">
              {gpu.used_mib} / {gpu.total_mib} MiB
            </span>
          </div>
        )}
      </div>
    </header>
  );
}

export default App;
