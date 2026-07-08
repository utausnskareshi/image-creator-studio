import { useCallback, useEffect, useRef, useState } from "react";

import { LlmManager } from "../components/LlmManager";
import { api } from "../lib/api";
import type { EngineRunning, EngineStatus, SystemInfo } from "../lib/types";

/** 設定画面。エンジン(ComfyUI)のセットアップ・起動/停止と、システム情報を表示する。 */
export function SettingsView({
  sysInfo,
  running,
  onRefreshRunning,
}: {
  sysInfo: SystemInfo | null;
  // 稼働状態(running)は App が一元管理する値を共有する。SettingsView 独自にポーリングすると、
  // エンジン起動後は /engine/running が ComfyUI への ping を伴い遅くなり、ポーリング間隔と重なって
  // 古い応答の破棄(reqId)で反映漏れが起き、起動中なのに「起動」ボタンへ戻る不具合が生じるため。
  running: EngineRunning | null;
  // 起動/停止の直後に App 側の running を即時更新するためのコールバック。
  onRefreshRunning: () => Promise<void>;
}) {
  // engine(構築状態/セットアップ進捗)は App が保持しないため、ここで status のみポーリングする。
  const [engine, setEngine] = useState<EngineStatus | null>(null);
  // 操作(セットアップ/起動/停止/低メモリ切替)のエラー。エンジン状態ポーリング(refreshEngine)では
  // クリアしない。2秒間隔の取得成功で操作エラーが即座に消え、ユーザーが読めなくなるのを防ぐため
  // (FilesView と同様に一覧/操作のエラーを分離する。ここでは状態取得失敗は非表示のため actionError のみ)。
  const [actionError, setActionError] = useState<string | null>(null);
  // 起動ボタン押下直後のラグ(プロセス生成前)を含む「起動処理中」フラグ。
  const [starting, setStarting] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [settingUp, setSettingUp] = useState(false);
  // 低メモリモード(ComfyUIに --cache-none を付与)。反映にはエンジン再起動が必要。
  const [lowMem, setLowMem] = useState(false);
  const [lowMemBusy, setLowMemBusy] = useState(false);
  // ユーザーがトグル操作したら、後から解決する初回取得の反映を無視する(古い値での上書き防止)。
  const lowMemTouchedRef = useRef(false);
  // アンマウント後の setState を抑止するためのフラグ。
  const cancelledRef = useRef(false);

  // エンジンの構築状態(セットアップ進捗)のみ取得する。running は App から prop で受け取る。
  // status は ping を伴わず高速なため、単純に最新成功値を反映すればよい(reqId 不要)。
  const refreshEngine = useCallback(async (): Promise<void> => {
    try {
      const status = await api.engine.status();
      if (cancelledRef.current) {
        return;
      }
      setEngine(status);
    } catch {
      // 一時的な取得失敗は画面に出さず、直前の状態を保つ。操作エラー(actionError)もここでは
      // クリアしない(成功のたびに操作エラーを消してしまわないため)。
    }
  }, []);

  useEffect(() => {
    cancelledRef.current = false;
    void refreshEngine();
    const id = setInterval(() => void refreshEngine(), 2000);
    return () => {
      cancelledRef.current = true;
      clearInterval(id);
    };
  }, [refreshEngine]);

  // 低メモリモードの現在値を初回取得する。
  useEffect(() => {
    let cancelled = false;
    void api.system
      .lowMemoryMode()
      .then((r) => {
        // トグル操作済みなら初回取得の(古い)値で上書きしない。
        if (!cancelled && !lowMemTouchedRef.current) setLowMem(r.enabled);
      })
      .catch(() => {
        // 取得失敗時は既定(無効)のまま表示する。
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleToggleLowMem = async (enabled: boolean): Promise<void> => {
    lowMemTouchedRef.current = true;
    setLowMemBusy(true);
    try {
      const r = await api.system.setLowMemoryMode(enabled);
      setLowMem(r.enabled);
      setActionError(null);
    } catch (e) {
      // 失敗時は初回取得の反映を再び許可する(トグルが確定していないため)。
      lowMemTouchedRef.current = false;
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setLowMemBusy(false);
    }
  };

  const handleSetup = async (): Promise<void> => {
    setSettingUp(true);
    try {
      await api.engine.setup();
      await refreshEngine();
      setActionError(null);
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setSettingUp(false);
    }
  };

  const handleStart = async (): Promise<void> => {
    setStarting(true);
    try {
      await api.engine.start();
      // プロセス生成直後の状態(process_alive=true)を App 側へ取り込み、ボタンを無効のまま保つ。
      await onRefreshRunning();
      setActionError(null);
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setStarting(false);
    }
  };

  const handleStop = async (): Promise<void> => {
    setStopping(true);
    try {
      await api.engine.stop();
      await onRefreshRunning();
      setActionError(null);
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setStopping(false);
    }
  };

  // エンジンの起動状態。クリック直後のラグ、または process_alive かつ API未応答(ComfyUI起動中)は「起動中」。
  const processAlive = running?.process_alive === true;
  const isStarting = starting || (processAlive && running?.api_ready !== true);

  return (
    <div className="view">
      <h1 className="view-title">⚙ 設定</h1>
      <p className="view-desc">エンジン(ComfyUI)のセットアップ・起動と、システム情報。</p>

      {actionError && <div className="card error">{actionError}</div>}

      <div className="card">
        <h2 className="card-title">エンジン (ComfyUI)</h2>
        {engine === null ? (
          <p className="view-desc">読み込み中…</p>
        ) : engine.ready ? (
          <>
            <p className="ok-text">セットアップ済み</p>
            <div className="row-gap">
              <button
                type="button"
                className="btn"
                onClick={() => void handleStart()}
                disabled={processAlive || starting}
              >
                {isStarting ? "起動中…" : "起動"}
              </button>
              <button
                type="button"
                className="btn danger"
                onClick={() => void handleStop()}
                disabled={!processAlive || stopping}
              >
                {stopping ? "停止中…" : "停止"}
              </button>
            </div>
            <ul className="kv">
              <li>
                <span>プロセス</span>
                <b>{running?.process_alive ? "稼働中" : "停止"}</b>
              </li>
              <li>
                <span>API応答</span>
                <b>{running?.api_ready ? "準備完了" : "未応答"}</b>
              </li>
            </ul>
          </>
        ) : (
          <>
            <p className="warn-text">
              エンジン未構築です。セットアップで ComfyUI と PyTorch を data フォルダ配下へ構築します(大容量ダウンロードあり)。
            </p>
            <button
              type="button"
              className="btn accent"
              onClick={() => void handleSetup()}
              disabled={engine.state === "running" || settingUp}
            >
              {engine.state === "running" || settingUp ? "セットアップ中…" : "エンジンをセットアップ"}
            </button>
            {engine.state === "running" && (
              <div className="setup-progress">
                <p>現在の手順: {engine.current_step ?? "-"}</p>
                <p>完了済み: {engine.completed_steps.join(", ") || "-"}</p>
              </div>
            )}
            {engine.error && <div className="card error">{engine.error}</div>}
          </>
        )}
      </div>

      <div className="card">
        <h2 className="card-title">低メモリモード</h2>
        <label className="field-check">
          <input
            type="checkbox"
            checked={lowMem}
            disabled={lowMemBusy}
            onChange={(e) => void handleToggleLowMem(e.target.checked)}
          />
          <span>低メモリモードを有効にする (VRAM8GB＋RAMが少ない環境向け)</span>
        </label>
        <p className="view-desc">
          ComfyUI に <code>--cache-none</code> を付与し、生成結果をRAMにキャッシュしません。RAM枯渇による
          スワップ/フリーズを避けられますが、モデルの再読み込みで生成はやや遅くなります。
          <b>変更の反映にはエンジンの再起動 (上の「停止」→「起動」) が必要です。</b>
        </p>
      </div>

      <LlmManager />

      {sysInfo && (
        <div className="card">
          <h2 className="card-title">システム情報</h2>
          <ul className="kv">
            <li>
              <span>OS</span>
              <b>{sysInfo.os}</b>
            </li>
            <li>
              <span>CPU 論理コア</span>
              <b>{sysInfo.cpu_count}</b>
            </li>
            <li>
              <span>RAM</span>
              <b>
                {sysInfo.ram_available_mib} / {sysInfo.ram_total_mib} MiB 空き
              </b>
            </li>
            {sysInfo.gpus.map((g) => (
              <li key={g.index}>
                <span>GPU{g.index}</span>
                <b>
                  {g.name} — VRAM {g.free_mib} / {g.total_mib} MiB 空き
                </b>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
