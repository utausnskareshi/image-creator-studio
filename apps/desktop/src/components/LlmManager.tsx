import { useCallback, useEffect, useRef, useState } from "react";

import { api } from "../lib/api";
import type { DownloadProgress, LlmStatus } from "../lib/types";

// 進捗ポーリングの連続失敗の上限(1秒間隔)。これを超えたら無限リトライ(UI凍結)を避け、権威的な
// active一覧(/models/downloads)で在否を確認してから継続/エラー表示/打ち切りを決める(ModelsView と同方針)。
const MAX_PROGRESS_POLL_FAILURES = 8;

/**
 * 設定画面のプロンプト生成AI(ローカルLLM)の管理カード。
 * - 2モデル(軽量/高品質)のダウンロード/削除を行う(DL/進捗/削除は既存のモデル管理APIを流用)。
 * - 導入済みモデルから「使用するモデル」を選択する(/llm/select で永続化)。
 * - ランタイム(llama.cpp)未導入時はその旨を表示する。
 */
export function LlmManager() {
  const [status, setStatus] = useState<LlmStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [progressMap, setProgressMap] = useState<Record<string, DownloadProgress>>({});
  const cancelledRef = useRef(false);
  // 同一モデルの二重ポーリングを防ぐ。
  const pollingRef = useRef<Set<string>>(new Set());

  const refresh = useCallback(async (): Promise<void> => {
    try {
      const next = await api.llm.status();
      if (!cancelledRef.current) {
        setStatus(next);
      }
    } catch {
      // 一時的な取得失敗は無視する。
    }
  }, []);

  // ダウンロード進捗を1秒間隔でポーリングし、完了/失敗で状態を再取得する。
  const pollProgress = useCallback(
    (id: string): void => {
      if (pollingRef.current.has(id)) {
        return;
      }
      pollingRef.current.add(id);
      const stop = (): void => {
        pollingRef.current.delete(id);
      };
      let failures = 0;
      const tick = async (): Promise<void> => {
        if (cancelledRef.current) {
          stop();
          return;
        }
        try {
          const p = await api.models.progress(id);
          if (cancelledRef.current) {
            stop();
            return;
          }
          failures = 0;
          setProgressMap((prev) => ({ ...prev, [id]: p }));
          if (p.state === "completed" || p.state === "error") {
            stop();
            void refresh();
            return;
          }
        } catch {
          // 一時的な取得失敗は継続。連続失敗が上限を超えたら、権威的な active一覧で在否を確認する。
          // 高負荷で /progress が一過性タイムアウトしただけの場合に、DL継続中なのに誤って進捗を消して
          // 「ダウンロード」ボタンへ戻すのを防ぐ(即クリアはしない・ModelsView と同方針)。
          failures += 1;
          if (failures >= MAX_PROGRESS_POLL_FAILURES) {
            try {
              const active = await api.models.activeDownloads();
              if (cancelledRef.current) {
                stop();
                return;
              }
              const mine = active.find((p) => p.model_id === id);
              if (mine) {
                // まだ backend にジョブがある。最新状態を反映する(error はエラー文言として出る)。
                setProgressMap((prev) => ({ ...prev, [id]: mine }));
                if (mine.state === "downloading" || mine.state === "pending") {
                  // DL継続中。失敗カウンタを戻し通常ポーリングを続ける。
                  failures = 0;
                } else {
                  // error 等の終端。表示は残したまま打ち切り、状態を再取得する。
                  stop();
                  void refresh();
                  return;
                }
              } else {
                // active一覧に無い = 完了/消滅。進捗を消し、状態を再取得して打ち切る。
                stop();
                setProgressMap((prev) => {
                  const next = { ...prev };
                  delete next[id];
                  return next;
                });
                void refresh();
                return;
              }
            } catch {
              // active一覧も取得不能。判断できないため進捗は消さず(誤ってボタンへ戻さない)打ち切る。
              stop();
              return;
            }
          }
        }
        if (cancelledRef.current) {
          stop();
          return;
        }
        window.setTimeout(() => void tick(), 1000);
      };
      void tick();
    },
    [refresh],
  );

  // 初期化: 状態を取得し、進行中のDL(LLMモデル)があれば進捗を復元してポーリング再開する。
  useEffect(() => {
    cancelledRef.current = false;
    let cancelled = false;
    void (async () => {
      let current: LlmStatus | null = null;
      try {
        current = await api.llm.status();
      } catch {
        current = null;
      }
      if (cancelled) {
        return;
      }
      if (current) {
        setStatus(current);
      }
      const llmIds = new Set((current?.models ?? []).map((m) => m.id));
      try {
        const active = await api.models.activeDownloads();
        if (cancelled) {
          return;
        }
        const restored: Record<string, DownloadProgress> = {};
        for (const p of active) {
          if (llmIds.has(p.model_id)) {
            restored[p.model_id] = p;
          }
        }
        setProgressMap((prev) => ({ ...prev, ...restored }));
        for (const p of active) {
          if (llmIds.has(p.model_id) && (p.state === "downloading" || p.state === "pending")) {
            pollProgress(p.model_id);
          }
        }
      } catch {
        // 復元失敗は無視する。
      }
    })();
    return () => {
      cancelled = true;
      cancelledRef.current = true;
    };
  }, [pollProgress]);

  // ランタイム導入の進捗・モデル導入状態を反映するため、状態を緩やかに再取得する。
  // (DL中の表示ちらつきは、進捗中カードのバッジ表示を downloading で抑止して防ぐ=下の描画側で対処)
  useEffect(() => {
    const id = setInterval(() => void refresh(), 3000);
    return () => clearInterval(id);
  }, [refresh]);

  const handleInstallRuntime = async (): Promise<void> => {
    try {
      const next = await api.llm.installRuntime();
      if (!cancelledRef.current) {
        setStatus(next);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleInstall = async (id: string): Promise<void> => {
    // 直前の失敗エラー/進捗が一瞬残らないよう、開始時に当該IDの進捗をクリアする。
    setProgressMap((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
    try {
      await api.models.install(id);
      pollProgress(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleUninstall = async (id: string): Promise<void> => {
    // モデル管理画面と同様に、再ダウンロードが必要なため誤削除防止の確認を行う。
    const name = status?.models.find((m) => m.id === id)?.name ?? id;
    if (
      !window.confirm(
        `「${name}」を削除しますか?\nモデルファイルが削除され、再度使うにはダウンロードが必要です。`,
      )
    ) {
      return;
    }
    try {
      await api.models.uninstall(id);
      setProgressMap((prev) => {
        const next = { ...prev };
        delete next[id];
        return next;
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      void refresh();
    }
  };

  const handleSelect = async (id: string): Promise<void> => {
    try {
      const next = await api.llm.select(id);
      if (!cancelledRef.current) {
        setStatus(next);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="card">
      <h2 className="card-title">プロンプト生成AI (ローカルLLM)</h2>
      <p className="view-desc">
        日本語で入力した内容を、各生成画面で英語プロンプトに変換します(CPUで動作・GPU不使用)。
        モデルは data フォルダ配下に保存され、アンインストールで完全に削除されます。
      </p>

      {error && <div className="card error">{error}</div>}

      {status === null ? (
        <p className="view-desc">読み込み中…</p>
      ) : (
        <>
          {status.runtime_state !== "available" && (
            <div className="llm-runtime">
              {status.runtime_state === "installing" ? (
                <p className="view-desc">AIランタイムを導入中…(数分かかる場合があります)</p>
              ) : (
                <>
                  <p className="warn-text">
                    プロンプト生成にはAIランタイム(llama.cpp・CPU)の導入が必要です。
                  </p>
                  <button
                    type="button"
                    className="btn accent"
                    onClick={() => void handleInstallRuntime()}
                  >
                    AIランタイムを導入
                  </button>
                  {status.runtime_error && (
                    <span className="model-progress-text error-text">{status.runtime_error}</span>
                  )}
                </>
              )}
            </div>
          )}
          {status.runtime_state === "available" && !status.ready && (
            <p className="warn-text">
              いずれかのモデルをダウンロードすると、各生成画面でプロンプト生成が使えます。
            </p>
          )}
          <div className="model-grid">
            {status.models.map((m) => {
              const prog = progressMap[m.id];
              const downloading = prog?.state === "downloading" || prog?.state === "pending";
              const pct =
                prog && prog.total_bytes > 0
                  ? Math.min(100, Math.round((prog.downloaded_bytes / prog.total_bytes) * 100))
                  : 0;
              const sizeText =
                m.size_mb >= 1024 ? `${(m.size_mb / 1024).toFixed(1)} GB` : `${m.size_mb} MB`;
              return (
                <div key={m.id} className="model-card">
                  <div className="model-card-head">
                    <span className="model-name">{m.name}</span>
                    {m.installed && !downloading && <span className="badge ok">導入済み</span>}
                    {m.selected && !downloading && <span className="badge accent">使用中</span>}
                  </div>

                  {downloading ? (
                    <div>
                      <div className="model-progress">
                        <div className="model-progress-fill" style={{ width: `${pct}%` }} />
                      </div>
                      <span className="model-progress-text">ダウンロード中… {pct}%</span>
                    </div>
                  ) : (
                    <div className="model-foot">
                      <span className="model-sub">{sizeText}</span>
                      {m.installed ? (
                        <button
                          type="button"
                          className="btn danger"
                          onClick={() => void handleUninstall(m.id)}
                        >
                          削除
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="btn"
                          onClick={() => void handleInstall(m.id)}
                        >
                          ダウンロード
                        </button>
                      )}
                    </div>
                  )}

                  {m.installed && !downloading && (
                    <label className="llm-select">
                      <input
                        type="radio"
                        name="llm-active"
                        checked={m.selected}
                        onChange={() => void handleSelect(m.id)}
                      />
                      <span>このモデルを使用</span>
                    </label>
                  )}

                  {prog?.state === "error" && (
                    <span className="model-progress-text error-text">{prog.error}</span>
                  )}
                </div>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
