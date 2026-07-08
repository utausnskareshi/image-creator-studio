import { useCallback, useEffect, useRef, useState } from "react";

import type { DownloadProgress, ModelStatus } from "../lib/types";
import { api } from "../lib/api";
import { GENERATION_VIEW_KEYS, viewLabel, viewsForModel, type ViewKey } from "../lib/viewModels";

// 進捗ポーリングの連続失敗の上限(1秒間隔)。これを超えたら無限リトライ(UI凍結)を避け、
// 権威的な active一覧(/models/downloads)で在否を確認してから継続/エラー表示/打ち切りを決める。
const MAX_PROGRESS_POLL_FAILURES = 8;

/**
 * モデル管理画面。カタログ一覧と各モデルのダウンロード(進捗表示)/削除を行う。
 * モデル一覧と再取得は App から受け取り、利用可否(ナビ)と一貫させる。
 * 各カードに「対応画面」タグを表示し、画面チェックボックスで絞り込める。
 */
export function ModelsView({
  models,
  onRefresh,
}: {
  models: ModelStatus[] | null;
  onRefresh: () => void;
}) {
  const [error, setError] = useState<string | null>(null);
  const [progressMap, setProgressMap] = useState<Record<string, DownloadProgress>>({});
  // 画面フィルタ。チェックした画面に対応するモデルのみ表示する(既定は全画面選択)。
  const [filter, setFilter] = useState<Set<ViewKey>>(() => new Set(GENERATION_VIEW_KEYS));
  // アンマウント後の setState を抑止するためのフラグ。
  const cancelledRef = useRef(false);
  // ポーリング中のモデルID(同一モデルの二重ポーリングを防ぐ)。
  const pollingRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    cancelledRef.current = false;
    return () => {
      cancelledRef.current = true;
    };
  }, []);

  // ダウンロード進捗を1秒間隔でポーリングし、完了/失敗で一覧を再取得する。
  // 同一モデルの多重起動(復元/インストール/再マウント)は pollingRef で防ぐ。
  const pollProgress = useCallback(
    (id: string): void => {
      if (pollingRef.current.has(id)) {
        return;
      }
      pollingRef.current.add(id);
      const stopPolling = (): void => {
        pollingRef.current.delete(id);
      };
      let failures = 0;
      const tick = async (): Promise<void> => {
        if (cancelledRef.current) {
          stopPolling();
          return;
        }
        try {
          const p = await api.models.progress(id);
          if (cancelledRef.current) {
            stopPolling();
            return;
          }
          failures = 0;
          setProgressMap((prev) => ({ ...prev, [id]: p }));
          if (p.state === "completed" || p.state === "error") {
            stopPolling();
            onRefresh();
            return;
          }
        } catch {
          // 一時的な取得失敗は継続。連続失敗が上限を超えたら、権威的な active一覧で在否を確認する。
          // 複数同時DLで backend が一時的に高負荷になり /progress が一過性タイムアウトしただけの場合に、
          // DL継続中なのに誤って進捗を消して「ダウンロード」ボタンへ戻すのを防ぐ(即クリアはしない)。
          failures += 1;
          if (failures >= MAX_PROGRESS_POLL_FAILURES) {
            try {
              const active = await api.models.activeDownloads();
              if (cancelledRef.current) {
                stopPolling();
                return;
              }
              const mine = active.find((p) => p.model_id === id);
              if (mine) {
                // まだ backend にジョブがある。最新状態を反映する(error はカードにエラー文言として出る)。
                setProgressMap((prev) => ({ ...prev, [id]: mine }));
                if (mine.state === "downloading" || mine.state === "pending") {
                  // DL継続中。失敗カウンタを戻し通常ポーリングを続ける(高負荷解消まで表示を維持)。
                  failures = 0;
                } else {
                  // error 等の終端。表示は残したまま打ち切り、一覧を再取得する。
                  stopPolling();
                  onRefresh();
                  return;
                }
              } else {
                // active一覧に無い = 完了/消滅。進捗を消し、一覧を再取得して打ち切る。
                stopPolling();
                setProgressMap((prev) => {
                  const next = { ...prev };
                  delete next[id];
                  return next;
                });
                onRefresh();
                return;
              }
            } catch {
              // active一覧も取得不能 = backend到達不可の可能性。判断できないため進捗は消さず
              // (誤ってボタンへ戻さない)打ち切る。画面再訪時の activeDownloads 復元に回復を委ねる。
              stopPolling();
              return;
            }
          }
        }
        if (cancelledRef.current) {
          stopPolling();
          return;
        }
        window.setTimeout(() => void tick(), 1000);
      };
      void tick();
    },
    [onRefresh],
  );

  // 画面復帰時に、進行中のダウンロードを復元して進捗表示・ポーリングを再開する。
  // ModelsView のアンマウントで progressMap とポーリングは失われるが、DL は backend で継続中のため、
  // 進行中一覧を取得して状態を復元する。
  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const active = await api.models.activeDownloads();
        if (cancelled) {
          return;
        }
        const restored: Record<string, DownloadProgress> = {};
        for (const p of active) {
          restored[p.model_id] = p;
        }
        // マージで反映する(復元の await 中にユーザーが開始したDLの進捗を一瞬消さない)。
        setProgressMap((prev) => ({ ...prev, ...restored }));
        for (const p of active) {
          if (p.state === "downloading" || p.state === "pending") {
            pollProgress(p.model_id);
          }
        }
      } catch {
        // 復元失敗は無視(空状態で継続)
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [pollProgress]);

  const clearProgress = (id: string): void => {
    setProgressMap((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
  };

  const handleInstall = async (id: string): Promise<void> => {
    // 直前の失敗エラー/進捗が一瞬残らないよう、開始時に当該IDの進捗をクリアする(LlmManager と同様)。
    clearProgress(id);
    try {
      await api.models.install(id);
      pollProgress(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleUninstall = async (id: string): Promise<void> => {
    // モデルは数GBで再利用には再ダウンロードが要るため、誤削除防止に確認する(ファイル画面と同様)。
    const name = models?.find((m) => m.id === id)?.name ?? id;
    if (
      !window.confirm(
        `「${name}」を削除しますか?\nモデルファイル(数GB)が削除され、再度使うにはダウンロードが必要です。`,
      )
    ) {
      return;
    }
    try {
      await api.models.uninstall(id);
      // 削除成功時は当該IDの古い進捗(error/completed)をクリアし、カードに残らないようにする。
      clearProgress(id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      onRefresh();
    }
  };

  const toggleFilter = (key: ViewKey): void => {
    setFilter((prev) => {
      const next = new Set(prev);
      if (next.has(key)) {
        next.delete(key);
      } else {
        next.add(key);
      }
      return next;
    });
  };

  // フィルタに一致するモデルだけ表示(対応画面が1つでもチェックされていれば表示)。
  // 画面に依存しない(対応画面なしの)モデルは常に表示する。
  const visibleModels = (models ?? []).filter((m) => {
    // プロンプト生成用ローカルLLMは『設定』画面で管理するため、ここ(モデル管理)には出さない。
    if (m.type === "prompt_llm") {
      return false;
    }
    const views = viewsForModel(m);
    // 対応画面が無いモデル(任意/将来用の VAE・テキストエンコーダ等)は画面フィルタで隠さず常に表示する。
    if (views.length === 0) {
      return true;
    }
    return views.some((v) => filter.has(v));
  });

  return (
    <div className="view">
      <h1 className="view-title">📦 モデル管理</h1>
      <p className="view-desc">
        生成AIモデルのインストール / 削除。各モデルがどの画面で使われるかはカードの「対応画面」で確認できます。すべて
        data フォルダ配下に保存され、アンインストールで完全に削除されます。
      </p>

      {error && <div className="card error">{error}</div>}

      <div className="model-filter">
        <span className="model-filter-label">画面で絞り込み:</span>
        {GENERATION_VIEW_KEYS.map((k) => (
          <label key={k} className="model-filter-item">
            <input type="checkbox" checked={filter.has(k)} onChange={() => toggleFilter(k)} />
            <span>{viewLabel(k)}</span>
          </label>
        ))}
      </div>

      {models === null ? (
        <p className="view-desc">読み込み中…</p>
      ) : visibleModels.length === 0 ? (
        <p className="view-desc">該当するモデルがありません。フィルタの選択を見直してください。</p>
      ) : (
        <div className="model-grid">
          {visibleModels.map((model) => (
            <ModelCard
              key={model.id}
              model={model}
              progress={progressMap[model.id]}
              onInstall={handleInstall}
              onUninstall={handleUninstall}
            />
          ))}
        </div>
      )}
    </div>
  );
}

/** 1モデルのカード表示。対応画面タグと、ダウンロード中の進捗バーを表示する。 */
function ModelCard({
  model,
  progress,
  onInstall,
  onUninstall,
}: {
  model: ModelStatus;
  progress: DownloadProgress | undefined;
  onInstall: (id: string) => void;
  onUninstall: (id: string) => void;
}) {
  const sizeText =
    model.size_mb >= 1024 ? `${(model.size_mb / 1024).toFixed(1)} GB` : `${model.size_mb} MB`;
  const downloading = progress?.state === "downloading" || progress?.state === "pending";
  const pct =
    progress && progress.total_bytes > 0
      ? Math.min(100, Math.round((progress.downloaded_bytes / progress.total_bytes) * 100))
      : 0;
  const screens = viewsForModel(model);

  return (
    <div className="model-card">
      <div className="model-card-head">
        <span className="model-name">{model.name}</span>
        {model.installed && <span className="badge ok">導入済み</span>}
      </div>

      <div className="model-meta">
        <span className="badge">{model.family}</span>
        <span className="badge">{model.type}</span>
        {model.quant && <span className="badge">{model.quant}</span>}
        {model.recommended && <span className="badge accent">おすすめ</span>}
        {!model.fits_vram && <span className="badge warn">VRAM不足の可能性</span>}
        {!model.verified && <span className="badge warn">要確認</span>}
        <span className={`badge ${model.commercial_use ? "ok" : "warn"}`}>
          {model.commercial_use ? "商用可" : "商用不可"}
        </span>
      </div>

      {screens.length > 0 && (
        <div className="model-screens">
          <span className="model-screens-label">対応画面:</span>
          {screens.map((v) => (
            <span key={v} className="badge screen">
              {viewLabel(v)}
            </span>
          ))}
        </div>
      )}

      <p className="model-desc">{model.description}</p>

      {downloading ? (
        <div>
          <div className="model-progress">
            <div className="model-progress-fill" style={{ width: `${pct}%` }} />
          </div>
          <span className="model-progress-text">
            ダウンロード中… {pct}%{progress?.current_file ? ` (${progress.current_file})` : ""}
          </span>
        </div>
      ) : (
        <div className="model-foot">
          <span className="model-sub">
            {sizeText} ・ {model.license}
          </span>
          {model.installed ? (
            <button type="button" className="btn danger" onClick={() => onUninstall(model.id)}>
              削除
            </button>
          ) : (
            <button type="button" className="btn" onClick={() => onInstall(model.id)}>
              ダウンロード
            </button>
          )}
        </div>
      )}

      {progress?.state === "error" && (
        <span className="model-progress-text error-text">{progress.error}</span>
      )}
    </div>
  );
}
