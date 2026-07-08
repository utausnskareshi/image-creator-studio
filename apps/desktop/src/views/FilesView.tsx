import { useCallback, useEffect, useRef, useState } from "react";

import { openPath } from "@tauri-apps/plugin-opener";

import { api } from "../lib/api";
import type { FileItem } from "../lib/types";

/** ファイルのキー(subfolder + filename)。一覧の一意キーに使う。 */
function keyOf(f: FileItem): string {
  return `${f.subfolder}/${f.filename}`;
}

/** バイト数を読みやすい単位に整形する。 */
function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
  if (bytes >= 1024) {
    return `${Math.round(bytes / 1024)} KB`;
  }
  return `${bytes} B`;
}

/** epoch秒を日時文字列に整形する。 */
function formatDate(epochSec: number): string {
  return new Date(epochSec * 1000).toLocaleString();
}

/** ファイル管理画面。出力フォルダ内の生成画像/動画を一覧・再生・削除する。 */
export function FilesView() {
  const [directory, setDirectory] = useState<string>("");
  const [files, setFiles] = useState<FileItem[] | null>(null);
  const [urls, setUrls] = useState<Record<string, string>>({});
  // 一覧取得エラーは取得成功で自動クリア。操作(削除/フォルダを開く)エラーはポーリングで消さない。
  const [listError, setListError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  // アンマウント後の setState を抑止するためのフラグ。
  const cancelledRef = useRef(false);
  // 多重起動した refresh のうち最新の応答のみ反映する(遅延した古い応答による巻き戻り防止)。
  const reqIdRef = useRef(0);

  const refresh = useCallback(async (): Promise<void> => {
    const myReq = ++reqIdRef.current;
    const stale = (): boolean => cancelledRef.current || myReq !== reqIdRef.current;
    try {
      const list = await api.files.list();
      if (stale()) {
        return;
      }
      // 各ファイルの配信URLを解決する(ベースURLはキャッシュ済みのため軽量)。
      const entries = await Promise.all(
        list.files.map(
          async (f) =>
            [keyOf(f), await api.files.contentUrl(f.filename, f.subfolder, f.modified)] as const,
        ),
      );
      if (stale()) {
        return;
      }
      setDirectory(list.directory);
      setFiles(list.files);
      setUrls(Object.fromEntries(entries));
      setListError(null);
    } catch (e) {
      if (!stale()) {
        setListError(e instanceof Error ? e.message : String(e));
      }
    }
  }, []);

  useEffect(() => {
    cancelledRef.current = false;
    void refresh();
    // 生成完了で出力が増えるため、緩やかにポーリングして反映する。
    const id = setInterval(() => void refresh(), 5000);
    return () => {
      cancelledRef.current = true;
      clearInterval(id);
    };
  }, [refresh]);

  const handleDelete = async (f: FileItem): Promise<void> => {
    if (!window.confirm(`「${f.filename}」を削除しますか?`)) {
      return;
    }
    try {
      await api.files.remove(f.filename, f.subfolder);
      setActionError(null);
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      void refresh();
    }
  };

  const handleOpenFolder = async (): Promise<void> => {
    if (!directory) {
      return;
    }
    try {
      await openPath(directory);
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="view">
      <h1 className="view-title">🗂 ファイル</h1>
      <p className="view-desc">生成した画像・動画の管理。すべて出力フォルダ配下に保存されます。</p>

      {(actionError || listError) && (
        <div className="card error">{actionError ?? listError}</div>
      )}

      <div className="files-toolbar">
        <span className="files-dir" title={directory}>
          出力フォルダ: <code>{directory || "—"}</code>
        </span>
        <div className="row-gap">
          <button type="button" className="btn" onClick={() => void handleOpenFolder()}>
            フォルダを開く
          </button>
          <button type="button" className="btn" onClick={() => void refresh()}>
            更新
          </button>
        </div>
      </div>

      {files === null ? (
        <p className="view-desc">読み込み中…</p>
      ) : files.length === 0 ? (
        <p className="view-desc">まだ生成物がありません。各画面で生成するとここに表示されます。</p>
      ) : (
        <div className="files-grid">
          {files.map((f) => {
            const url = urls[keyOf(f)];
            return (
              <div key={keyOf(f)} className="file-card">
                <div className="file-thumb">
                  {url ? (
                    f.kind === "video" ? (
                      <video src={url} controls preload="metadata" />
                    ) : (
                      <img src={url} alt={f.filename} loading="lazy" />
                    )
                  ) : null}
                </div>
                <div className="file-info">
                  <span className="file-name" title={f.filename}>
                    {f.filename}
                  </span>
                  <span className="file-sub">
                    {formatSize(f.size_bytes)} ・ {formatDate(f.modified)}
                  </span>
                </div>
                <div className="file-actions">
                  <button type="button" className="btn danger" onClick={() => void handleDelete(f)}>
                    削除
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
