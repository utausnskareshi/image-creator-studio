// 生成ジョブの共通ロジック(text2img/img2img/i2v で共用)。
// - インストール済みモデルの取得(modelType で checkpoint/video を切替)
// - 生成投入と結果ポーリング(state判定・タイムアウト・多重起動防止・タイマー破棄)
// - 結果メディアの画像/動画種別(kind)を保持

import { useCallback, useContext, useEffect, useRef, useState } from "react";

import { api } from "./api";
import { BusyContext } from "./busyContext";
import { filterSelectableModels, type ViewKey } from "./viewModels";
import type { ImageRef, ModelStatus, SubmitOut } from "./types";

type JobStatus = "idle" | "running" | "error";

// 結果ポーリングの間隔と最大試行回数(約10分で打ち切り)。
const POLL_INTERVAL_MS = 1500;
const MAX_POLL_ATTEMPTS = 400;

/** 生成結果メディア(画像/動画)。 */
export type MediaItem = {
  url: string;
  kind: string;
};

export type GenerationJob = {
  models: ModelStatus[];
  selectedModel: string;
  setSelectedModel: (value: string) => void;
  status: JobStatus;
  error: string | null;
  setError: (value: string | null) => void;
  media: MediaItem[];
  /** 直近完了の生成画像(生フレーム参照)。URL化前の参照が要る用途(パラパラ動画のassemble等)で使う。 */
  images: ImageRef[];
  run: (submit: () => Promise<SubmitOut>) => Promise<void>;
};

export function useGenerationJob(modelType = "checkpoint", viewKey?: ViewKey): GenerationJob {
  const [models, setModels] = useState<ModelStatus[]>([]);
  const [selectedModel, setSelectedModel] = useState("");
  const [status, setStatus] = useState<JobStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [media, setMedia] = useState<MediaItem[]>([]);
  const [images, setImages] = useState<ImageRef[]>([]);

  const mountedRef = useRef(true);
  // 現在有効なジョブのprompt_id。新しい生成で更新し、古いポーリングを無効化する。
  const activeJobRef = useRef<string | null>(null);
  const timerRef = useRef<number | null>(null);
  // 生成の実行中フラグを App に通知し、生成中のナビゲーション切り替えを禁止する。
  const setBusy = useContext(BusyContext);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  // 実行中(running)のときだけ busy=true を報告する。
  // status 遷移時・画面アンマウント時は cleanup で確実に false に戻し、ナビのロックが残らないようにする。
  useEffect(() => {
    setBusy(status === "running");
    return () => {
      setBusy(false);
    };
  }, [status, setBusy]);

  // インストール済みのモデル(指定種別)を取得して選択肢にする。
  useEffect(() => {
    if (!modelType) {
      return; // モデル選択不要のジョブ(背景除去等)はモデル一覧を取得しない
    }
    let cancelled = false;
    void (async () => {
      try {
        const all = await api.models.list();
        if (cancelled) {
          return;
        }
        let installed = all.filter(
          (m) => m.type === modelType && m.installed && m.primary_file,
        );
        // 画面指定がある場合は、その画面で実際に動作するモデルだけに限定する
        // (例: ポーズ/顔は SDXL 専用のため FLUX checkpoint を候補から除外し、非互換エラーを防ぐ)。
        if (viewKey) {
          installed = filterSelectableModels(viewKey, installed);
        }
        setModels(installed);
        // 現在の選択が候補(フィルタ後)に含まれなければ先頭の有効モデルへ補正する。
        // 候補外の値(プリセット復元・モデル削除など)のまま生成投入して非互換エラーになるのを防ぐ。
        const fallback = installed[0]?.primary_file ?? "";
        setSelectedModel((current) =>
          current && installed.some((m) => m.primary_file === current) ? current : fallback,
        );
      } catch (e) {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : String(e));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [modelType, viewKey]);

  const run = useCallback(async (submit: () => Promise<SubmitOut>): Promise<void> => {
    setError(null);
    setStatus("running");
    setMedia([]);
    setImages([]);
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }

    let promptId: string;
    try {
      const submitted = await submit();
      promptId = submitted.prompt_id;
    } catch (e) {
      if (mountedRef.current) {
        setStatus("error");
        setError(e instanceof Error ? e.message : String(e));
      }
      return;
    }

    activeJobRef.current = promptId;
    let attempts = 0;

    const isStale = (): boolean => !mountedRef.current || activeJobRef.current !== promptId;

    const tick = async (): Promise<void> => {
      if (isStale()) {
        return;
      }
      attempts += 1;
      if (attempts > MAX_POLL_ATTEMPTS) {
        setStatus("error");
        setError("生成がタイムアウトしました。");
        return;
      }
      try {
        const res = await api.generate.result(promptId);
        if (isStale()) {
          return;
        }
        if (res.state === "completed") {
          const items = await Promise.all(
            res.images.map(async (img) => ({
              url: await api.generate.imageUrl(img),
              kind: img.kind,
            })),
          );
          if (isStale()) {
            return;
          }
          setImages(res.images);
          setMedia(items);
          setStatus("idle");
          return;
        }
        if (res.state === "error") {
          setStatus("error");
          // 空文字(メッセージ無しの例外)でも必ず文面を出す(?? は空文字を素通しするため || を使う)。
          setError(res.error || "生成に失敗しました。");
          return;
        }
      } catch {
        // 一時的なネットワーク失敗は無視して継続(MAX_POLL_ATTEMPTSで打ち切り)。
      }
      timerRef.current = window.setTimeout(() => void tick(), POLL_INTERVAL_MS);
    };

    void tick();
  }, []);

  return {
    models,
    selectedModel,
    setSelectedModel,
    status,
    error,
    setError,
    media,
    images,
    run,
  };
}
