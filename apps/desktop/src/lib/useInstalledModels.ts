// 指定種別のインストール済みモデル一覧を取得する小フック(LoRA選択等の任意モデル用)。

import { useEffect, useState } from "react";

import { api } from "./api";
import type { ModelStatus } from "./types";

export function useInstalledModels(modelType: string): ModelStatus[] {
  const [models, setModels] = useState<ModelStatus[]>([]);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const all = await api.models.list();
        if (cancelled) {
          return;
        }
        setModels(all.filter((m) => m.type === modelType && m.installed && m.primary_file));
      } catch {
        // 任意モデルの取得失敗は無視する(必須ではないため)。
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [modelType]);

  return models;
}
