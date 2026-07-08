import { useCallback, useEffect, useState } from "react";

import { api } from "../lib/api";
import type { Preset } from "../lib/types";

/**
 * 生成パラメータのプリセットバー。現在の設定を名前付きで保存し、選択で読み込む。
 * 読み込み時に seed を含む全パラメータが復元されるため、同じキャラクターを再現できる。
 */
export function PresetBar({
  kind,
  currentParams,
  onApply,
}: {
  kind: string;
  currentParams: () => Record<string, unknown>;
  onApply: (params: Record<string, unknown>) => void;
}) {
  const [presets, setPresets] = useState<Preset[]>([]);
  const [name, setName] = useState("");
  const [selectedId, setSelectedId] = useState("");
  // 保存中の二重押下による重複プリセット作成を防ぐ。
  const [saving, setSaving] = useState(false);

  const refresh = useCallback(async (): Promise<void> => {
    try {
      const all = await api.presets.list();
      setPresets(all.filter((p) => p.kind === kind));
    } catch {
      // プリセット取得失敗は無視する(任意機能のため)。
    }
  }, [kind]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const handleSave = async (): Promise<void> => {
    const trimmed = name.trim();
    if (!trimmed || saving) {
      return;
    }
    setSaving(true);
    try {
      await api.presets.save({ name: trimmed, kind, params: currentParams() });
      setName("");
      await refresh();
    } catch {
      // 保存失敗時はUIを維持する。
    } finally {
      setSaving(false);
    }
  };

  const handleSelect = (id: string): void => {
    setSelectedId(id);
    const preset = presets.find((p) => p.id === id);
    if (preset) {
      onApply(preset.params);
    }
  };

  const handleDelete = async (): Promise<void> => {
    if (!selectedId) {
      return;
    }
    try {
      await api.presets.remove(selectedId);
      setSelectedId("");
      await refresh();
    } catch {
      // 削除失敗は無視する。
    }
  };

  return (
    <div className="preset-bar">
      <select value={selectedId} onChange={(e) => handleSelect(e.target.value)}>
        <option value="">プリセット読込…</option>
        {presets.map((p) => (
          <option key={p.id} value={p.id}>
            {p.name}
          </option>
        ))}
      </select>
      <input
        placeholder="プリセット名"
        value={name}
        onChange={(e) => setName(e.target.value)}
      />
      <button
        type="button"
        className="btn"
        onClick={() => void handleSave()}
        disabled={!name.trim() || saving}
      >
        {saving ? "保存中…" : "保存"}
      </button>
      {selectedId ? (
        <>
          {/* 制御された select は同じ option の再選択で onChange が発火しないため、手動編集後に
              同じプリセットへ戻す明示ボタンを置く(選択表示と削除は維持したまま再適用できる)。 */}
          <button type="button" className="btn" onClick={() => handleSelect(selectedId)}>
            再適用
          </button>
          <button type="button" className="btn danger" onClick={() => void handleDelete()}>
            削除
          </button>
        </>
      ) : null}
    </div>
  );
}
