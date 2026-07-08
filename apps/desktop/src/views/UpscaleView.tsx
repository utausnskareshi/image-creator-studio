import { useEffect, useState } from "react";

import { MediaGrid } from "../components/MediaGrid";
import { api } from "../lib/api";
import { pickImageFile } from "../lib/filePicker";
import { useGenerationJob } from "../lib/useGenerationJob";

/** 高解像度化画面(アップスケール)。画像をESRGAN系モデルで拡大する。 */
export function UpscaleView() {
  const { models, selectedModel, setSelectedModel, status, error, setError, media, run } =
    useGenerationJob("upscale_model");
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  useEffect(() => {
    if (file === null) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const handleUpscale = (): void => {
    if (!selectedModel) {
      setError("アップスケールモデルが必要です。『モデル管理』からインストールしてください。");
      return;
    }
    if (file === null) {
      setError("画像を選択してください。");
      return;
    }
    const target = file;
    void run(() => api.generate.upscale({ upscale_model: selectedModel }, target));
  };

  const handlePick = async (): Promise<void> => {
    try {
      const picked = await pickImageFile();
      if (picked) {
        setFile(picked);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "画像の選択に失敗しました。");
    }
  };

  return (
    <div className="view">
      <h1 className="view-title">🔍 高解像度化</h1>
      <p className="view-desc">画像をアップスケールモデルで高解像度化します。</p>

      {error && <div className="card error">{error}</div>}

      <div className="gen-layout">
        <div className="card gen-form">
          <label className="field">
            <span>アップスケールモデル</span>
            {models.length === 0 ? (
              <span className="warn-text">
                未導入です。『モデル管理』からインストールしてください。
              </span>
            ) : (
              <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>
                {models.map((m) => (
                  <option key={m.id} value={m.primary_file ?? ""}>
                    {m.name}
                  </option>
                ))}
              </select>
            )}
          </label>

          <label className="field">
            <span>入力画像</span>
            <div className="file-pick">
              <button type="button" className="btn" onClick={() => void handlePick()}>
                画像を選択
              </button>
              <span className="file-pick-name">{file ? file.name : "未選択"}</span>
            </div>
          </label>
          {previewUrl && <img src={previewUrl} alt="入力画像" className="result-img" />}

          <button
            type="button"
            className="btn accent"
            onClick={handleUpscale}
            disabled={status === "running" || !selectedModel || file === null}
          >
            {status === "running" ? "処理中…" : "高解像度化"}
          </button>
        </div>

        <MediaGrid
          media={media}
          running={status === "running"}
          emptyText="高解像度化した画像がここに表示されます。"
        />
      </div>
    </div>
  );
}
