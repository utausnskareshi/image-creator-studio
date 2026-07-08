import { useEffect, useState } from "react";

import { MediaGrid } from "../components/MediaGrid";
import { api } from "../lib/api";
import { pickImageFile } from "../lib/filePicker";
import { useGenerationJob } from "../lib/useGenerationJob";

/** 背景除去画面。画像の背景を除去する(モデル選択不要)。 */
export function BackgroundView() {
  // 背景除去はモデル選択不要のため、空種別を指定してモデル一覧取得自体をスキップする。
  const { status, error, setError, media, run } = useGenerationJob("");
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

  const handleRun = (): void => {
    if (file === null) {
      setError("画像を選択してください。");
      return;
    }
    const target = file;
    void run(() => api.generate.removebg(target));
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
      <h1 className="view-title">✂ 背景除去</h1>
      <p className="view-desc">画像の背景を除去します。</p>

      {error && <div className="card error">{error}</div>}

      <div className="gen-layout">
        <div className="card gen-form">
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
            onClick={handleRun}
            disabled={status === "running" || file === null}
          >
            {status === "running" ? "処理中…" : "背景を除去"}
          </button>
        </div>

        <MediaGrid
          media={media}
          running={status === "running"}
          emptyText="背景除去した画像がここに表示されます。"
        />
      </div>
    </div>
  );
}
