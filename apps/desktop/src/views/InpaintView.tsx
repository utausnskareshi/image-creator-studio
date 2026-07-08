import { useEffect, useState } from "react";

import { MediaGrid } from "../components/MediaGrid";
import { PresetBar } from "../components/PresetBar";
import { PromptComposer } from "../components/PromptComposer";
import { api } from "../lib/api";
import { pickImageFile } from "../lib/filePicker";
import { clampNumber, LIMITS } from "../lib/limits";
import { useGenerationJob } from "../lib/useGenerationJob";

/** ランダムなシード値(0〜LIMITS.seed.max=2^32-1)を返す。 */
function randomSeed(): number {
  // Math.random() は [0,1) のため、最大値到達には +1 が必要。
  return Math.floor(Math.random() * (LIMITS.seed.max + 1));
}

/** インペイント画面。画像とマスク(白=再生成領域)を入力し、マスク部分を再生成する。 */
export function InpaintView() {
  const { models, selectedModel, setSelectedModel, status, error, setError, media, run } =
    useGenerationJob("checkpoint", "inpaint");
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [maskFile, setMaskFile] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const [maskPreview, setMaskPreview] = useState<string | null>(null);
  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("");
  const [denoise, setDenoise] = useState(0.9);
  const [steps, setSteps] = useState(25);
  const [seed, setSeed] = useState<number | null>(null);
  const [usedSeed, setUsedSeed] = useState<number | null>(null);

  useEffect(() => {
    if (imageFile === null) {
      setImagePreview(null);
      return;
    }
    const url = URL.createObjectURL(imageFile);
    setImagePreview(url);
    return () => URL.revokeObjectURL(url);
  }, [imageFile]);

  // マスクも選択内容を確認できるようプレビューする(誤ったマスク選択=誤った領域再生成を防ぐ)。
  useEffect(() => {
    if (maskFile === null) {
      setMaskPreview(null);
      return;
    }
    const url = URL.createObjectURL(maskFile);
    setMaskPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [maskFile]);

  const currentParams = (): Record<string, unknown> => ({
    prompt,
    negative_prompt: negative,
    checkpoint: selectedModel,
    denoise,
    steps,
    seed,
  });

  const applyPreset = (params: Record<string, unknown>): void => {
    if (typeof params.prompt === "string") setPrompt(params.prompt);
    if (typeof params.negative_prompt === "string") setNegative(params.negative_prompt);
    // 候補に在る checkpoint のみ復元する(候補外=未導入/非互換は無視して現在値を維持)。
    if (
      typeof params.checkpoint === "string" &&
      models.some((m) => m.primary_file === params.checkpoint)
    ) {
      setSelectedModel(params.checkpoint);
    }
    if (typeof params.denoise === "number") setDenoise(params.denoise);
    if (typeof params.steps === "number") setSteps(params.steps);
    if (params.seed === null || typeof params.seed === "number") setSeed(params.seed);
  };

  const handlePickImage = async (): Promise<void> => {
    try {
      const picked = await pickImageFile();
      if (picked) {
        setImageFile(picked);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "画像の選択に失敗しました。");
    }
  };

  const handlePickMask = async (): Promise<void> => {
    try {
      const picked = await pickImageFile();
      if (picked) {
        setMaskFile(picked);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "マスク画像の選択に失敗しました。");
    }
  };

  const handleRun = (): void => {
    if (!selectedModel) {
      setError("checkpointモデルが必要です。『モデル管理』からインストールしてください。");
      return;
    }
    if (imageFile === null) {
      setError("画像を選択してください。");
      return;
    }
    if (maskFile === null) {
      setError("マスク画像を選択してください(白=再生成する領域)。");
      return;
    }
    const image = imageFile;
    const mask = maskFile;
    // シードが空欄ならランダムに決定し、生成に使った値を画面表示用に保持する。
    const usedSeedValue = seed ?? randomSeed();
    setUsedSeed(usedSeedValue);
    void run(() =>
      api.generate.inpaint(
        {
          prompt,
          negative_prompt: negative,
          checkpoint: selectedModel,
          denoise,
          steps,
          cfg: 7.0,
          seed: usedSeedValue,
          grow_mask: 6,
        },
        image,
        mask,
      ),
    );
  };

  return (
    <div className="view">
      <h1 className="view-title">🩹 部分修正 (インペイント)</h1>
      <p className="view-desc">画像とマスク(白=再生成領域)を指定し、その部分を再生成します。</p>

      {error && <div className="card error">{error}</div>}

      <PresetBar kind="inpaint" currentParams={currentParams} onApply={applyPreset} />

      <div className="gen-layout">
        <div className="card gen-form">
          <label className="field">
            <span>モデル (checkpoint)</span>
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
              <button type="button" className="btn" onClick={() => void handlePickImage()}>
                画像を選択
              </button>
              <span className="file-pick-name">{imageFile ? imageFile.name : "未選択"}</span>
            </div>
          </label>
          {imagePreview && <img src={imagePreview} alt="入力画像" className="result-img" />}

          <label className="field">
            <span>マスク画像 (白=再生成する領域)</span>
            <div className="file-pick">
              <button type="button" className="btn" onClick={() => void handlePickMask()}>
                マスクを選択
              </button>
              <span className="file-pick-name">{maskFile ? maskFile.name : "未選択"}</span>
            </div>
          </label>
          {maskPreview && <img src={maskPreview} alt="マスク" className="result-img" />}

          <PromptComposer
            kind="inpaint"
            getCurrentPrompt={() => prompt}
            onApply={(r) => {
              setPrompt(r.prompt);
              if (r.negative_prompt !== undefined) setNegative(r.negative_prompt);
            }}
          />
          <label className="field">
            <span>プロンプト</span>
            <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={3} />
          </label>

          <label className="field">
            <span>ネガティブプロンプト</span>
            <textarea value={negative} onChange={(e) => setNegative(e.target.value)} rows={2} />
          </label>

          <label className="field">
            <span>変化量 (denoise): {denoise.toFixed(2)}</span>
            <input
              type="range"
              min={0.3}
              max={1}
              step={0.05}
              value={denoise}
              onChange={(e) => setDenoise(Number(e.target.value))}
            />
          </label>

          <div className="field-row">
            <label className="field">
              <span>ステップ</span>
              <input
                type="number"
                min={LIMITS.imageSteps.min}
                max={LIMITS.imageSteps.max}
                value={steps}
                onChange={(e) => setSteps(Number(e.target.value))}
                onBlur={() =>
                  setSteps((s) => clampNumber(s, LIMITS.imageSteps.min, LIMITS.imageSteps.max, 1, 25))
                }
              />
            </label>
            <label className="field">
              <span>シード</span>
              <div className="seed-row">
                <input
                  type="number"
                  min={LIMITS.seed.min}
                  max={LIMITS.seed.max}
                  placeholder="ランダム"
                  value={seed ?? ""}
                  onChange={(e) => setSeed(e.target.value === "" ? null : Number(e.target.value))}
                />
                <button
                  type="button"
                  className="btn-icon"
                  title="ランダムなシード"
                  onClick={() => setSeed(randomSeed())}
                >
                  🎲
                </button>
              </div>
            </label>
          </div>

          <button
            type="button"
            className="btn accent"
            onClick={handleRun}
            disabled={status === "running" || !selectedModel || imageFile === null || maskFile === null}
          >
            {status === "running" ? "生成中…" : "部分修正"}
          </button>
          {usedSeed !== null && status !== "error" && (
            <p className="used-seed">
              使用シード: <b>{usedSeed}</b>
              <button type="button" onClick={() => setSeed(usedSeed)}>
                再利用
              </button>
            </p>
          )}
        </div>

        <MediaGrid
          media={media}
          running={status === "running"}
          emptyText="修正結果がここに表示されます。"
        />
      </div>
    </div>
  );
}
