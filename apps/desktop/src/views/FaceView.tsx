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

/** 顔固定画面(InstantID)。顔参照画像の同一性を保って生成する。 */
export function FaceView() {
  const { models, selectedModel, setSelectedModel, status, error, setError, media, run } =
    useGenerationJob("checkpoint", "face");
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("");
  const [weight, setWeight] = useState(0.8);
  const [steps, setSteps] = useState(25);
  const [seed, setSeed] = useState<number | null>(null);
  const [usedSeed, setUsedSeed] = useState<number | null>(null);

  useEffect(() => {
    if (file === null) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // プリセットには顔参照画像以外のパラメータを保存する。
  const currentParams = (): Record<string, unknown> => ({
    prompt,
    negative_prompt: negative,
    checkpoint: selectedModel,
    weight,
    steps,
    seed,
  });

  const applyPreset = (params: Record<string, unknown>): void => {
    if (typeof params.prompt === "string") setPrompt(params.prompt);
    if (typeof params.negative_prompt === "string") setNegative(params.negative_prompt);
    // 候補に在る checkpoint のみ復元する(顔は SDXL 専用のため候補外の FLUX 等は無視)。
    if (
      typeof params.checkpoint === "string" &&
      models.some((m) => m.primary_file === params.checkpoint)
    ) {
      setSelectedModel(params.checkpoint);
    }
    if (typeof params.weight === "number") setWeight(params.weight);
    if (typeof params.steps === "number") setSteps(params.steps);
    if (params.seed === null || typeof params.seed === "number") setSeed(params.seed);
  };

  const handleGenerate = (): void => {
    if (!selectedModel) {
      setError("checkpointモデルが必要です。『モデル管理』からインストールしてください。");
      return;
    }
    if (file === null) {
      setError("顔の参照画像を選択してください。");
      return;
    }
    const target = file;
    // シードが空欄ならランダムに決定し、生成に使った値を画面表示用に保持する。
    const usedSeedValue = seed ?? randomSeed();
    setUsedSeed(usedSeedValue);
    void run(() =>
      api.generate.face(
        {
          prompt,
          negative_prompt: negative,
          checkpoint: selectedModel,
          instantid_model: "ip-adapter.bin",
          instantid_controlnet: "instantid/diffusion_pytorch_model.safetensors",
          weight,
          width: 1016,
          height: 1016,
          steps,
          cfg: 5.0,
          seed: usedSeedValue,
        },
        target,
      ),
    );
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
      <h1 className="view-title">🧑 顔を保つ</h1>
      <p className="view-desc">
        顔の同一性を保って生成します (InstantID)。別途 InsightFace(antelopev2)
        のインストールも必要です。
      </p>

      {error && <div className="card error">{error}</div>}

      <PresetBar kind="face" currentParams={currentParams} onApply={applyPreset} />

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
            <span>顔の参照画像</span>
            <div className="file-pick">
              <button type="button" className="btn" onClick={() => void handlePick()}>
                画像を選択
              </button>
              <span className="file-pick-name">{file ? file.name : "未選択"}</span>
            </div>
          </label>
          <p className="view-desc">
            ※ 顔がはっきり写った正面向きの画像を選んでください（極端なクローズアップは避け、顔の周囲に少し余白があると確実に検出できます）。
          </p>
          {previewUrl && <img src={previewUrl} alt="顔参照" className="result-img" />}

          <PromptComposer
            kind="face"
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
            <span>顔の強さ (weight): {weight.toFixed(2)}</span>
            <input
              type="range"
              min={0.2}
              max={LIMITS.weight.max}
              step={0.05}
              value={weight}
              onChange={(e) => setWeight(Number(e.target.value))}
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
            onClick={handleGenerate}
            disabled={status === "running" || !selectedModel || file === null}
          >
            {status === "running" ? "生成中…" : "生成"}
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
          emptyText="生成結果がここに表示されます。"
        />
      </div>
    </div>
  );
}
