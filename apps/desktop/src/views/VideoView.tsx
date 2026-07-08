import { useEffect, useState } from "react";

import { MediaGrid } from "../components/MediaGrid";
import { PresetBar } from "../components/PresetBar";
import { PromptComposer } from "../components/PromptComposer";
import { api } from "../lib/api";
import { pickImageFile } from "../lib/filePicker";
import { clampNumber, clampVideoLength, LIMITS } from "../lib/limits";
import { useGenerationJob } from "../lib/useGenerationJob";

/** ランダムなシード値(0〜LIMITS.seed.max=2^32-1)を返す。 */
function randomSeed(): number {
  // Math.random() は [0,1) のため、最大値到達には +1 が必要。
  return Math.floor(Math.random() * (LIMITS.seed.max + 1));
}

/** 動画生成画面(Image-to-Video)。入力画像から動画を生成する。 */
export function VideoView() {
  const { models, selectedModel, setSelectedModel, status, error, setError, media, run } =
    useGenerationJob("video", "i2v");
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [prompt, setPrompt] = useState("");
  const [length, setLength] = useState(49);
  // Wan2.2 TI2V-5B のネイティブは 24fps(公式: 121フレーム=5秒)。16 だとモーションが約1.5倍遅くなる。
  // fps は生成負荷に無関係(SaveWEBM の再生レートのみ)のため、既定は 24 にする。
  const [fps, setFps] = useState(24);
  const [steps, setSteps] = useState(20);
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

  const currentParams = (): Record<string, unknown> => ({
    prompt,
    diffusion_model: selectedModel,
    length,
    fps,
    steps,
    seed,
  });

  const applyPreset = (params: Record<string, unknown>): void => {
    if (typeof params.prompt === "string") setPrompt(params.prompt);
    // 候補に存在するモデルのみ復元する(候補外の値は無視し、非互換投入を防ぐ)。
    if (
      typeof params.diffusion_model === "string" &&
      models.some((m) => m.primary_file === params.diffusion_model)
    ) {
      setSelectedModel(params.diffusion_model);
    }
    if (typeof params.length === "number") setLength(params.length);
    if (typeof params.fps === "number") setFps(params.fps);
    if (typeof params.steps === "number") setSteps(params.steps);
    if (params.seed === null || typeof params.seed === "number") setSeed(params.seed);
  };

  const handleGenerate = (): void => {
    if (!selectedModel) {
      setError("動画モデルが必要です。『モデル管理』からインストールしてください。");
      return;
    }
    if (file === null) {
      setError("入力画像を選択してください。");
      return;
    }
    const target = file;
    // シードが空欄ならランダムに決定し、生成に使った値を画面表示用に保持する。
    const usedSeedValue = seed ?? randomSeed();
    setUsedSeed(usedSeedValue);
    void run(() =>
      api.generate.i2v(
        {
          prompt,
          negative_prompt: "",
          diffusion_model: selectedModel,
          width: 704,
          height: 480,
          length,
          steps,
          cfg: 5.0,
          seed: usedSeedValue,
          fps,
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
      <h1 className="view-title">🎞 動画生成</h1>
      <p className="view-desc">静止画から動画を生成します (Image-to-Video)。</p>

      {error && <div className="card error">{error}</div>}

      <PresetBar kind="i2v" currentParams={currentParams} onApply={applyPreset} />

      <div className="gen-layout">
        <div className="card gen-form">
          <label className="field">
            <span>動画モデル</span>
            {models.length === 0 ? (
              <span className="warn-text">
                未導入です。『モデル管理』から動画モデルをインストールしてください。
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

          <PromptComposer
            kind="i2v"
            getCurrentPrompt={() => prompt}
            onApply={(r) => setPrompt(r.prompt)}
          />
          <label className="field">
            <span>プロンプト(動きの指示)</span>
            <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={2} />
          </label>

          <div className="field-row">
            <label className="field">
              <span>フレーム数</span>
              <input
                type="number"
                min={LIMITS.videoLength.min}
                max={LIMITS.videoLength.max}
                step={LIMITS.videoLength.step}
                value={length}
                onChange={(e) => setLength(Number(e.target.value))}
                onBlur={() => setLength((l) => clampVideoLength(l, 49))}
              />
            </label>
            <label className="field">
              <span>FPS</span>
              <input
                type="number"
                min={LIMITS.fps.min}
                max={LIMITS.fps.max}
                value={fps}
                onChange={(e) => setFps(Number(e.target.value))}
                onBlur={() => setFps((f) => clampNumber(f, LIMITS.fps.min, LIMITS.fps.max, 1, 24))}
              />
            </label>
          </div>

          <div className="field-row">
            <label className="field">
              <span>ステップ</span>
              <input
                type="number"
                min={LIMITS.videoSteps.min}
                max={LIMITS.videoSteps.max}
                value={steps}
                onChange={(e) => setSteps(Number(e.target.value))}
                onBlur={() =>
                  setSteps((s) => clampNumber(s, LIMITS.videoSteps.min, LIMITS.videoSteps.max, 1, 30))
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

          <p className="model-sub">長さの目安: {(length / Math.max(fps, 1)).toFixed(1)} 秒</p>

          <button
            type="button"
            className="btn accent"
            onClick={handleGenerate}
            disabled={status === "running" || !selectedModel || file === null}
          >
            {status === "running" ? "生成中…" : "動画を生成"}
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
          emptyText="生成した動画がここに表示されます。"
        />
      </div>
    </div>
  );
}
