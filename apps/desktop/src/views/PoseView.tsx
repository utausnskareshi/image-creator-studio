import { useEffect, useMemo, useState } from "react";

import { MediaGrid } from "../components/MediaGrid";
import { PresetBar } from "../components/PresetBar";
import { PromptComposer } from "../components/PromptComposer";
import { api } from "../lib/api";
import { pickImageFile } from "../lib/filePicker";
import { clampNumber, LIMITS } from "../lib/limits";
import { useGenerationJob } from "../lib/useGenerationJob";
import { useInstalledModels } from "../lib/useInstalledModels";
import { filterSelectableModels } from "../lib/viewModels";

/** ランダムなシード値(0〜LIMITS.seed.max=2^32-1)を返す。 */
function randomSeed(): number {
  // Math.random() は [0,1) のため、最大値到達には +1 が必要。
  return Math.floor(Math.random() * (LIMITS.seed.max + 1));
}

/** ポーズ変更画面(ControlNet/DWPose)。参照画像の姿勢をプロンプトの人物へ適用する。 */
export function PoseView() {
  const {
    models: checkpoints,
    selectedModel: checkpoint,
    setSelectedModel: setCheckpoint,
    status,
    error,
    setError,
    media,
    run,
  } = useGenerationJob("checkpoint", "pose");
  // ポーズで使えるのは SDXL Union ControlNet のみ。顔用(InstantID)の ControlNet は
  // 別構造・サブフォルダ配置でこのワークフローでは未検出/非互換になるため候補から除外する。
  const allControlnets = useInstalledModels("controlnet");
  const controlnets = useMemo(
    () => filterSelectableModels("pose", allControlnets),
    [allControlnets],
  );
  const [controlnet, setControlnet] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("");
  const [strength, setStrength] = useState(0.8);
  const [steps, setSteps] = useState(25);
  const [seed, setSeed] = useState<number | null>(null);
  const [usedSeed, setUsedSeed] = useState<number | null>(null);

  useEffect(() => {
    // 候補(フィルタ後)に現在値が無ければ先頭へ補正する(プリセット/フィルタ変化で候補外が残らないように)。
    const first = controlnets[0]?.primary_file ?? "";
    setControlnet((current) =>
      current && controlnets.some((m) => m.primary_file === current) ? current : first,
    );
  }, [controlnets]);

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
    negative_prompt: negative,
    checkpoint,
    controlnet,
    strength,
    steps,
    seed,
  });

  const applyPreset = (params: Record<string, unknown>): void => {
    if (typeof params.prompt === "string") setPrompt(params.prompt);
    if (typeof params.negative_prompt === "string") setNegative(params.negative_prompt);
    // 候補に在るモデルのみ復元する(候補外=この画面で非対応は無視し、現在の有効値を維持)。
    if (
      typeof params.checkpoint === "string" &&
      checkpoints.some((m) => m.primary_file === params.checkpoint)
    ) {
      setCheckpoint(params.checkpoint);
    }
    if (
      typeof params.controlnet === "string" &&
      controlnets.some((m) => m.primary_file === params.controlnet)
    ) {
      setControlnet(params.controlnet);
    }
    if (typeof params.strength === "number") setStrength(params.strength);
    if (typeof params.steps === "number") setSteps(params.steps);
    if (params.seed === null || typeof params.seed === "number") setSeed(params.seed);
  };

  const handleGenerate = (): void => {
    if (!checkpoint) {
      setError("checkpointモデルが必要です。『モデル管理』からインストールしてください。");
      return;
    }
    if (!controlnet) {
      setError("ControlNetモデルが必要です。『モデル管理』からインストールしてください。");
      return;
    }
    if (file === null) {
      setError("ポーズ参照画像を選択してください。");
      return;
    }
    const target = file;
    // シードが空欄ならランダムに決定し、生成に使った値を画面表示用に保持する。
    const usedSeedValue = seed ?? randomSeed();
    setUsedSeed(usedSeedValue);
    void run(() =>
      api.generate.pose(
        {
          prompt,
          negative_prompt: negative,
          checkpoint,
          controlnet,
          strength,
          width: 1024,
          height: 1024,
          steps,
          cfg: 7.0,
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
      <h1 className="view-title">🧍 ポーズ変更</h1>
      <p className="view-desc">
        参照画像の姿勢を抽出し、プロンプトの人物にそのポーズを適用します (ControlNet/DWPose)。
      </p>

      {error && <div className="card error">{error}</div>}

      <PresetBar kind="pose" currentParams={currentParams} onApply={applyPreset} />

      <div className="gen-layout">
        <div className="card gen-form">
          <label className="field">
            <span>モデル (checkpoint)</span>
            {checkpoints.length === 0 ? (
              <span className="warn-text">
                未導入です。『モデル管理』からインストールしてください。
              </span>
            ) : (
              <select value={checkpoint} onChange={(e) => setCheckpoint(e.target.value)}>
                {checkpoints.map((m) => (
                  <option key={m.id} value={m.primary_file ?? ""}>
                    {m.name}
                  </option>
                ))}
              </select>
            )}
          </label>

          <label className="field">
            <span>ControlNet</span>
            {controlnets.length === 0 ? (
              <span className="warn-text">
                未導入です。『モデル管理』からControlNetをインストールしてください。
              </span>
            ) : (
              <select value={controlnet} onChange={(e) => setControlnet(e.target.value)}>
                {controlnets.map((m) => (
                  <option key={m.id} value={m.primary_file ?? ""}>
                    {m.name}
                  </option>
                ))}
              </select>
            )}
          </label>

          <label className="field">
            <span>ポーズ参照画像</span>
            <div className="file-pick">
              <button type="button" className="btn" onClick={() => void handlePick()}>
                画像を選択
              </button>
              <span className="file-pick-name">{file ? file.name : "未選択"}</span>
            </div>
          </label>
          {previewUrl && <img src={previewUrl} alt="ポーズ参照" className="result-img" />}

          <PromptComposer
            kind="pose"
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
            <span>適用強度 (strength): {strength.toFixed(2)}</span>
            <input
              type="range"
              min={0.1}
              max={1.5}
              step={0.05}
              value={strength}
              onChange={(e) => setStrength(Number(e.target.value))}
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
            disabled={status === "running" || !checkpoint || !controlnet || file === null}
          >
            {status === "running" ? "生成中…" : "ポーズ適用"}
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
          emptyText="ポーズ変更の結果がここに表示されます。"
        />
      </div>
    </div>
  );
}
