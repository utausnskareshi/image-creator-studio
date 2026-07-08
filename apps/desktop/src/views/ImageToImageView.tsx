import { useEffect, useRef, useState } from "react";

import { MediaGrid } from "../components/MediaGrid";
import { PresetBar } from "../components/PresetBar";
import { PromptComposer } from "../components/PromptComposer";
import { api } from "../lib/api";
import { pickImageFile } from "../lib/filePicker";
import { clampNumber, LIMITS } from "../lib/limits";
import { useGenerationJob } from "../lib/useGenerationJob";
import { useInstalledModels } from "../lib/useInstalledModels";
import { familyOfPrimaryFile, isSameFamily, recommendedSamplingDefaults } from "../lib/viewModels";

/** ランダムなシード値(0〜LIMITS.seed.max=2^32-1)を返す。 */
function randomSeed(): number {
  // Math.random() は [0,1) のため、最大値到達には +1 が必要。
  return Math.floor(Math.random() * (LIMITS.seed.max + 1));
}

/** 画像変換画面(img2img)。入力画像＋プロンプト→変換結果を表示。 */
export function ImageToImageView() {
  const { models, selectedModel, setSelectedModel, status, error, setError, media, run } =
    useGenerationJob("checkpoint", "img2img");
  const loras = useInstalledModels("lora");
  const [lora, setLora] = useState("");
  const [tiledVae, setTiledVae] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("");
  const [denoise, setDenoise] = useState(0.6);
  const [steps, setSteps] = useState(25);
  const [cfg, setCfg] = useState(7);
  const [seed, setSeed] = useState<number | null>(null);
  const [usedSeed, setUsedSeed] = useState<number | null>(null);
  // 直近に適用したモデル族。族が変わった「遷移時」のみ CFG を既定へ調整するために保持する。
  const prevFamilyRef = useRef("");
  // 直近の「Lightning LoRA 選択状態」。選択/解除の遷移時のみステップ/CFGを調整するために保持する。
  const prevLightningRef = useRef(false);

  useEffect(() => {
    if (file === null) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // プリセットには画像以外のパラメータを保存する(画像は都度選択)。
  const currentParams = (): Record<string, unknown> => ({
    prompt,
    negative_prompt: negative,
    checkpoint: selectedModel,
    denoise,
    steps,
    cfg,
    seed,
    lora,
    tiled_vae: tiledVae,
  });

  const applyPreset = (params: Record<string, unknown>): void => {
    if (typeof params.prompt === "string") setPrompt(params.prompt);
    if (typeof params.negative_prompt === "string") setNegative(params.negative_prompt);
    // 候補に在る checkpoint のみ復元する(候補外=非互換は無視し、現在の有効値を維持)。
    const presetCheckpoint =
      typeof params.checkpoint === "string" && params.checkpoint !== "" ? params.checkpoint : null;
    let checkpointRestored = false;
    if (presetCheckpoint !== null && models.some((m) => m.primary_file === presetCheckpoint)) {
      setSelectedModel(presetCheckpoint);
      // 復元した checkpoint の族に prevFamily を合わせ、下の族遷移 effect がプリセット由来の
      // CFG を族既定値で上書きしないようにする。
      prevFamilyRef.current = familyOfPrimaryFile(models, presetCheckpoint);
      checkpointRestored = true;
    }
    if (typeof params.denoise === "number") setDenoise(params.denoise);
    // steps/CFG は「checkpoint を指定しているのに復元できなかった」プリセットに限り適用を見送る
    // (別族向けの値を現在のモデルへ当てるのを防ぐ)。checkpoint を持たないプリセット(既定プリセットは
    // モデル非依存の設計で checkpoint を含まない)では、プリセットの意図した steps/CFG を適用する。
    const applySampling = presetCheckpoint === null || checkpointRestored;
    if (applySampling) {
      if (typeof params.steps === "number") setSteps(params.steps);
      if (typeof params.cfg === "number") setCfg(params.cfg);
    }
    if (params.seed === null || typeof params.seed === "number") setSeed(params.seed);
    // LoRA は「なし」(空)か導入済みのもののみ復元。族不一致は後続の effect で解除される。
    // prevLightning の同期は steps/CFG を実際に適用した場合のみ行う。適用を見送った場合に同期して
    // しまうと、Lightning 遷移 effect が発火せず「Lightning LoRA+標準25/7」等の破綻設定が残るため、
    // 同期せず effect の遷移調整(8/1 化・既定復帰)に委ねる。
    if (params.lora === "") {
      setLora("");
      if (applySampling) {
        prevLightningRef.current = false;
      }
    } else if (typeof params.lora === "string" && loras.some((l) => l.primary_file === params.lora)) {
      setLora(params.lora);
      if (applySampling) {
        const restored = loras.find((l) => l.primary_file === params.lora);
        prevLightningRef.current = (restored?.id ?? "").includes("lightning");
      }
    }
    if (typeof params.tiled_vae === "boolean") setTiledVae(params.tiled_vae);
  };

  // 選択中 checkpoint と同系統(family)の LoRA のみ候補に出す(FLUX×SDXL LoRA 等の非互換適用を防ぐ)。
  const checkpointFamily = familyOfPrimaryFile(models, selectedModel);
  const compatibleLoras = loras.filter((l) => isSameFamily(l.family, checkpointFamily));

  // checkpoint 変更等で選択中 LoRA が族不一致になった場合は選択を解除する。
  useEffect(() => {
    if (
      lora &&
      !loras.some((l) => l.primary_file === lora && isSameFamily(l.family, checkpointFamily))
    ) {
      setLora("");
    }
  }, [loras, checkpointFamily, lora]);

  // 選択モデルの族が変わったとき、CFG のみ族の推奨値へ調整する(FLUXは backend が cfg=1.0 を
  // 強制するため表示も 1 に合わせ、誤解を防ぐ)。steps は img2img では denoise により実効数が
  // 変わるため既定へは戻さない(過少ステップ化を避ける)。「遷移時」のみ作用させ手動値は維持する。
  useEffect(() => {
    const fam = familyOfPrimaryFile(models, selectedModel);
    if (fam !== prevFamilyRef.current) {
      setCfg(recommendedSamplingDefaults(fam).cfg);
      prevFamilyRef.current = fam;
    }
  }, [selectedModel, models]);

  // 高速化(Lightning)LoRA を選択/解除したとき、ステップ/CFGを高速生成前提へ自動調整する。
  // Lightning LoRA は少ステップ(8)・CFG=1 で使う設計(カタログ説明の高速生成)で、標準の 25/7 のまま
  // だと露出過多で破綻する。選択は明示操作のため、族遷移では触れない steps もここでは調整する。
  // 選択時は 8/1 へ寄せ、解除時は現在のモデル族の推奨初期値へ戻す。「遷移時」のみ作用させ手動値は維持する。
  useEffect(() => {
    const selectedLora = loras.find((l) => l.primary_file === lora);
    const isLightning = (selectedLora?.id ?? "").includes("lightning");
    if (isLightning !== prevLightningRef.current) {
      if (isLightning) {
        setSteps(8);
        setCfg(1);
      } else {
        const defaults = recommendedSamplingDefaults(familyOfPrimaryFile(models, selectedModel));
        setSteps(defaults.steps);
        setCfg(defaults.cfg);
      }
      prevLightningRef.current = isLightning;
    }
  }, [lora, loras, models, selectedModel]);

  const handleGenerate = (): void => {
    if (!selectedModel) {
      setError("checkpointモデルが必要です。『モデル管理』からインストールしてください。");
      return;
    }
    if (file === null) {
      setError("入力画像を選択してください。");
      return;
    }
    const target = file;
    const selected = models.find((m) => m.primary_file === selectedModel);
    const isFlux = (selected?.family ?? "").toUpperCase().startsWith("FLUX");
    const selectedLora = loras.find((l) => l.primary_file === lora);
    const isLightning = (selectedLora?.id ?? "").includes("lightning");
    const scheduler = isFlux ? "simple" : isLightning ? "sgm_uniform" : "normal";
    // シードが空欄ならランダムに決定し、生成に使った値を画面表示用に保持する。
    const usedSeedValue = seed ?? randomSeed();
    setUsedSeed(usedSeedValue);
    void run(() =>
      api.generate.img2img(
        {
          prompt,
          negative_prompt: negative,
          checkpoint: selectedModel,
          width: 1024,
          height: 1024,
          steps,
          cfg,
          sampler_name: "euler",
          scheduler,
          seed: usedSeedValue,
          batch_size: 1,
          denoise,
          lora: lora || null,
          lora_strength: 1.0,
          tiled_vae: tiledVae,
          model_family: isFlux ? "flux" : "sdxl",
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
      <h1 className="view-title">🔁 画像変換</h1>
      <p className="view-desc">画像から別の画像を生成します (img2img)。</p>

      {error && <div className="card error">{error}</div>}

      <PresetBar kind="img2img" currentParams={currentParams} onApply={applyPreset} />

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

          {compatibleLoras.length > 0 && (
            <label className="field">
              <span>高速化LoRA (任意)</span>
              <select value={lora} onChange={(e) => setLora(e.target.value)}>
                <option value="">なし</option>
                {compatibleLoras.map((m) => (
                  <option key={m.id} value={m.primary_file ?? ""}>
                    {m.name}
                  </option>
                ))}
              </select>
              <span className="field-note">
                高速化LoRAは少ないステップで生成を速める仕組みです(選択時にステップ・CFGを自動調整)。その分、通常より画像の精細さが下がることがあります。画質を優先する場合は「なし」を選んでください。
              </span>
            </label>
          )}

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
            kind="img2img"
            family={checkpointFamily}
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
              min={0.2}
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
              <span>CFG</span>
              <input
                type="number"
                min={LIMITS.cfg.min}
                max={LIMITS.cfg.max}
                step={LIMITS.cfg.step}
                value={cfg}
                onChange={(e) => setCfg(Number(e.target.value))}
                onBlur={() =>
                  setCfg((c) => clampNumber(c, LIMITS.cfg.min, LIMITS.cfg.max, LIMITS.cfg.step, 7))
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

          <label className="field-check">
            <input
              type="checkbox"
              checked={tiledVae}
              onChange={(e) => setTiledVae(e.target.checked)}
            />
            <span>タイルVAE (VRAM節約・大きい画像向け)</span>
          </label>

          <button
            type="button"
            className="btn accent"
            onClick={handleGenerate}
            disabled={status === "running" || !selectedModel || file === null}
          >
            {status === "running" ? "生成中…" : "変換"}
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
          emptyText="変換結果がここに表示されます。"
        />
      </div>
    </div>
  );
}
