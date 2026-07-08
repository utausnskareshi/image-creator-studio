import { useEffect, useRef, useState } from "react";

import { MediaGrid } from "../components/MediaGrid";
import { PresetBar } from "../components/PresetBar";
import { PromptComposer } from "../components/PromptComposer";
import { api } from "../lib/api";
import { clampNumber, LIMITS } from "../lib/limits";
import { useGenerationJob } from "../lib/useGenerationJob";
import { useInstalledModels } from "../lib/useInstalledModels";
import { familyOfPrimaryFile, isSameFamily, recommendedSamplingDefaults } from "../lib/viewModels";

/** ランダムなシード値(0〜LIMITS.seed.max=2^32-1)を返す。 */
function randomSeed(): number {
  // Math.random() は [0,1) のため、最大値到達には +1 が必要。
  return Math.floor(Math.random() * (LIMITS.seed.max + 1));
}

/** 画像生成画面(text-to-image)。プロンプト/パラメータ入力→生成→結果表示。 */
export function GenerateView() {
  const { models, selectedModel, setSelectedModel, status, error, setError, media, run } =
    useGenerationJob("checkpoint", "generate");
  const loras = useInstalledModels("lora");
  const [lora, setLora] = useState("");
  const [tiledVae, setTiledVae] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("");
  const [width, setWidth] = useState(1024);
  const [height, setHeight] = useState(1024);
  const [steps, setSteps] = useState(25);
  const [cfg, setCfg] = useState(7);
  const [seed, setSeed] = useState<number | null>(null);
  const [usedSeed, setUsedSeed] = useState<number | null>(null);
  // 直近に適用したモデル族。族が変わった「遷移時」のみステップ/CFGを既定へ調整するために保持する。
  const prevFamilyRef = useRef("");
  // 直近の「Lightning LoRA 選択状態」。選択/解除の遷移時のみステップ/CFGを調整するために保持する。
  const prevLightningRef = useRef(false);

  // プリセット保存用に現在のパラメータを集約する(seedを含む=同じキャラ再現の要)。
  const currentParams = (): Record<string, unknown> => ({
    prompt,
    negative_prompt: negative,
    checkpoint: selectedModel,
    width,
    height,
    steps,
    cfg,
    seed,
    lora,
    tiled_vae: tiledVae,
  });

  // プリセット読込時にフォームへ復元する。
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
      // steps/CFG を族既定値で上書き(クロバー)しないようにする。
      prevFamilyRef.current = familyOfPrimaryFile(models, presetCheckpoint);
      checkpointRestored = true;
    }
    if (typeof params.width === "number") setWidth(params.width);
    if (typeof params.height === "number") setHeight(params.height);
    // steps/CFG は「checkpoint を指定しているのに復元できなかった」プリセットに限り適用を見送る
    // (別族向けの値、例: 蒸留用 4step/CFG1 を通常SDXLへ当てるのを防ぐ)。checkpoint を持たない
    // プリセット(既定プリセット280件はモデル非依存の設計で checkpoint を含まない)では、プリセットの
    // 意図した steps/CFG をそのまま適用する。
    const applySampling = presetCheckpoint === null || checkpointRestored;
    if (applySampling) {
      if (typeof params.steps === "number") setSteps(params.steps);
      if (typeof params.cfg === "number") setCfg(params.cfg);
    }
    if (params.seed === null || typeof params.seed === "number") setSeed(params.seed);
    // LoRA は「なし」(空)か導入済みのもののみ復元。族不一致は後続の effect で解除される。
    // prevLightning の同期は steps/CFG を実際に適用した場合のみ行う(適用済みの値を Lightning 遷移
    // effect が 8/1 や既定値で上書きしないようにするため)。適用を見送った場合に同期してしまうと、
    // effect の遷移調整が発火せず「Lightning LoRA+標準25/7」等の破綻設定が残るため、同期せず
    // effect に委ねる(LoRA選択の遷移として 8/1 化・既定復帰が働く)。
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

  // 選択モデルの族が変わったとき、その族の推奨初期値(ステップ/CFG)へ自動調整する。
  // - Z-Image(Turbo): 蒸留のため少ステップ(8)・CFG=1。
  // - FLUX(schnell): 蒸留4ステップ。CFGは backend で 1.0 固定のため表示も 1 に合わせる
  //   (標準25ステップのままだと蒸留モデルを無駄に長く回すため、8GB機では必須の調整)。
  // - その他(SDXL等): 標準(25/7)。
  // 「族の遷移時」のみ作用させ、同一族内での手動調整・プリセット復元値は維持する。
  useEffect(() => {
    const fam = familyOfPrimaryFile(models, selectedModel);
    if (fam !== prevFamilyRef.current) {
      const defaults = recommendedSamplingDefaults(fam);
      setCfg(defaults.cfg);
      setSteps(defaults.steps);
      prevFamilyRef.current = fam;
    }
  }, [selectedModel, models]);

  // 高速化(Lightning)LoRA を選択/解除したとき、ステップ/CFGを高速生成前提へ自動調整する。
  // Lightning LoRA は少ステップ(8)・CFG=1 で使う設計(カタログ説明の高速生成)で、標準の 25/7 のまま
  // だと露出過多で破綻する。選択時は 8/1 へ寄せ、解除時は現在のモデル族の推奨初期値へ戻す。
  // 「選択状態の遷移時」のみ作用させ、同一状態での手動調整・プリセット復元値は維持する。族遷移 effect
  // より後に置き、族変更と同時に Lightning が有効な場合は Lightning 側の値を優先させる。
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
    // シードが空欄ならランダムに決定し、生成に使った値を画面表示用に保持する。
    const usedSeedValue = seed ?? randomSeed();
    setUsedSeed(usedSeedValue);
    // Z-Image は SDXL/FLUX と別アーキのため専用ワークフロー(別エンドポイント)へルーティングする。
    if (checkpointFamily === "Z-Image") {
      void run(() =>
        api.generate.zimage({
          prompt,
          negative_prompt: negative,
          diffusion_model: selectedModel,
          width,
          height,
          steps,
          cfg,
          seed: usedSeedValue,
        }),
      );
      return;
    }
    // 選択モデルのファミリーと高速化LoRAの有無からスケジューラ等を自動調整する。
    const selected = models.find((m) => m.primary_file === selectedModel);
    const isFlux = (selected?.family ?? "").toUpperCase().startsWith("FLUX");
    const selectedLora = loras.find((l) => l.primary_file === lora);
    const isLightning = (selectedLora?.id ?? "").includes("lightning");
    const scheduler = isFlux ? "simple" : isLightning ? "sgm_uniform" : "normal";
    void run(() =>
      api.generate.text2img({
        prompt,
        negative_prompt: negative,
        checkpoint: selectedModel,
        width,
        height,
        steps,
        cfg,
        sampler_name: "euler",
        scheduler,
        seed: usedSeedValue,
        batch_size: 1,
        denoise: 1.0,
        lora: lora || null,
        lora_strength: 1.0,
        tiled_vae: tiledVae,
        model_family: isFlux ? "flux" : "sdxl",
      }),
    );
  };

  return (
    <div className="view">
      <h1 className="view-title">🖼 画像生成</h1>
      <p className="view-desc">
        テキストから画像を生成します (text-to-image)。プリセット保存で同じキャラ/設定(seed)を再利用できます。
      </p>

      {error && <div className="card error">{error}</div>}

      <PresetBar kind="text2img" currentParams={currentParams} onApply={applyPreset} />

      <div className="gen-layout">
        <div className="card gen-form">
          <label className="field">
            <span>モデル (checkpoint)</span>
            {models.length === 0 ? (
              <span className="warn-text">
                未導入です。『モデル管理』からcheckpointをインストールしてください。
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

          <PromptComposer
            kind="text2img"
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

          <div className="field-row">
            <label className="field">
              <span>幅</span>
              <input
                type="number"
                min={LIMITS.imageDim.min}
                max={LIMITS.imageDim.max}
                step={LIMITS.imageDim.step}
                value={width}
                onChange={(e) => setWidth(Number(e.target.value))}
                onBlur={() =>
                  setWidth((w) =>
                    clampNumber(w, LIMITS.imageDim.min, LIMITS.imageDim.max, LIMITS.imageDim.step, 1024),
                  )
                }
              />
            </label>
            <label className="field">
              <span>高さ</span>
              <input
                type="number"
                min={LIMITS.imageDim.min}
                max={LIMITS.imageDim.max}
                step={LIMITS.imageDim.step}
                value={height}
                onChange={(e) => setHeight(Number(e.target.value))}
                onBlur={() =>
                  setHeight((h) =>
                    clampNumber(h, LIMITS.imageDim.min, LIMITS.imageDim.max, LIMITS.imageDim.step, 1024),
                  )
                }
              />
            </label>
          </div>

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
                  setSteps((s) =>
                    clampNumber(s, LIMITS.imageSteps.min, LIMITS.imageSteps.max, 1, 25),
                  )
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

          {/* Z-Image は専用WF(通常VAEDecode)でタイルVAE非対応のため、該当時は出さない。 */}
          {checkpointFamily !== "Z-Image" && (
            <label className="field-check">
              <input
                type="checkbox"
                checked={tiledVae}
                onChange={(e) => setTiledVae(e.target.checked)}
              />
              <span>タイルVAE (VRAM節約・大きい画像向け)</span>
            </label>
          )}

          <button
            type="button"
            className="btn accent"
            onClick={handleGenerate}
            disabled={status === "running" || !selectedModel}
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
