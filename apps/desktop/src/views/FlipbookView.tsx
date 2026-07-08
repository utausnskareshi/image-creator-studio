import { useContext, useEffect, useRef, useState } from "react";

import { MediaGrid } from "../components/MediaGrid";
import { PresetBar } from "../components/PresetBar";
import { PromptComposer } from "../components/PromptComposer";
import { api } from "../lib/api";
import { BusyContext } from "../lib/busyContext";
import { clampNumber, LIMITS } from "../lib/limits";
import type { ImageRef } from "../lib/types";
import { useGenerationJob, type MediaItem } from "../lib/useGenerationJob";

/** ランダムなシード値(0〜LIMITS.seed.max)。 */
function randomSeed(): number {
  return Math.floor(Math.random() * (LIMITS.seed.max + 1));
}

type Fmt = "gif" | "apng" | "mp4";

// コマ数の範囲(backend FLIPBOOK_MIN_FRAMES/MAX_FRAMES と一致)。
const FRAMES_MIN = 8;
const FRAMES_MAX = 16;

/** 連結(ffmpeg)に渡す設定。生成開始時にスナップショットし、完了時に使う。 */
type AssembleConfig = {
  fps: number;
  output_format: Fmt;
  pingpong: boolean;
};

/**
 * パラパラ動画(コマ割りアニメ)画面。AnimateDiff(SD1.5)+AnimateLCM で一貫した連続フレームを
 * 生成し、ffmpeg(flipbook.py)で GIF/APNG/MP4 に連結する(生成→連結の2フェーズ)。
 * 画像生成(SDXL)とは別系統で、SD1.5 チェックポイント専用。
 */
export function FlipbookView() {
  const { models, selectedModel, setSelectedModel, status, error, setError, media, images, run } =
    useGenerationJob("checkpoint", "flipbook");
  // フェーズ2(ffmpeg連結)中もナビ切替を抑止するため、busy を本Viewからも報告する。
  const setBusy = useContext(BusyContext);

  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("");
  const [frames, setFrames] = useState(16);
  const [steps, setSteps] = useState(8); // LCMは4〜8で十分
  const [cfg, setCfg] = useState(1.8); // LCMは低CFG(1〜2)
  const [seed, setSeed] = useState<number | null>(null);
  const [fps, setFps] = useState(8);
  const [format, setFormat] = useState<Fmt>("gif");
  const [pingpong, setPingpong] = useState(false);

  // フェーズ2(ffmpeg連結)の状態。
  const [animation, setAnimation] = useState<MediaItem | null>(null);
  const [assembling, setAssembling] = useState(false);
  const [assembleError, setAssembleError] = useState<string | null>(null);
  // 生成完了→自動で連結を実行するためのフラグと、開始時の設定スナップショット。
  const wantAssembleRef = useRef(false);
  const configRef = useRef<AssembleConfig>({ fps: 8, output_format: "gif", pingpong: false });

  const clampFrames = (value: number): number =>
    Math.min(FRAMES_MAX, Math.max(FRAMES_MIN, Math.round(value) || 16));

  const currentParams = (): Record<string, unknown> => ({
    prompt,
    negative_prompt: negative,
    frames,
    steps,
    cfg,
    seed,
    fps,
    format,
    pingpong,
  });

  const applyPreset = (p: Record<string, unknown>): void => {
    if (typeof p.prompt === "string") setPrompt(p.prompt);
    if (typeof p.negative_prompt === "string") setNegative(p.negative_prompt);
    if (typeof p.frames === "number") setFrames(clampFrames(p.frames));
    if (typeof p.steps === "number") setSteps(p.steps);
    if (typeof p.cfg === "number") setCfg(p.cfg);
    if (p.seed === null || typeof p.seed === "number") setSeed(p.seed);
    if (typeof p.fps === "number") setFps(Math.min(30, Math.max(1, Math.round(p.fps))));
    if (p.format === "gif" || p.format === "apng" || p.format === "mp4") setFormat(p.format);
    if (typeof p.pingpong === "boolean") setPingpong(p.pingpong);
  };

  const doAssemble = async (refs: ImageRef[], cfg2: AssembleConfig): Promise<void> => {
    setAssembling(true);
    setAssembleError(null);
    try {
      // AnimateDiff の出力は独立した複数フレームのため batch モードで連結する。
      const m = await api.generate.flipbookAssemble({
        frames: refs,
        mode: "batch",
        rows: 2,
        cols: 2,
        fps: cfg2.fps,
        output_format: cfg2.output_format,
        pingpong: cfg2.pingpong,
      });
      const url = await api.generate.imageUrl({
        filename: m.filename,
        subfolder: m.subfolder,
        type: m.type,
        kind: m.kind,
      });
      setAnimation({ url, kind: m.kind });
    } catch (e) {
      setAssembleError(e instanceof Error ? e.message : "パラパラ動画の連結に失敗しました。");
    } finally {
      setAssembling(false);
    }
  };

  // 生成中(running)に加え、連結中(assembling)も busy として報告する。
  // useGenerationJob 側の busy effect より後に登録されるため、本effectの値(running||assembling)が勝つ。
  useEffect(() => {
    setBusy(status === "running" || assembling);
    return () => setBusy(false);
  }, [status, assembling, setBusy]);

  // 生成(フレーム)完了→自動で連結する。生成エラー時は連結フラグを倒す(残留による誤発火防止)。
  useEffect(() => {
    if (status === "error") {
      wantAssembleRef.current = false;
    } else if (status === "idle" && wantAssembleRef.current && images.length > 0) {
      wantAssembleRef.current = false;
      void doAssemble(images, configRef.current);
    }
    // images/status の変化で発火。doAssemble は最新stateを参照しないようスナップショットを使う。
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status, images]);

  const handleGenerate = (): void => {
    if (!selectedModel) {
      setError("SD1.5チェックポイントが必要です。『モデル管理』からインストールしてください。");
      return;
    }
    setAnimation(null);
    setAssembleError(null);
    configRef.current = { fps, output_format: format, pingpong };
    wantAssembleRef.current = true;
    void run(() =>
      api.generate.flipbook({
        prompt,
        negative_prompt: negative,
        checkpoint: selectedModel,
        frames: clampFrames(frames),
        steps,
        cfg,
        seed: seed ?? randomSeed(),
      }),
    );
  };

  const running = status === "running";
  const busy = running || assembling;

  return (
    <div className="view">
      <h1 className="view-title">🎬 パラパラ動画</h1>
      <p className="view-desc">
        AnimateDiff(SD1.5)+AnimateLCM で一貫した連続フレームを生成し、GIF/APNG/MP4 のパラパラ動画に
        します(出力に FFmpeg を使用)。512×512・短いループ向け。プロンプトは「情景＋動き」を書くと効果的です。
      </p>

      {error && <div className="card error">{error}</div>}

      <PresetBar kind="flipbook" currentParams={currentParams} onApply={applyPreset} />

      <div className="gen-layout">
        <div className="card gen-form">
          <label className="field">
            <span>モデル (SD1.5 checkpoint)</span>
            {models.length === 0 ? (
              <span className="warn-text">
                未導入です。『モデル管理』から SD1.5 チェックポイント(ToonYou 等)をインストールしてください。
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

          <PromptComposer
            kind="flipbook"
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
              <span>コマ数</span>
              {/* 入力中はクランプしない。下限8のため毎入力でクランプすると「1」が即 8 に化け、
                  10〜16 を打てなくなるため。フォーカスを外した時点(onBlur)で 8〜16 にクランプし、
                  生成時は payload 側(handleGenerate)でも再クランプする(AnimateLCMの学習長16に合わせ品質確保)。 */}
              <input
                type="number"
                min={FRAMES_MIN}
                max={FRAMES_MAX}
                value={frames}
                onChange={(e) => setFrames(Number(e.target.value))}
                onBlur={() => setFrames((f) => clampFrames(f))}
              />
            </label>
            <label className="field">
              <span>FPS</span>
              <input
                type="number"
                min={1}
                max={30}
                value={fps}
                onChange={(e) =>
                  setFps(Math.min(30, Math.max(1, Math.round(Number(e.target.value) || 1))))
                }
              />
            </label>
            <label className="field">
              <span>出力形式</span>
              <select value={format} onChange={(e) => setFormat(e.target.value as Fmt)}>
                <option value="gif">GIF</option>
                <option value="apng">APNG</option>
                <option value="mp4">MP4</option>
              </select>
            </label>
          </div>

          <p className="view-desc">
            16コマ前後が安定。{frames}コマ ÷ {fps}fps ≈ {(frames / fps).toFixed(1)}秒
            {pingpong ? "(往復で約2倍)" : ""}
          </p>

          <label className="field-check">
            <input
              type="checkbox"
              checked={pingpong}
              onChange={(e) => setPingpong(e.target.checked)}
            />
            <span>往復ループ (ping-pong)</span>
          </label>

          <div className="field-row">
            <label className="field">
              <span>ステップ</span>
              <input
                type="number"
                min={LIMITS.flipbookSteps.min}
                max={LIMITS.flipbookSteps.max}
                value={steps}
                onChange={(e) => setSteps(Number(e.target.value))}
                onBlur={() =>
                  setSteps((s) =>
                    clampNumber(s, LIMITS.flipbookSteps.min, LIMITS.flipbookSteps.max, 1, 8),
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
                  // 既定/プリセットの 1.8(AnimateLCM 用低CFG)を 0.5刻み丸めで 2.0 へ書き換えないよう、
                  // このフィールドは 0.1 刻みで丸め、既定(fallback)も 1.8 にする。
                  setCfg((c) => clampNumber(c, LIMITS.cfg.min, LIMITS.cfg.max, 0.1, 1.8))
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
          <p className="view-desc">AnimateLCM のため ステップ4〜8・CFG 1〜2 が目安です。</p>

          <button
            type="button"
            className="btn accent"
            onClick={handleGenerate}
            disabled={busy || !selectedModel}
          >
            {running ? "生成中…" : assembling ? "アニメ化中…" : "パラパラ動画を作成"}
          </button>
        </div>

        <div className="flip-results">
          {assembleError && <div className="card error">{assembleError}</div>}
          {animation && (
            <div className="card">
              <h2 className="card-title">パラパラ動画</h2>
              {animation.kind === "video" ? (
                <video src={animation.url} controls loop autoPlay muted className="result-img" />
              ) : (
                <img src={animation.url} alt="パラパラ動画" className="result-img" />
              )}
              <p className="view-desc">『ファイル』画面から保存・管理できます。</p>
            </div>
          )}
          <MediaGrid
            media={media}
            running={busy}
            emptyText="生成したフレームがここに表示されます。"
          />
        </div>
      </div>
    </div>
  );
}
