// backend(FastAPI)のレスポンスに対応するフロント側の型定義。

/** ヘルスチェック応答。 */
export type Health = {
  status: string;
  version: string;
};

/** GPU 1基分の VRAM 情報(単位: MiB)。 */
export type GpuInfo = {
  index: number;
  name: string;
  total_mib: number;
  used_mib: number;
  free_mib: number;
};

/** OS/CPU/RAM/GPU のシステム概況。 */
export type SystemInfo = {
  os: string;
  cpu_count: number;
  ram_total_mib: number;
  ram_available_mib: number;
  gpus: GpuInfo[];
};

/** カタログ1件＋実機での状態(インストール有無・VRAM適合)。 */
export type ModelStatus = {
  id: string;
  name: string;
  type: string;
  family: string;
  description: string;
  license: string;
  commercial_use: boolean;
  vram_min_mib: number;
  quant: string | null;
  recommended: boolean;
  verified: boolean;
  size_mb: number;
  installed: boolean;
  fits_vram: boolean;
  primary_file: string | null;
};

/** モデルのダウンロード進捗。 */
export type DownloadProgress = {
  model_id: string;
  state: string;
  downloaded_bytes: number;
  total_bytes: number;
  current_file: string;
  error: string | null;
};

/** エンジン(ComfyUI)の構築状態とセットアップ進捗。 */
export type EngineStatus = {
  ready: boolean;
  state: string;
  current_step: string | null;
  completed_steps: string[];
  error: string | null;
};

/** ComfyUIプロセスの稼働状態。 */
export type EngineRunning = {
  process_alive: boolean;
  api_ready: boolean;
};

/** 低メモリモード(ComfyUIに --cache-none を付与)の設定。 */
export type LowMemoryMode = {
  enabled: boolean;
};

/** 出力フォルダ内の生成物ファイル。 */
export type FileItem = {
  filename: string;
  subfolder: string;
  kind: string; // "image" | "video"
  size_bytes: number;
  modified: number; // 最終更新(epoch秒)
};

/** 出力ファイル一覧と出力フォルダの絶対パス。 */
export type FileList = {
  directory: string;
  files: FileItem[];
};

/** インストール済みモデルのディスク使用量。 */
export type DiskUsage = {
  installed_count: number;
  used_mb: number;
};

/** 生成パラメータ(backendの GenerationParams に対応)。 */
export type GenerationParams = {
  prompt: string;
  negative_prompt: string;
  checkpoint: string;
  width: number;
  height: number;
  steps: number;
  cfg: number;
  sampler_name: string;
  scheduler: string;
  seed: number;
  batch_size: number;
  denoise: number;
  lora?: string | null;
  lora_strength?: number;
  tiled_vae?: boolean;
  model_family?: string;
};

/** 生成画像/動画の参照。 */
export type ImageRef = {
  filename: string;
  subfolder: string;
  type: string;
  kind: string;
};

/** 生成投入の応答。 */
export type SubmitOut = {
  prompt_id: string;
};

/** 生成結果(state は running / completed / error)。 */
export type ResultOut = {
  state: string;
  images: ImageRef[];
  error: string | null;
};

/** 動画生成(I2V)パラメータ。 */
export type VideoParams = {
  prompt: string;
  negative_prompt: string;
  diffusion_model: string;
  width: number;
  height: number;
  length: number;
  steps: number;
  cfg: number;
  seed: number;
  fps: number;
};

/** ポーズ変更(ControlNet)パラメータ。 */
export type PoseParams = {
  prompt: string;
  negative_prompt: string;
  checkpoint: string;
  controlnet: string;
  strength: number;
  width: number;
  height: number;
  steps: number;
  cfg: number;
  seed: number;
};

/** 顔固定(InstantID)パラメータ。 */
export type FaceParams = {
  prompt: string;
  negative_prompt: string;
  checkpoint: string;
  instantid_model: string;
  instantid_controlnet: string;
  weight: number;
  width: number;
  height: number;
  steps: number;
  cfg: number;
  seed: number;
};

/** アップスケールパラメータ。 */
export type UpscaleParams = {
  upscale_model: string;
};

/** 生成プリセット(パラメータ保存)。 */
export type Preset = {
  id: string;
  name: string;
  kind: string;
  params: Record<string, unknown>;
  created_at: number;
};

/** インペイント(部分再生成)パラメータ。 */
export type InpaintParams = {
  prompt: string;
  negative_prompt: string;
  checkpoint: string;
  denoise: number;
  steps: number;
  cfg: number;
  seed: number;
  grow_mask: number;
};

/** プロンプト生成用ローカルLLM 1件の状態。 */
export type LlmModel = {
  id: string;
  name: string;
  size_mb: number;
  installed: boolean;
  selected: boolean;
};

/** プロンプト生成LLMの全体状態(各画面のボタン活性条件 ready を含む)。 */
export type LlmStatus = {
  runtime_available: boolean;
  runtime_state: string; // absent / installing / available / error
  runtime_error: string | null;
  ready: boolean;
  selected: string | null;
  models: LlmModel[];
};

/** 日本語→英語プロンプト生成の結果。 */
export type PromptGenResult = {
  prompt: string;
  negative_prompt: string;
};

/** Z-Image-Turbo の生成パラメータ(SDXL/FLUXとは別アーキ・専用エンドポイント)。 */
export type ZImageParams = {
  prompt: string;
  negative_prompt: string;
  diffusion_model: string; // 拡散モデルのファイル名(=選択モデルのprimary_file)
  width: number;
  height: number;
  steps: number;
  cfg: number;
  seed: number;
};

/** パラパラ動画(AnimateDiff+AnimateLCM)のフレーム生成パラメータ。512×512固定・SD1.5。 */
export type FlipbookGenParams = {
  prompt: string;
  negative_prompt: string;
  checkpoint: string; // SD1.5 チェックポイントのファイル名
  frames: number; // 生成コマ数(8〜16。AnimateLCM学習長に合わせる)
  steps: number; // LCMは4〜8で十分
  cfg: number; // LCMは低CFG(1〜2)
  seed: number;
};

/** パラパラ動画の組み立てリクエスト。 */
export type FlipbookAssembleParams = {
  frames: ImageRef[]; // grid: グリッド画像1枚 / batch: コマ画像N枚
  mode: string; // "grid" | "batch"
  rows: number;
  cols: number;
  fps: number;
  output_format: string; // "gif" | "apng" | "mp4"
  pingpong: boolean;
};

/** パラパラ動画の出力メディア参照。 */
export type FlipbookMedia = {
  filename: string;
  subfolder: string;
  type: string;
  kind: string; // "image"(GIF/APNG) または "video"(MP4)
};
