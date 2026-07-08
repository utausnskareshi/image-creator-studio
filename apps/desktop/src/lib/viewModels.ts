// 画面(ビュー)と必要モデル/エンジンの対応関係を一元管理する設定。
// - 各画面が表示可能になるために必要なモデル種別(requiredTypes)
// - 各画面の動作にエンジン(ComfyUI)起動が必要か(requiresEngine)
// - モデル種別 → 対応画面(モデル管理のタグ/フィルタ用)
// App と ModelsView の双方がこの定義を共有する。

import type { ModelStatus } from "./types";

/** メイン領域に表示するビューの種類。 */
export type ViewKey =
  | "files"
  | "generate"
  | "img2img"
  | "pose"
  | "face"
  | "i2v"
  | "upscale"
  | "inpaint"
  | "removebg"
  | "flipbook"
  | "models"
  | "settings"
  | "help";

/** ナビ項目のメタ情報。 */
export type ViewMeta = {
  key: ViewKey;
  label: string;
  icon: string;
  desc: string;
  /** この画面を表示するために最低1つずつ導入が必要なモデル種別。空配列=モデル不要。 */
  requiredTypes: string[];
  /**
   * この画面が必須とする「具体的なカタログモデルID」。
   * ワークフローが特定モデルをハードコード参照する画面(顔=InstantID、動画=Wan2.2)で、
   * 種別だけでは不足を検知できない(同一種別の別モデルでは動かない)ため個別に指定する。
   */
  requiredModelIds?: string[];
  /**
   * 必須種別の「族(family)」制約。指定時は requiredTypes の各種別について同 family の
   * 導入モデルが必要(例: pose/face は SDXL 専用ワークフローのため "SDXL")。これが無いと
   * 「checkpoint 種別はあるが族違い(FLUX)で実際には動かない」のにナビが有効化されてしまう。
   */
  requiredFamily?: string;
  /** この画面の動作にエンジン(ComfyUI)の起動が必要か。 */
  requiresEngine: boolean;
};

/** 全ビューの定義(ナビゲーションの並び順でもある)。 */
export const VIEWS: ViewMeta[] = [
  {
    key: "generate",
    label: "画像生成",
    icon: "🖼",
    desc: "テキストから画像を生成 (text-to-image)",
    requiredTypes: ["checkpoint"],
    requiresEngine: true,
  },
  {
    key: "img2img",
    label: "画像変換",
    icon: "🔁",
    desc: "画像から別の画像を生成 (img2img)",
    requiredTypes: ["checkpoint"],
    requiresEngine: true,
  },
  {
    key: "pose",
    label: "ポーズ変更",
    icon: "🧍",
    desc: "参照画像の姿勢を適用 (ControlNet)",
    // ポーズは SDXL Union ControlNet を SetUnionControlNetType(openpose)で使う。
    // controlnet 種別は顔用(InstantID)と共有のため、具体IDで Union の導入を判定する
    // (InstantID用 ControlNet は別構造・サブフォルダ配置で本ワークフローでは動かない)。
    requiredTypes: ["checkpoint"],
    // Union ControlNet に加え、姿勢抽出に使う DWPose の二次モデルも必須にする
    // (未導入だと実行時DLが走り、Windowsのパス長超過やオフラインで失敗するため)。
    requiredModelIds: ["sdxl-union-controlnet", "dwpose-annotator"],
    requiredFamily: "SDXL",
    requiresEngine: true,
  },
  {
    key: "face",
    label: "顔を保つ",
    icon: "🧑",
    desc: "顔の同一性を保って生成 (InstantID)",
    requiredTypes: ["checkpoint"],
    // 顔ワークフローは特定の InstantID モデルをハードコード参照する。controlnet 種別は
    // 他用途(pose の Union 等)と共有のため、具体IDで導入を判定する。
    requiredModelIds: ["instantid-ipadapter", "instantid-controlnet", "insightface-antelopev2"],
    requiredFamily: "SDXL",
    requiresEngine: true,
  },
  {
    key: "i2v",
    label: "動画生成",
    icon: "🎞",
    desc: "静止画から動画を生成 (Image-to-Video)",
    requiredTypes: [],
    // 動画ワークフローは Wan2.2 の umt5/専用VAE をハードコード参照する(同モデルの構成ファイル)。
    requiredModelIds: ["wan22-ti2v-5b"],
    requiresEngine: true,
  },
  {
    key: "upscale",
    label: "高解像度化",
    icon: "🔍",
    desc: "画像を拡大 (アップスケール)",
    requiredTypes: ["upscale_model"],
    requiresEngine: true,
  },
  {
    key: "inpaint",
    label: "部分修正",
    icon: "🩹",
    desc: "マスク部分を再生成 (インペイント)",
    requiredTypes: ["checkpoint"],
    // backend の inpaint ワークフローは SDXL 専用(FluxGuidance/cfg=1 の分岐が無い)。
    // FLUX を候補・ゲーティングから除外し、SDXL checkpoint の導入を必須にする。
    requiredFamily: "SDXL",
    requiresEngine: true,
  },
  {
    key: "removebg",
    label: "背景除去",
    icon: "✂",
    desc: "画像の背景を除去",
    requiredTypes: [],
    // rembg ノードが使う u2net 重みをカタログ経由で data_dir 配下へ導入させ、未導入なら無効化する
    // (二次モデルが無いと押下後に ComfyUI 側でDL試行→オフライン失敗・data_dir 外残留になるため)。
    requiredModelIds: ["u2net-rembg"],
    requiresEngine: true,
  },
  {
    key: "flipbook",
    label: "パラパラ動画",
    icon: "🎬",
    desc: "AnimateDiff(SD1.5)で連続フレームを生成し GIF/APNG/MP4 のパラパラ動画を作成",
    // SD1.5 専用。AnimateLCM(モーション+LoRA)と ffmpeg(いずれもモデル管理でDL)が必須。
    requiredTypes: ["checkpoint"],
    requiredFamily: "SD1.5",
    requiredModelIds: ["animatelcm-motion", "animatelcm-lora", "ffmpeg"],
    requiresEngine: true,
  },
  {
    key: "files",
    label: "ファイル",
    icon: "🗂",
    desc: "生成した画像・動画を管理",
    requiredTypes: [],
    requiresEngine: false,
  },
  {
    key: "models",
    label: "モデル管理",
    icon: "📦",
    desc: "生成AIモデルのインストール / 削除",
    requiredTypes: [],
    requiresEngine: false,
  },
  {
    key: "settings",
    label: "設定",
    icon: "⚙",
    desc: "アプリの設定",
    requiredTypes: [],
    requiresEngine: false,
  },
  {
    key: "help",
    label: "ヘルプ",
    icon: "❓",
    desc: "使い方・制限事項・トラブル対応",
    // モデル/エンジン不要で常時利用可能(requiredTypes 空・requiresEngine=false)。
    requiredTypes: [],
    requiresEngine: false,
  },
];

/** 生成系(モデル/エンジン依存)の画面キー一覧。モデル管理/設定を除く。 */
export const GENERATION_VIEW_KEYS: ViewKey[] = [
  "generate",
  "img2img",
  "pose",
  "face",
  "i2v",
  "upscale",
  "inpaint",
  "removebg",
  "flipbook",
];

/** 常時利用可能(モデル/エンジン不要)なユーティリティ画面。ナビ下部にまとめて表示する。 */
export const UTILITY_VIEW_KEYS: ViewKey[] = ["files", "models", "settings", "help"];

/**
 * モデル種別 → その種別が使われる画面キー。
 * モデルカードの「対応画面」タグと画面フィルタに使う(必須/任意の双方を含む)。
 */
export const TYPE_TO_VIEW_KEYS: Record<string, ViewKey[]> = {
  checkpoint: ["generate", "img2img", "inpaint", "pose", "face"],
  controlnet: ["pose", "face"],
  ipadapter: ["face"],
  insightface: ["face"],
  video: ["i2v"],
  upscale_model: ["upscale"],
  lora: ["generate", "img2img"],
  tool: ["flipbook"],
  motion_module: ["flipbook"],
  // 注: vae / text_encoder / clip_vision / diffusion_model は現行ワークフローで外部ローダ経由の
  // 参照が無い(checkpoint内蔵VAE・単一fp8 checkpoint を使用)ため、対応画面マッピングを持たない。
  // 該当モデル(sdxl-vae 等)は「対応画面なし」として扱い、モデル管理では常時表示する(viewsForModel→[])。
};

/** モデル種別の日本語ラベル(必要モデルの表示用)。 */
const TYPE_LABEL: Record<string, string> = {
  checkpoint: "チェックポイント",
  controlnet: "ControlNet",
  ipadapter: "InstantID",
  insightface: "InsightFace",
  video: "動画モデル",
  upscale_model: "アップスケール",
  lora: "LoRA",
  vae: "VAE",
  text_encoder: "テキストエンコーダ",
};

/** ビューのラベルを返す。 */
export function viewLabel(key: ViewKey): string {
  return VIEWS.find((v) => v.key === key)?.label ?? key;
}

/** 具体モデルIDの日本語ラベル(ナビのヒント表示用)。 */
const MODEL_ID_LABEL: Record<string, string> = {
  "sdxl-union-controlnet": "SDXL Union ControlNet",
  "dwpose-annotator": "DWPose 姿勢検出",
  "u2net-rembg": "背景除去モデル(u2net)",
  "instantid-ipadapter": "InstantID(ip-adapter)",
  "instantid-controlnet": "InstantID ControlNet",
  "insightface-antelopev2": "InsightFace(antelopev2)",
  "wan22-ti2v-5b": "Wan2.2 動画モデル",
  ffmpeg: "FFmpeg(動画出力)",
  "animatelcm-motion": "AnimateLCM モーション",
  "animatelcm-lora": "AnimateLCM LoRA",
};

/** モデル種別の日本語ラベルを返す。 */
export function typeLabel(type: string): string {
  return TYPE_LABEL[type] ?? type;
}

/** 具体モデルIDの日本語ラベルを返す。 */
export function modelIdLabel(id: string): string {
  return MODEL_ID_LABEL[id] ?? id;
}

/**
 * 導入済みモデルから判定用インデックスを作る。
 * - types: 導入済みの種別集合
 * - ids: 導入済みの具体モデルID集合
 * - typeFamilies: `${type}:${family}` 集合(族制約付き種別の判定用)
 * 種別だけでなく族(SDXL/FLUX 等)も保持することで、pose/face のように
 * 「checkpoint 種別はあるが族違い(FLUX)では動かない」状態を正しく不足扱いにできる。
 */
export type InstalledIndex = {
  types: Set<string>;
  ids: Set<string>;
  typeFamilies: Set<string>;
  // 導入済みモデルが対応する画面キーの集合(viewsForModel の和集合)。generate/img2img のように
  // 「checkpoint 種別はあるが、その具体モデルは当該画面へマップされない(例: z-image は generate 専用、
  // SD1.5系は flipbook 専用)」状態で、ゲートは通るのに候補が0件になる行き止まりを防ぐために使う。
  views: Set<ViewKey>;
};

export function indexInstalled(models: ModelStatus[]): InstalledIndex {
  const types = new Set<string>();
  const ids = new Set<string>();
  const typeFamilies = new Set<string>();
  const views = new Set<ViewKey>();
  for (const m of models) {
    if (!m.installed) {
      continue;
    }
    if (m.type) {
      types.add(m.type);
      if (m.family) {
        typeFamilies.add(`${m.type}:${m.family}`);
      }
    }
    if (m.id) {
      ids.add(m.id);
    }
    for (const v of viewsForModel(m)) {
      views.add(v);
    }
  }
  return { types, ids, typeFamilies, views };
}

/** requiredTypes の各種別が(族制約があればその族で)導入済みかを判定する。 */
function requiredTypesSatisfied(meta: ViewMeta, idx: InstalledIndex): boolean {
  return meta.requiredTypes.every((t) =>
    meta.requiredFamily ? idx.typeFamilies.has(`${t}:${meta.requiredFamily}`) : idx.types.has(t),
  );
}

/**
 * 指定ビューが必要とするモデルがすべて導入済みかを判定する(エンジン状態は考慮しない)。
 * 画面からの「退避」判定に使う。エンジンの一過性ダウンで現在画面から追い出さないため、
 * isViewAvailable(エンジン込み)とは分離している。
 */
export function hasRequiredModels(key: ViewKey, idx: InstalledIndex): boolean {
  const meta = VIEWS.find((v) => v.key === key);
  if (!meta) {
    return false;
  }
  // 生成系画面は「その画面で実際に選べる導入済みモデルが1件以上あるか」も条件にする。requiredTypes/
  // requiredModelIds だけだと、種別は満たすが候補が0件(z-image のみ導入時の img2img 等)の行き止まりに
  // なるため、viewsForModel の和集合(idx.views)で当該画面にマップされた導入モデルの存在を要求する。
  const hasSelectable = !GENERATION_VIEW_KEYS.includes(key) || idx.views.has(key);
  return (
    hasSelectable &&
    requiredTypesSatisfied(meta, idx) &&
    (meta.requiredModelIds ?? []).every((id) => idx.ids.has(id))
  );
}

/**
 * 指定ビューが表示可能かを判定する。
 * - エンジン必須の画面はエンジンが起動(API応答)していること。
 * - 必要なモデル種別(族制約含む)・具体モデルがすべて導入済みであること。
 */
export function isViewAvailable(key: ViewKey, idx: InstalledIndex, engineReady: boolean): boolean {
  const meta = VIEWS.find((v) => v.key === key);
  if (!meta) {
    return false;
  }
  if (meta.requiresEngine && !engineReady) {
    return false;
  }
  return hasRequiredModels(key, idx);
}

/**
 * 指定ビューを使うために不足している要件のラベルを「/」連結で返す(ナビのヒント用)。
 * エンジン未起動・未導入種別(族制約含む)・未導入の具体モデルを含む。
 */
export function unavailableHint(key: ViewKey, idx: InstalledIndex, engineReady: boolean): string {
  const meta = VIEWS.find((v) => v.key === key);
  if (!meta) {
    return "";
  }
  const parts: string[] = [];
  if (meta.requiresEngine && !engineReady) {
    parts.push("エンジン起動");
  }
  for (const t of meta.requiredTypes) {
    const ok = meta.requiredFamily
      ? idx.typeFamilies.has(`${t}:${meta.requiredFamily}`)
      : idx.types.has(t);
    if (!ok) {
      parts.push(meta.requiredFamily ? `${meta.requiredFamily} ${typeLabel(t)}` : typeLabel(t));
    }
  }
  for (const id of meta.requiredModelIds ?? []) {
    if (!idx.ids.has(id)) {
      parts.push(modelIdLabel(id));
    }
  }
  return parts.join(" / ");
}

/** あるモデル種別が対応する画面キー一覧を返す(カードのタグ/フィルタ用)。 */
export function viewsForModelType(type: string): ViewKey[] {
  return TYPE_TO_VIEW_KEYS[type] ?? [];
}

/**
 * 具体モデルID → 対応画面(種別だけでは用途を判別できないモデルの上書き定義)。
 * 同一種別に用途違いが混在するモデル(controlnet=ポーズ用Union / 顔用InstantID 等)で、
 * 種別ベースより優先して用いる。ここに無いモデルは種別ベースにフォールバックする。
 */
const MODEL_ID_TO_VIEW_KEYS: Record<string, ViewKey[]> = {
  "sdxl-union-controlnet": ["pose"],
  "dwpose-annotator": ["pose"],
  "instantid-controlnet": ["face"],
  "instantid-ipadapter": ["face"],
  "insightface-antelopev2": ["face"],
  "wan22-ti2v-5b": ["i2v"],
  "u2net-rembg": ["removebg"],
  ffmpeg: ["flipbook"],
  // パラパラ動画(AnimateDiff/SD1.5)専用のモデル群。SDXL/FLUX 画面には出さない。
  "animatelcm-motion": ["flipbook"],
  "animatelcm-lora": ["flipbook"],
  "toonyou-sd15": ["flipbook"],
  "dreamshaper8-sd15": ["flipbook"],
  // FLUX系checkpointは txt2img/img2img 用。inpaint は backend が SDXL専用ワークフロー
  // (FluxGuidance/cfg=1 分岐なし)のため除外。ポーズ/顔も SDXL専用のため対象外。
  "flux1-schnell-fp8": ["generate", "img2img"],
  // Z-Image は SDXL/FLUX と別アーキ。画像生成専用にする(img2img/ポーズ等には出さない)。
  "z-image-turbo": ["generate"],
};

/** あるモデルが対応する画面キー一覧を返す(具体ID優先、無ければ種別ベース)。 */
export function viewsForModel(model: Pick<ModelStatus, "id" | "type">): ViewKey[] {
  return MODEL_ID_TO_VIEW_KEYS[model.id] ?? viewsForModelType(model.type);
}

/**
 * 指定画面の選択肢として有効なモデルだけに絞り込む。
 * その画面に対応しないモデル(例: ポーズ画面の InstantID 用 ControlNet)を候補から除外し、
 * 「ボタンは押せるのに ComfyUI でモデル未検出/非互換になる」状態を未然に防ぐ。
 */
export function filterSelectableModels<T extends Pick<ModelStatus, "id" | "type">>(
  viewKey: ViewKey,
  models: T[],
): T[] {
  return models.filter((m) => viewsForModel(m).includes(viewKey));
}

/** family 文字列を正規化する("FLUX.1"→"FLUX"、"SDXL"→"SDXL")。 */
function normalizeFamily(family: string): string {
  return family.toUpperCase().split(/[.\s-]/)[0];
}

/**
 * 2つのモデル族が同系統かを判定する(checkpoint と LoRA の整合チェック用)。
 * 例: FLUX checkpoint 選択時に SDXL 専用 LoRA を候補から除外し、非互換適用/エラーを防ぐ。
 */
export function isSameFamily(a: string, b: string): boolean {
  if (!a || !b) {
    return false;
  }
  return normalizeFamily(a) === normalizeFamily(b);
}

/** 指定 primary_file を持つモデルの family を返す(無ければ "")。 */
export function familyOfPrimaryFile(
  models: Pick<ModelStatus, "primary_file" | "family">[],
  primaryFile: string,
): string {
  return models.find((m) => m.primary_file === primaryFile)?.family ?? "";
}

/**
 * モデル族ごとの推奨サンプリング初期値(ステップ数/CFG)。
 * 蒸留系は少ステップ・低CFGが前提: Z-Image(Turbo)=8/1、FLUX(schnell)=4/1。その他(SDXL等)=25/7。
 * FLUX の CFG は backend が 1.0 固定で扱うため表示上も 1 に合わせる。
 * これは text2img(全再生成 denoise=1.0)向けの既定。img2img は denoise により実効ステップ
 * (steps×denoise)が変わるため、この既定はそのまま使わない(過少ステップ化を避ける)。
 */
export function recommendedSamplingDefaults(family: string): { steps: number; cfg: number } {
  if (family === "Z-Image") {
    return { steps: 8, cfg: 1 };
  }
  if (family.toUpperCase().startsWith("FLUX")) {
    return { steps: 4, cfg: 1 };
  }
  return { steps: 25, cfg: 7 };
}
