// backend(FastAPI)への HTTP アクセスを集約するクライアント。
// backend のベースURLは Tauri(Rust)側コマンドから取得し、取得不能時は既定ポートにフォールバックする。

import { invoke } from "@tauri-apps/api/core";

import type {
  DiskUsage,
  DownloadProgress,
  EngineRunning,
  EngineStatus,
  FaceParams,
  FileList,
  FlipbookAssembleParams,
  FlipbookGenParams,
  FlipbookMedia,
  GenerationParams,
  Health,
  ImageRef,
  InpaintParams,
  LlmStatus,
  LowMemoryMode,
  ModelStatus,
  PoseParams,
  Preset,
  PromptGenResult,
  ResultOut,
  SubmitOut,
  SystemInfo,
  UpscaleParams,
  VideoParams,
  ZImageParams,
} from "./types";

const FALLBACK_BASE_URL = "http://127.0.0.1:8787";

let baseUrlPromise: Promise<string> | null = null;

/** backend のベースURLを取得する(Rust側 backend_url コマンド経由、失敗時は既定値)。 */
async function getBaseUrl(): Promise<string> {
  if (baseUrlPromise === null) {
    baseUrlPromise = invoke<string>("backend_url").catch(() => FALLBACK_BASE_URL);
  }
  return baseUrlPromise;
}

/** エラー応答を、原因が分かる Error に変換する(FastAPIの detail を優先)。 */
async function toError(res: Response, path: string): Promise<Error> {
  let detail = "";
  try {
    const data: unknown = await res.json();
    if (data && typeof data === "object" && "detail" in data) {
      const d = (data as { detail: unknown }).detail;
      if (typeof d === "string") {
        detail = d;
      } else if (Array.isArray(d)) {
        // FastAPI の入力検証エラーは detail が配列(各要素に msg)。JSONボディを直接受ける
        // ルート(text2img/zimage/flipbook 等)は既定でこの形式になり、従来は原因が表示されず
        // 汎用エラーになっていた。各 msg を連結して原因(例:「幅・高さは8の倍数で〜」)を示す。
        // Array.isArray は unknown を any[] に絞るため、明示的に unknown[] として扱い any を避ける。
        detail = (d as unknown[])
          .map((item) => {
            const msg =
              item && typeof item === "object" ? (item as { msg?: unknown }).msg : undefined;
            // Pydantic の "Value error, <本文>" 接頭辞を除いて読みやすくする。
            return typeof msg === "string" ? msg.replace(/^Value error,\s*/, "") : "";
          })
          .filter(Boolean)
          .join(" / ");
      }
    }
  } catch {
    // JSON以外の応答は detail なしとして扱う
  }
  // 409 は「他の生成が実行中」。backend の detail があればそれを、無ければ既定文言を使う。
  if (res.status === 409) {
    return new Error(detail || "他の生成を実行中です。完了してから再度お試しください。");
  }
  return new Error(detail || `backend応答エラー: HTTP ${res.status} (${path})`);
}

/** HTTPリクエストを送り JSON を返す。タイムアウトとHTTPエラーを意味のある例外に変換する。 */
async function request<T>(
  method: "GET" | "POST" | "DELETE",
  path: string,
  timeoutMs: number,
  body?: unknown,
): Promise<T> {
  const base = await getBaseUrl();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${base}${path}`, {
      method,
      signal: controller.signal,
      headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    if (!res.ok) {
      throw await toError(res, path);
    }
    return (await res.json()) as T;
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") {
      throw new Error(`リクエストがタイムアウトしました (${path})`);
    }
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

/** multipart(FormData)POST を送り JSON を返す。エラーは detail 付きで変換する。 */
async function postForm<T>(path: string, form: FormData, timeoutMs = 120000): Promise<T> {
  const base = await getBaseUrl();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${base}${path}`, {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
    if (!res.ok) {
      throw await toError(res, path);
    }
    return (await res.json()) as T;
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") {
      throw new Error(`リクエストがタイムアウトしました (${path})`);
    }
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

/** params(JSON文字列)+ 任意のファイル群から FormData を組み立てる。 */
function buildForm(params: unknown, files: Record<string, File>): FormData {
  const form = new FormData();
  if (params !== undefined) {
    form.append("params", JSON.stringify(params));
  }
  for (const [name, file] of Object.entries(files)) {
    form.append(name, file);
  }
  return form;
}

const getJson = <T,>(path: string, timeoutMs = 4000): Promise<T> =>
  request<T>("GET", path, timeoutMs);
const postJson = <T,>(path: string, timeoutMs = 8000, body?: unknown): Promise<T> =>
  request<T>("POST", path, timeoutMs, body);

/** backend API のラッパ。 */
export const api = {
  health: (): Promise<Health> => getJson<Health>("/health"),
  systemInfo: (): Promise<SystemInfo> => getJson<SystemInfo>("/system/info"),
  system: {
    lowMemoryMode: (): Promise<LowMemoryMode> =>
      getJson<LowMemoryMode>("/system/low-memory-mode"),
    setLowMemoryMode: (enabled: boolean): Promise<LowMemoryMode> =>
      postJson<LowMemoryMode>("/system/low-memory-mode", 8000, { enabled }),
  },
  models: {
    list: (): Promise<ModelStatus[]> => getJson<ModelStatus[]>("/models"),
    install: (id: string): Promise<DownloadProgress> =>
      postJson<DownloadProgress>(`/models/${id}/install`),
    uninstall: (id: string): Promise<{ status: string }> =>
      postJson<{ status: string }>(`/models/${id}/uninstall`),
    progress: (id: string): Promise<DownloadProgress> =>
      getJson<DownloadProgress>(`/models/${id}/progress`),
    activeDownloads: (): Promise<DownloadProgress[]> =>
      getJson<DownloadProgress[]>("/models/downloads"),
    diskUsage: (): Promise<DiskUsage> => getJson<DiskUsage>("/models/disk/usage"),
  },
  engine: {
    status: (): Promise<EngineStatus> => getJson<EngineStatus>("/engine/status"),
    setup: (): Promise<EngineStatus> => postJson<EngineStatus>("/engine/setup"),
    // 起動/停止は Popen・InsightFace複製・プロセス終了待ち等を含み、モデルDL中のディスク負荷下では
    // 8秒を超えうる。既定8秒だと誤ってタイムアウト表示になるため長め(60秒)にする。
    start: (): Promise<{ status: string }> =>
      postJson<{ status: string }>("/engine/start", 60000),
    stop: (): Promise<{ status: string }> => postJson<{ status: string }>("/engine/stop", 60000),
    running: (): Promise<EngineRunning> => getJson<EngineRunning>("/engine/running", 8000),
  },
  generate: {
    text2img: (params: GenerationParams): Promise<SubmitOut> =>
      postJson<SubmitOut>("/generate/text2img", 60000, params),
    zimage: (params: ZImageParams): Promise<SubmitOut> =>
      postJson<SubmitOut>("/generate/zimage", 60000, params),
    img2img: (params: GenerationParams, file: File): Promise<SubmitOut> =>
      postForm<SubmitOut>("/generate/img2img", buildForm(params, { image: file })),
    i2v: (params: VideoParams, file: File): Promise<SubmitOut> =>
      postForm<SubmitOut>("/generate/i2v", buildForm(params, { image: file })),
    pose: (params: PoseParams, file: File): Promise<SubmitOut> =>
      postForm<SubmitOut>("/generate/pose", buildForm(params, { image: file })),
    face: (params: FaceParams, file: File): Promise<SubmitOut> =>
      postForm<SubmitOut>("/generate/face", buildForm(params, { image: file })),
    upscale: (params: UpscaleParams, file: File): Promise<SubmitOut> =>
      postForm<SubmitOut>("/generate/upscale", buildForm(params, { image: file })),
    inpaint: (params: InpaintParams, image: File, mask: File): Promise<SubmitOut> =>
      postForm<SubmitOut>("/generate/inpaint", buildForm(params, { image, mask })),
    removebg: (file: File): Promise<SubmitOut> =>
      postForm<SubmitOut>("/generate/removebg", buildForm(undefined, { image: file })),
    // パラパラ動画: 生成済みコマ(grid 1枚 / batch N枚)を ffmpeg で連結。CPU処理のため長めのタイムアウト。
    flipbook: (params: FlipbookGenParams): Promise<SubmitOut> =>
      postJson<SubmitOut>("/generate/flipbook", 60000, params),
    flipbookAssemble: (params: FlipbookAssembleParams): Promise<FlipbookMedia> =>
      postJson<FlipbookMedia>("/generate/flipbook/assemble", 180000, params),
    result: (promptId: string): Promise<ResultOut> =>
      getJson<ResultOut>(`/generate/${promptId}/result`),
    imageUrl: async (img: ImageRef): Promise<string> => {
      const base = await getBaseUrl();
      const query = new URLSearchParams({
        filename: img.filename,
        subfolder: img.subfolder,
        type: img.type,
      });
      return `${base}/generate/image?${query.toString()}`;
    },
  },
  presets: {
    list: (): Promise<Preset[]> => getJson<Preset[]>("/presets"),
    save: (body: {
      name: string;
      kind: string;
      params: Record<string, unknown>;
      id?: string;
    }): Promise<Preset> => postJson<Preset>("/presets", 8000, body),
    remove: (id: string): Promise<{ status: string }> =>
      request<{ status: string }>("DELETE", `/presets/${id}`, 8000),
  },
  llm: {
    status: (): Promise<LlmStatus> => getJson<LlmStatus>("/llm/status"),
    select: (id: string): Promise<LlmStatus> =>
      postJson<LlmStatus>("/llm/select", 8000, { id }),
    installRuntime: (): Promise<LlmStatus> =>
      postJson<LlmStatus>("/llm/install-runtime", 8000),
    // CPU推論は時間がかかるため長めのタイムアウト(初回はモデル読込も伴う)。
    // family=選択中モデルの族。FLUX/Z-Image は自然文＋negative無し、SDXL/SD1.5 はタグ＋negative に
    // backend が切り替える(未指定=タグ系既定)。
    generatePrompt: (
      kind: string,
      text: string,
      mode: string,
      family?: string,
    ): Promise<PromptGenResult> =>
      postJson<PromptGenResult>("/llm/generate-prompt", 180000, {
        kind,
        text,
        mode,
        family: family ?? "",
      }),
  },
  files: {
    list: (): Promise<FileList> => getJson<FileList>("/files"),
    remove: (filename: string, subfolder: string): Promise<{ status: string }> =>
      request<{ status: string }>(
        "DELETE",
        `/files?${new URLSearchParams({ filename, subfolder }).toString()}`,
        8000,
      ),
    contentUrl: async (filename: string, subfolder: string, version?: number): Promise<string> => {
      const base = await getBaseUrl();
      const query = new URLSearchParams({ filename, subfolder });
      // 同名ファイルが再生成された場合に webview のキャッシュ(古い画像/動画)を確実に無効化するため、
      // 最終更新時刻(秒)をキャッシュバスターとして付与する。backend は未知クエリを無視するため無害。
      if (version !== undefined) {
        query.set("v", String(Math.floor(version)));
      }
      return `${base}/files/content?${query.toString()}`;
    },
  },
};

// ファイル選択ダイアログの初期フォルダ(出力フォルダ)を取得しキャッシュする。
let outputsDirPromise: Promise<string | null> | null = null;
export async function getOutputsDir(): Promise<string | null> {
  if (outputsDirPromise === null) {
    outputsDirPromise = api.files
      .list()
      .then((r) => r.directory)
      .catch(() => null);
  }
  const dir = await outputsDirPromise;
  // 失敗(null)はキャッシュせず、次回呼び出しで再試行する(backend起動直後の失敗を恒久化しない)。
  if (dir === null) {
    outputsDirPromise = null;
  }
  return dir;
}
