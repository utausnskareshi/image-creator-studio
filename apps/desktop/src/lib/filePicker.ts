// ネイティブのファイル選択ダイアログ。
// 初期フォルダをアプリの出力フォルダにし、選択ファイルを File として返す。
// 返す File は既存のアップロード処理(FormData)・プレビュー(createObjectURL)にそのまま渡せる。

import { open } from "@tauri-apps/plugin-dialog";
import { readFile } from "@tauri-apps/plugin-fs";

import { getOutputsDir } from "./api";

const IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "webp", "bmp", "gif"];
const MIME_BY_EXT: Record<string, string> = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  webp: "image/webp",
  bmp: "image/bmp",
  gif: "image/gif",
};

/**
 * 画像ファイルをネイティブダイアログで選択し File として返す(キャンセル時は null)。
 * 初期フォルダはアプリの出力フォルダ。
 */
export async function pickImageFile(): Promise<File | null> {
  const dir = await getOutputsDir();
  const selected = await open({
    multiple: false,
    directory: false,
    defaultPath: dir ?? undefined,
    filters: [{ name: "画像", extensions: IMAGE_EXTENSIONS }],
  });
  if (typeof selected !== "string") {
    return null; // キャンセル(エラーではない)
  }
  try {
    const bytes = await readFile(selected);
    const name = selected.split(/[\\/]/).pop() || "input.png";
    const ext = (name.split(".").pop() ?? "").toLowerCase();
    const type = MIME_BY_EXT[ext] ?? "application/octet-stream";
    return new File([bytes], name, { type });
  } catch (e) {
    // 選択後にファイルが消えた/権限が無い等。キャンセル(null)と区別して通知できるよう投げる。
    throw new Error(
      "画像ファイルの読み込みに失敗しました: " + (e instanceof Error ? e.message : String(e)),
    );
  }
}
