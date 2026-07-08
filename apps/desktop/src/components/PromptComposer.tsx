import { useCallback, useEffect, useRef, useState } from "react";

import { api } from "../lib/api";
import type { LlmStatus } from "../lib/types";

/** プロンプト補助のモード。 */
type Mode = "compose" | "translate" | "refine";

const MODE_LABEL: Record<Mode, string> = {
  compose: "プロンプト生成",
  translate: "翻訳のみ",
  refine: "言い換え",
};

// 画面種別ごとの入力例(プレースホルダ)。各画面で「何を入力すればよいか」を具体的に示す。
// ポーズ/顔は姿勢/顔が入力画像由来のため、その旨を補足する。
const KIND_EXAMPLES: Record<string, string> = {
  text2img: "例: 夕暮れの海辺に立つ少女、風になびく長い髪、写実的に",
  img2img: "例: 写真を水彩イラスト風に変換",
  pose: "例: 赤いドレスの上品な女性、写実的に（姿勢は入力画像から）",
  face: "例: 宇宙飛行士の肖像、ドラマチックな照明（顔は入力画像から）",
  inpaint: "例: マスク部分に花束を追加",
  i2v: "例: ゆっくりズームイン、髪が風に揺れる",
  flipbook: "例: 子猫が歩く、横向き、尻尾を揺らす、ループ動作",
};

/**
 * ローカルLLMで英語プロンプトを補助する入力欄(プロンプト欄の上に置く)。
 * - compose: 日本語の内容から、画面種別(kind)に応じた英語の prompt/negative を生成する。
 * - translate: 日本語をそのまま英語へ翻訳して prompt に設定する(negative は変更しない)。
 * - refine: 現在のプロンプト(英語)を言い換え・改善する(negative は変更しない)。
 * ボタンは「LLM導入済み(ready) かつ 入力あり かつ 生成中でない」ときのみ活性。未導入時は
 * 非活性にし、設定でのダウンロードを促す。設定でのDL/選択を反映するため状態を一定間隔で再取得する。
 */
export function PromptComposer({
  kind,
  family,
  getCurrentPrompt,
  onApply,
}: {
  kind: string;
  /** 選択中モデルの族(SDXL/FLUX.1/Z-Image 等)。FLUX/Z-Image は自然文＋negative無しで生成させる。 */
  family?: string;
  getCurrentPrompt?: () => string;
  onApply: (result: { prompt: string; negative_prompt?: string }) => void;
}) {
  const [text, setText] = useState("");
  const [mode, setMode] = useState<Mode>("compose");
  const [status, setStatus] = useState<LlmStatus | null>(null);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const cancelledRef = useRef(false);

  const refresh = useCallback(async (): Promise<void> => {
    try {
      const next = await api.llm.status();
      if (!cancelledRef.current) {
        setStatus(next);
      }
    } catch {
      // 取得失敗は無視し、直前の状態を保つ(任意機能のため)。
    }
  }, []);

  useEffect(() => {
    cancelledRef.current = false;
    void refresh();
    // 設定画面でのダウンロード/選択完了を反映するため、緩やかに再取得する。
    const id = setInterval(() => void refresh(), 5000);
    return () => {
      cancelledRef.current = true;
      clearInterval(id);
    };
  }, [refresh]);

  const ready = status?.ready === true;
  // refine は現在のプロンプト、それ以外は日本語入力を元にする。
  const source = mode === "refine" ? (getCurrentPrompt?.() ?? "") : text;
  const canGenerate = ready && source.trim().length > 0 && !generating;

  const handleGenerate = async (): Promise<void> => {
    if (!canGenerate) {
      return;
    }
    setGenerating(true);
    setError(null);
    try {
      const result = await api.llm.generatePrompt(kind, source.trim(), mode, family);
      // compose のみネガティブも反映。translate/refine は prompt のみ(ネガティブは保持)。
      // FLUX/Z-Image では backend が negative を返さない("")。空なら現在のネガティブ欄を上書きしない
      // (無効な negative でユーザー入力を消さない)。
      if (mode === "compose") {
        onApply({ prompt: result.prompt, negative_prompt: result.negative_prompt || undefined });
      } else {
        onApply({ prompt: result.prompt });
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "プロンプト生成に失敗しました。");
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="prompt-composer">
      <div className="prompt-composer-head">
        <span className="prompt-composer-title">AIプロンプト補助</span>
        <select
          value={mode}
          onChange={(e) => {
            setMode(e.target.value as Mode);
            // 前モードの失敗エラーが別モードのボタン直下に残って誤解を招くのを防ぐ。
            setError(null);
          }}
        >
          {(Object.keys(MODE_LABEL) as Mode[]).map((m) => (
            <option key={m} value={m}>
              {MODE_LABEL[m]}
            </option>
          ))}
        </select>
      </div>

      {mode === "refine" ? (
        <p className="prompt-composer-note">
          {source.trim()
            ? "現在のプロンプト欄の内容を英語で言い換えます。"
            : "現在のプロンプト欄が空です。先にプロンプトを入力してください。"}
        </p>
      ) : (
        <label className="field">
          <span>
            {mode === "translate"
              ? "日本語を英語に翻訳"
              : "日本語で内容を入力（AIが英語プロンプトに変換）"}
          </span>
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={2}
            placeholder={KIND_EXAMPLES[kind] ?? "例: 日本語で内容を入力"}
          />
        </label>
      )}

      <div className="prompt-composer-foot">
        <button
          type="button"
          className="btn accent"
          onClick={() => void handleGenerate()}
          disabled={!canGenerate}
        >
          {generating ? "生成中…" : MODE_LABEL[mode]}
        </button>
        {!ready && (
          <span className="warn-text">
            {status?.runtime_state === "installing"
              ? "AIランタイムを導入中です。完了までお待ちください。"
              : status && !status.runtime_available
                ? "LLMランタイムが未導入のため使用できません。"
                : "『設定』でプロンプト生成AI(ローカルLLM)をダウンロードしてください。"}
          </span>
        )}
      </div>
      {error && <span className="warn-text">{error}</span>}
    </div>
  );
}
