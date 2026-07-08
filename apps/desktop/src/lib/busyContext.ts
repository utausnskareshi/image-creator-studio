import { createContext } from "react";

/**
 * 生成処理の実行中フラグを共有するコンテキスト。
 * 生成系画面(useGenerationJob)が実行中(true)/終了(false)を App に報告し、
 * App はこれを受けて生成中はナビゲーションを無効化し、画面の切り替えを防ぐ。
 * 既定値は no-op(Provider 外で使われても安全)。
 */
export const BusyContext = createContext<(busy: boolean) => void>(() => {
  // Provider 未提供時は何もしない。
});
