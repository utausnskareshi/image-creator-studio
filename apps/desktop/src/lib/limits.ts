// backend の limits.py と一致させる入力範囲(VRAM8GB前提)。
// UIの input に min/max/step として与え、明らかな範囲外入力を入力段階で抑止する。
// 最終的な検証は backend(Pydantic)で行うため、ここはあくまで入力補助。
// 値を変更する場合は backend 側 limits.py も必ず合わせること。

export const LIMITS = {
  // 画像(SDXL/FLUX): 各辺は8の倍数、256〜2048
  imageDim: { min: 256, max: 2048, step: 8 },
  imageSteps: { min: 1, max: 150 },
  // パラパラ動画(AnimateLCM)は 4〜8 ステップ前提。上限を小さくし、8GB/CPU寄りで極端に長い生成
  // (16コマ×150ステップ=数十分)を UI 段で防ぐ(backend FlipbookGenParams は le=150 を許容)。
  flipbookSteps: { min: 1, max: 16 },
  cfg: { min: 1, max: 20, step: 0.5 },
  seed: { min: 0, max: 4294967295 },
  // 動画(Wan2.2 TI2V-5B): 各辺8の倍数256〜1280、フレーム数は 4n+1(9〜121)
  videoDim: { min: 256, max: 1280, step: 8 },
  videoLength: { min: 9, max: 121, step: 4 },
  videoSteps: { min: 1, max: 60 },
  fps: { min: 1, max: 60 },
  // その他のパラメータ
  growMask: { min: 0, max: 64, step: 1 }, // backend InpaintParams.grow_mask (le=64) と一致させる
  strength: { min: 0, max: 2, step: 0.05 },
  weight: { min: 0, max: 1, step: 0.05 },
  denoise: { min: 0, max: 1, step: 0.05 },
} as const;

/**
 * 数値入力を有効範囲へ正規化する(onBlur 用)。範囲外はクランプ、step>0 なら step の倍数へ丸め、
 * 無効入力(NaN、および min>0 のフィールドでの 0/負値=空欄の Number("")=0 を含む)は fallback へ戻す。
 *
 * HTML input の min/max/step はスピナー操作にしか効かず、直接入力/貼り付け/空欄では素通りするため、
 * backend(Pydantic)の 422(範囲外・非8倍数・0/null)になる前に UI 側で整える。最終検証は backend。
 * min=0 のフィールド(将来 denoise 等に使う場合)では 0 は正当なので、min>0 の条件で保護する。
 */
export function clampNumber(
  v: number,
  min: number,
  max: number,
  step: number,
  fallback: number,
): number {
  // 空欄は Number("")=0(有限値)になり NaN 判定を素通りするため、min>0 のフィールドでは 0/負値も
  // 無効入力として fallback(無難な既定値)へ寄せる(空欄→min の極小値化を避ける)。
  if (!Number.isFinite(v) || (min > 0 && v <= 0)) {
    return fallback;
  }
  const rounded = step > 0 ? Math.round(v / step) * step : Math.round(v);
  // step の倍数丸めで生じる浮動小数誤差(例: 1.8→1.8000000000000003)を小数第4位で整える。
  const clean = step > 0 ? Math.round(rounded * 10000) / 10000 : rounded;
  return Math.min(max, Math.max(min, clean));
}

/**
 * 動画フレーム数を Wan の 4n+1 かつ [videoLength.min, max] へ正規化する(NaN/空は fallback)。
 * backend は (length-1)%4==0 を要求するため、任意入力を最も近い 4n+1 へ丸める。
 */
export function clampVideoLength(v: number, fallback: number): number {
  if (!Number.isFinite(v)) {
    return fallback;
  }
  const n = Math.round((v - 1) / LIMITS.videoLength.step);
  const len = n * LIMITS.videoLength.step + 1;
  return Math.min(LIMITS.videoLength.max, Math.max(LIMITS.videoLength.min, len));
}
