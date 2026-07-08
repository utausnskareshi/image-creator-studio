import { describe, expect, it } from "vitest";

import { clampNumber, clampVideoLength, LIMITS } from "./limits";

// 入力欄の onBlur 正規化(clampNumber/clampVideoLength)の境界動作を固定する。
// backend(Pydantic)の 422(範囲外・非倍数・0/null)を送信前に防ぐのが目的。

describe("clampNumber", () => {
  const dim = LIMITS.imageDim; // {min:256,max:2048,step:8}

  it("空欄(Number('')=0)は min>0 のフィールドで fallback へ戻す", () => {
    expect(clampNumber(0, dim.min, dim.max, dim.step, 1024)).toBe(1024);
    expect(clampNumber(0, LIMITS.imageSteps.min, LIMITS.imageSteps.max, 1, 25)).toBe(25);
  });

  it("NaN(不正な途中入力)は fallback へ戻す", () => {
    expect(clampNumber(Number.NaN, dim.min, dim.max, dim.step, 1024)).toBe(1024);
  });

  it("範囲外はクランプする(min未満は最小値へ・過大は最大値へ)", () => {
    expect(clampNumber(100, dim.min, dim.max, dim.step, 1024)).toBe(256); // 0<100 なので fallback でなく min へ
    expect(clampNumber(3000, dim.min, dim.max, dim.step, 1024)).toBe(2048);
  });

  it("step の倍数へ丸める(非8倍数→8倍数)", () => {
    expect(clampNumber(1000, dim.min, dim.max, dim.step, 1024)).toBe(1000); // 1000 は8の倍数
    expect(clampNumber(1001, dim.min, dim.max, dim.step, 1024)).toBe(1000); // 1001→1000
    expect(clampNumber(1004, dim.min, dim.max, dim.step, 1024)).toBe(1008); // 1004→1008(四捨五入)
  });

  it("小数 step の丸めで浮動小数誤差を残さない(1.8 は 0.1刻みで 1.8 のまま)", () => {
    expect(clampNumber(1.8, LIMITS.cfg.min, LIMITS.cfg.max, 0.1, 1.8)).toBe(1.8);
    expect(clampNumber(7, LIMITS.cfg.min, LIMITS.cfg.max, LIMITS.cfg.step, 7)).toBe(7);
  });

  it("min=0 のフィールドでは 0 を正当な入力として受け付ける(fallback にしない)", () => {
    expect(clampNumber(0, 0, 1, 0.05, 0.6)).toBe(0);
  });
});

describe("clampVideoLength", () => {
  it("任意値を最も近い 4n+1 へ丸める", () => {
    expect(clampVideoLength(50, 49)).toBe(49); // 50→49
    expect(clampVideoLength(100, 49)).toBe(101); // 100→101
    expect(clampVideoLength(81, 49)).toBe(81); // 既に 4n+1
  });

  it("範囲外はクランプする", () => {
    expect(clampVideoLength(5, 49)).toBe(LIMITS.videoLength.min); // 9
    expect(clampVideoLength(999, 49)).toBe(LIMITS.videoLength.max); // 121
  });

  it("NaN/空欄は fallback へ戻す", () => {
    expect(clampVideoLength(Number.NaN, 49)).toBe(49);
  });
});
