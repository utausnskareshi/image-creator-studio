import { describe, expect, it } from "vitest";

import type { ModelStatus } from "./types";
import {
  familyOfPrimaryFile,
  filterSelectableModels,
  hasRequiredModels,
  indexInstalled,
  isSameFamily,
  isViewAvailable,
  modelIdLabel,
  recommendedSamplingDefaults,
  unavailableHint,
  viewsForModel,
} from "./viewModels";

// テスト用の最小 ModelStatus を組み立てる(検証に使うフィールドのみ指定、他は既定)。
function model(partial: Partial<ModelStatus>): ModelStatus {
  return {
    id: "",
    name: "",
    type: "checkpoint",
    family: "",
    installed: false,
    primary_file: "",
    ...partial,
  } as ModelStatus;
}

describe("viewsForModel(具体ID優先→種別フォールバック)", () => {
  it("SDXL checkpoint(ID未登録)は種別ベースで5画面に対応する", () => {
    expect(viewsForModel({ id: "some-sdxl-xl", type: "checkpoint" })).toEqual([
      "generate",
      "img2img",
      "inpaint",
      "pose",
      "face",
    ]);
  });

  it("FLUX は generate/img2img のみ(inpaint は SDXL専用ワークフローのため除外)", () => {
    expect(viewsForModel({ id: "flux1-schnell-fp8", type: "checkpoint" })).toEqual([
      "generate",
      "img2img",
    ]);
  });

  it("Z-Image は画像生成専用", () => {
    expect(viewsForModel({ id: "z-image-turbo", type: "checkpoint" })).toEqual(["generate"]);
  });

  it("SD1.5(AnimateDiff用)はパラパラ動画専用", () => {
    expect(viewsForModel({ id: "toonyou-sd15", type: "checkpoint" })).toEqual(["flipbook"]);
  });
});

describe("filterSelectableModels(画面別の候補絞り込み)", () => {
  const models = [
    { id: "some-sdxl-xl", type: "checkpoint" },
    { id: "flux1-schnell-fp8", type: "checkpoint" },
    { id: "z-image-turbo", type: "checkpoint" },
    { id: "toonyou-sd15", type: "checkpoint" },
  ];

  it("inpaint は SDXL のみ(FLUX/Z-Image/SD1.5 を除外)", () => {
    expect(filterSelectableModels("inpaint", models).map((m) => m.id)).toEqual(["some-sdxl-xl"]);
  });

  it("img2img は SDXL と FLUX(Z-Image/SD1.5 を除外)", () => {
    expect(filterSelectableModels("img2img", models).map((m) => m.id)).toEqual([
      "some-sdxl-xl",
      "flux1-schnell-fp8",
    ]);
  });

  it("generate は SDXL/FLUX/Z-Image(SD1.5 を除外)", () => {
    expect(filterSelectableModels("generate", models).map((m) => m.id)).toEqual([
      "some-sdxl-xl",
      "flux1-schnell-fp8",
      "z-image-turbo",
    ]);
  });

  it("flipbook は SD1.5 のみ", () => {
    expect(filterSelectableModels("flipbook", models).map((m) => m.id)).toEqual(["toonyou-sd15"]);
  });
});

describe("isSameFamily(族の正規化比較)", () => {
  it("FLUX.1 と FLUX は同族", () => expect(isSameFamily("FLUX.1", "FLUX")).toBe(true));
  it("SDXL と FLUX は別族", () => expect(isSameFamily("SDXL", "FLUX")).toBe(false));
  it("空文字は常に false", () => expect(isSameFamily("", "SDXL")).toBe(false));
});

describe("hasRequiredModels(inpaint は SDXL 族の checkpoint が必須)", () => {
  it("SDXL checkpoint 導入済みなら inpaint 可", () => {
    const idx = indexInstalled([
      model({ id: "some-sdxl-xl", type: "checkpoint", family: "SDXL", installed: true }),
    ]);
    expect(hasRequiredModels("inpaint", idx)).toBe(true);
  });

  it("FLUX checkpoint しか無ければ inpaint 不可(族不一致で誤生成を防ぐ)", () => {
    const idx = indexInstalled([
      model({ id: "flux1-schnell-fp8", type: "checkpoint", family: "FLUX", installed: true }),
    ]);
    expect(hasRequiredModels("inpaint", idx)).toBe(false);
  });
});

describe("familyOfPrimaryFile", () => {
  it("primary_file から family を返し、無ければ空文字", () => {
    const models = [model({ primary_file: "x.safetensors", family: "SDXL" })];
    expect(familyOfPrimaryFile(models, "x.safetensors")).toBe("SDXL");
    expect(familyOfPrimaryFile(models, "none.safetensors")).toBe("");
  });
});

describe("recommendedSamplingDefaults(族別の推奨ステップ/CFG)", () => {
  it("Z-Image(Turbo)は 8ステップ/CFG1", () => {
    expect(recommendedSamplingDefaults("Z-Image")).toEqual({ steps: 8, cfg: 1 });
  });

  it("FLUX(schnell)は 4ステップ/CFG1(表記ゆれも大小無視で判定)", () => {
    expect(recommendedSamplingDefaults("FLUX.1")).toEqual({ steps: 4, cfg: 1 });
    expect(recommendedSamplingDefaults("flux")).toEqual({ steps: 4, cfg: 1 });
  });

  it("SDXL等・不明・空文字は標準 25ステップ/CFG7", () => {
    expect(recommendedSamplingDefaults("SDXL")).toEqual({ steps: 25, cfg: 7 });
    expect(recommendedSamplingDefaults("")).toEqual({ steps: 25, cfg: 7 });
  });
});

describe("hasRequiredModels(requiredModelIds ゲーティング: 具体IDが1つでも欠けると不可)", () => {
  const sdxlCheckpoint = model({
    id: "some-sdxl",
    type: "checkpoint",
    family: "SDXL",
    installed: true,
  });

  it("face: SDXL checkpoint と 3つの具体ID(InstantID/InsightFace)が揃えば可", () => {
    const idx = indexInstalled([
      sdxlCheckpoint,
      model({ id: "instantid-ipadapter", type: "ipadapter", installed: true }),
      model({ id: "instantid-controlnet", type: "controlnet", family: "SDXL", installed: true }),
      model({ id: "insightface-antelopev2", type: "insightface", installed: true }),
    ]);
    expect(hasRequiredModels("face", idx)).toBe(true);
  });

  it("face: 具体ID(insightface-antelopev2)が1つ欠けると不可", () => {
    const idx = indexInstalled([
      sdxlCheckpoint,
      model({ id: "instantid-ipadapter", type: "ipadapter", installed: true }),
      model({ id: "instantid-controlnet", type: "controlnet", family: "SDXL", installed: true }),
      // insightface-antelopev2 未導入
    ]);
    expect(hasRequiredModels("face", idx)).toBe(false);
  });

  it("pose: Union ControlNet・DWPose が揃えば可、DWPose 欠落で不可", () => {
    const withAll = indexInstalled([
      sdxlCheckpoint,
      model({ id: "sdxl-union-controlnet", type: "controlnet", family: "SDXL", installed: true }),
      model({ id: "dwpose-annotator", type: "controlnet", installed: true }),
    ]);
    expect(hasRequiredModels("pose", withAll)).toBe(true);
    const missingDwpose = indexInstalled([
      sdxlCheckpoint,
      model({ id: "sdxl-union-controlnet", type: "controlnet", family: "SDXL", installed: true }),
    ]);
    expect(hasRequiredModels("pose", missingDwpose)).toBe(false);
  });

  it("flipbook: SD1.5 checkpoint はあるが AnimateLCM/ffmpeg が欠けると不可", () => {
    const idx = indexInstalled([
      model({ id: "toonyou-sd15", type: "checkpoint", family: "SD1.5", installed: true }),
    ]);
    expect(hasRequiredModels("flipbook", idx)).toBe(false);
  });
});

describe("isViewAvailable / unavailableHint(エンジン + 具体ID)", () => {
  const faceFull = indexInstalled([
    model({ id: "some-sdxl", type: "checkpoint", family: "SDXL", installed: true }),
    model({ id: "instantid-ipadapter", type: "ipadapter", installed: true }),
    model({ id: "instantid-controlnet", type: "controlnet", family: "SDXL", installed: true }),
    model({ id: "insightface-antelopev2", type: "insightface", installed: true }),
  ]);

  it("要件充足でもエンジン未起動なら不可、起動済みなら可", () => {
    expect(isViewAvailable("face", faceFull, false)).toBe(false);
    expect(isViewAvailable("face", faceFull, true)).toBe(true);
  });

  it("unavailableHint はエンジン未起動と未導入の具体IDを列挙する", () => {
    const idx = indexInstalled([
      model({ id: "some-sdxl", type: "checkpoint", family: "SDXL", installed: true }),
      model({ id: "instantid-ipadapter", type: "ipadapter", installed: true }),
      model({ id: "instantid-controlnet", type: "controlnet", family: "SDXL", installed: true }),
      // insightface-antelopev2 未導入
    ]);
    const hint = unavailableHint("face", idx, false);
    expect(hint).toContain("エンジン起動");
    expect(hint).toContain(modelIdLabel("insightface-antelopev2"));
  });
});
