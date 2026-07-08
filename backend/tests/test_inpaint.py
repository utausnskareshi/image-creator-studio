"""インペイント・背景除去ワークフロー組み立ての単体テスト。"""

from __future__ import annotations

from ics_backend.inpaint import InpaintParams, build_inpaint_workflow
from ics_backend.removebg import build_removebg_workflow


def test_build_inpaint_workflow() -> None:
    """GrowMask→VAEEncode→SetLatentNoiseMask を経て KSampler がノイズマスク付き潜在を使うこと。

    VAEEncodeForInpaint はマスク下をグレーに潰し denoise=1.0 前提のため、denoise<1.0 で元画像を
    保持して馴染ませられる SetLatentNoiseMask 方式へ切り替えている(公式準拠)。
    """
    params = InpaintParams(prompt="x", checkpoint="m.safetensors", denoise=0.85, grow_mask=6)
    workflow = build_inpaint_workflow(params, "img.png", "mask.png")

    # マスクは GrowMask(10) で拡張してから SetLatentNoiseMask(4) へ渡る。
    grow = workflow["10"]
    assert isinstance(grow, dict)
    assert grow["class_type"] == "GrowMask"
    grow_inputs = grow["inputs"]
    assert isinstance(grow_inputs, dict)
    assert grow_inputs["mask"] == ["3", 0]
    assert grow_inputs["expand"] == 6

    # 画像は VAEEncode(11) でエンコードする(マスク下を潰さない)。
    encode = workflow["11"]
    assert isinstance(encode, dict)
    assert encode["class_type"] == "VAEEncode"

    noise_mask = workflow["4"]
    assert isinstance(noise_mask, dict)
    assert noise_mask["class_type"] == "SetLatentNoiseMask"
    nm_inputs = noise_mask["inputs"]
    assert isinstance(nm_inputs, dict)
    assert nm_inputs["samples"] == ["11", 0]
    assert nm_inputs["mask"] == ["10", 0]

    ksampler = workflow["7"]
    assert isinstance(ksampler, dict)
    ks_inputs = ksampler["inputs"]
    assert isinstance(ks_inputs, dict)
    # denoise<1.0 がそのまま渡り、SetLatentNoiseMask により元画像を保持して馴染ませる。
    assert ks_inputs["denoise"] == 0.85
    assert ks_inputs["latent_image"] == ["4", 0]


def test_build_removebg_workflow() -> None:
    """LoadImage→rembg→SaveImage の結線と rembg のノード名が正しいこと。

    ノード名 "Image Remove Background (rembg)" は Jcd1230 拡張の登録名そのままで、
    変わるとノード未検出になるため固定する。
    """
    workflow = build_removebg_workflow("img.png")

    load = workflow["1"]
    assert isinstance(load, dict)
    assert load["class_type"] == "LoadImage"
    load_inputs = load["inputs"]
    assert isinstance(load_inputs, dict)
    assert load_inputs["image"] == "img.png"

    node = workflow["2"]
    assert isinstance(node, dict)
    assert node["class_type"] == "Image Remove Background (rembg)"
    node_inputs = node["inputs"]
    assert isinstance(node_inputs, dict)
    assert node_inputs["image"] == ["1", 0]  # LoadImage の出力を受ける

    save = workflow["3"]
    assert isinstance(save, dict)
    assert save["class_type"] == "SaveImage"
    save_inputs = save["inputs"]
    assert isinstance(save_inputs, dict)
    assert save_inputs["images"] == ["2", 0]  # 背景除去結果を保存する
