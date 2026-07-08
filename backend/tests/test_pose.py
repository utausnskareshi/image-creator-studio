"""ポーズ変更ワークフロー組み立ての単体テスト。"""

from __future__ import annotations

from ics_backend.pose import PoseParams, build_pose_workflow


def test_build_pose_workflow_structure() -> None:
    """DWPose前処理→ControlNetApplyの接続とstrengthが正しく組み込まれること。"""
    params = PoseParams(
        prompt="a girl",
        checkpoint="model.safetensors",
        controlnet="union.safetensors",
        strength=0.7,
    )
    workflow = build_pose_workflow(params, "pose.png")

    # DWPreprocessor で姿勢抽出
    preprocessor = workflow["3"]
    assert isinstance(preprocessor, dict)
    assert preprocessor["class_type"] == "DWPreprocessor"

    # DWPose は body のみ(xinsir Union 準拠で hand/face を無効化)
    preprocessor_inputs = preprocessor["inputs"]
    assert isinstance(preprocessor_inputs, dict)
    assert preprocessor_inputs["detect_body"] == "enable"
    assert preprocessor_inputs["detect_hand"] == "disable"
    assert preprocessor_inputs["detect_face"] == "disable"
    # オフライン動作の要: 事前導入した ONNX 名を固定で渡す(実行時DL回避)。
    # カタログ dwpose-annotator の filename と一致させること。
    assert preprocessor_inputs["bbox_detector"] == "yolox_l.onnx"
    assert preprocessor_inputs["pose_estimator"] == "dw-ll_ucoco_384.onnx"

    # Union ControlNet は SetUnionControlNetType で openpose を指定
    set_type = workflow["12"]
    assert isinstance(set_type, dict)
    assert set_type["class_type"] == "SetUnionControlNetType"
    set_type_inputs = set_type["inputs"]
    assert isinstance(set_type_inputs, dict)
    assert set_type_inputs["type"] == "openpose"

    apply = workflow["7"]
    assert isinstance(apply, dict)
    assert apply["class_type"] == "ControlNetApplyAdvanced"
    apply_inputs = apply["inputs"]
    assert isinstance(apply_inputs, dict)
    assert apply_inputs["strength"] == 0.7
    # ControlNet には DWPreprocessor の出力(姿勢画像)を渡す
    assert apply_inputs["image"] == ["3", 0]
    # control_net は SetUnionControlNetType(node 12) 経由
    assert apply_inputs["control_net"] == ["12", 0]


def test_pose_ksampler_uses_controlnet_dual_output() -> None:
    """KSampler が ControlNetApplyAdvanced(7)の positive/negative 二出力を正しく受けること。

    ControlNetApplyAdvanced は positive(出力0)/negative(出力1)を返すため、KSampler の
    positive=[7,0] / negative=[7,1] の取り違えは制御崩れ・誤生成に直結する(結線を固定する)。
    """
    params = PoseParams(
        prompt="a girl",
        checkpoint="model.safetensors",
        controlnet="union.safetensors",
    )
    workflow = build_pose_workflow(params, "pose.png")

    ksampler = workflow["9"]
    assert isinstance(ksampler, dict)
    assert ksampler["class_type"] == "KSampler"
    ks_inputs = ksampler["inputs"]
    assert isinstance(ks_inputs, dict)
    assert ks_inputs["model"] == ["1", 0]  # checkpoint(1)のモデル
    assert ks_inputs["positive"] == ["7", 0]  # ControlNetApplyAdvanced の positive(出力0)
    assert ks_inputs["negative"] == ["7", 1]  # 同 negative(出力1)
    assert ks_inputs["latent_image"] == ["8", 0]  # EmptyLatentImage(8)
