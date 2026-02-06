# =========================================================================
# Export trained DeepFM model to TensorFlow SavedModel format
#
# Usage:
#   python export_savedmodel.py \
#       --config ./config/ \
#       --expid DeepFM_test \
#       --export_dir ./exported_model/ecom_deepfm/1 \
#       --gpu -1
#
# The exported SavedModel can be served with TensorFlow Serving or loaded
# directly via tf.saved_model.load() for online inference.
# =========================================================================

import os

os.chdir(os.path.dirname(os.path.realpath(__file__)))
import sys
import logging
import argparse
import json
import tensorflow as tf
import fuxictr_version
from fuxictr.utils import load_config, set_logger, print_to_json
from fuxictr.features import FeatureMap
from fuxictr.tensorflow.tf_utils import seed_everything
from fuxictr.tensorflow.dataloaders import TFRecordDataLoader
import src as model_zoo


def export_model(model, feature_map, export_dir):
    """Export the trained FuxiCTR model to TF SavedModel format.

    构建 serving 签名：每个特征对应一个输入 tensor，输出为预测 CTR 概率。
    """
    logging.info(f"Exporting model to: {export_dir}")

    # 构建 serving input signature
    input_specs = {}
    for feature, spec in feature_map.features.items():
        if spec["type"] == "categorical":
            input_specs[feature] = tf.TensorSpec(
                shape=[None, 1], dtype=tf.int64, name=feature
            )
        elif spec["type"] == "numeric":
            input_specs[feature] = tf.TensorSpec(
                shape=[None, 1], dtype=tf.float32, name=feature
            )
        elif spec["type"] == "sequence":
            max_len = spec.get("max_len", 1)
            input_specs[feature] = tf.TensorSpec(
                shape=[None, max_len], dtype=tf.int64, name=feature
            )

    @tf.function(input_signature=[input_specs])
    def serving_fn(inputs):
        output = model(inputs, training=False)
        return {"ctr_prediction": output["y_pred"]}

    # 运行一次以确保模型被 build
    dummy_input = {}
    for feature, spec in feature_map.features.items():
        if spec["type"] == "categorical":
            dummy_input[feature] = tf.constant([[1]], dtype=tf.int64)
        elif spec["type"] == "numeric":
            dummy_input[feature] = tf.constant([[0.0]], dtype=tf.float32)
        elif spec["type"] == "sequence":
            max_len = spec.get("max_len", 1)
            dummy_input[feature] = tf.constant([[0] * max_len], dtype=tf.int64)
    # label 也要传入，model.get_inputs 会过滤掉
    for label in feature_map.labels:
        dummy_input[label] = tf.constant([[0.0]], dtype=tf.float32)
    _ = model(dummy_input, training=False)

    # 保存
    os.makedirs(export_dir, exist_ok=True)
    tf.saved_model.save(model, export_dir, signatures={"serving_default": serving_fn})
    logging.info(f"SavedModel exported successfully to {export_dir}")

    # 同时保存特征配置供推理服务使用
    feature_config_path = os.path.join(export_dir, "feature_config.json")
    feature_config = {
        "features": {},
        "labels": feature_map.labels,
    }
    for feature, spec in feature_map.features.items():
        feature_config["features"][feature] = {
            "type": spec["type"],
            "vocab_size": spec.get("vocab_size", 0),
        }
    with open(feature_config_path, "w") as f:
        json.dump(feature_config, f, indent=2)
    logging.info(f"Feature config saved to {feature_config_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Export trained DeepFM to TF SavedModel"
    )
    parser.add_argument(
        "--config", type=str, default="./config/", help="The config directory."
    )
    parser.add_argument(
        "--expid", type=str, default="DeepFM_test", help="The experiment id to load."
    )
    parser.add_argument(
        "--export_dir",
        type=str,
        default="./exported_model/ecom_deepfm/1",
        help="Export directory for SavedModel.",
    )
    parser.add_argument("--gpu", type=int, default=-1, help="The gpu index, -1 for cpu")
    args = parser.parse_args()

    # GPU 配置
    gpus = tf.config.experimental.list_physical_devices("GPU")
    if args.gpu >= 0 and gpus:
        tf.config.set_visible_devices(gpus[args.gpu], "GPU")
        tf.config.experimental.set_memory_growth(gpus[args.gpu], True)

    # 加载配置
    params = load_config(args.config, args.expid)
    set_logger(params)
    logging.info("Params: " + print_to_json(params))
    seed_everything(seed=params["seed"])

    # 加载 feature_map
    data_dir = os.path.join(params["data_root"], params["dataset_id"])
    feature_map_json = os.path.join(data_dir, "feature_map.json")
    feature_map = FeatureMap(params["dataset_id"], data_dir)
    feature_map.load(feature_map_json, params)
    logging.info("Feature specs: " + print_to_json(feature_map.features))

    # 实例化模型并加载权重
    model_class = getattr(model_zoo, params["model"])
    model = model_class(feature_map, **params)

    checkpoint_path = os.path.join(
        params["model_root"], params["dataset_id"], params["model_id"] + ".model"
    )
    logging.info(f"Loading model weights from: {checkpoint_path}")
    model.load_weights(checkpoint_path)

    # 导出
    export_model(model, feature_map, args.export_dir)

    # 验证导出的模型
    logging.info("Verifying exported model...")
    loaded = tf.saved_model.load(args.export_dir)
    infer = loaded.signatures["serving_default"]
    logging.info(
        f"Serving signature inputs: {list(infer.structured_input_signature[1].keys())}"
    )
    logging.info(f"Serving signature outputs: {list(infer.structured_outputs.keys())}")
    logging.info("Export and verification complete!")


if __name__ == "__main__":
    main()
