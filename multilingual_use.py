"""Load the original TensorFlow Hub multilingual USE model on Windows."""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from tensorflow.core.protobuf.saved_model_pb2 import SavedModel


def load_multilingual_use(url):
    """Keep the original weights and use native SentencePiece on Windows."""
    if sys.platform != "win32":
        import tensorflow_text  # Registers the operators used by the SavedModel.

        return hub.load(url)

    import sentencepiece

    model_path = Path(hub.resolve(url))
    saved = SavedModel.FromString((model_path / "saved_model.pb").read_bytes())
    functions = saved.meta_graphs[0].graph_def.library.function
    function, = (
        fn for fn in functions
        if any(node.op == "SentencepieceTokenizeOp" for node in fn.node_def)
    )
    initializer, = (node for node in function.node_def if node.op == "SentencepieceOp")
    tokenizer, = (node for node in function.node_def if node.op == "SentencepieceTokenizeOp")
    constants = {node.name: node for node in function.node_def if node.op == "Const"}
    nbest_size, alpha, add_bos, add_eos, reverse = (
        tf.make_ndarray(constants[ref.split(":")[0]].attr["value"].tensor).item()
        for ref in tokenizer.input[2:]
    )
    processor = sentencepiece.SentencePieceProcessor(model_proto=initializer.attr["model"].s)

    def encode(texts):
        pieces = processor.encode(
            [text.decode("utf-8") for text in texts],
            out_type=int, add_bos=add_bos, add_eos=add_eos, reverse=reverse,
            enable_sampling=nbest_size not in (0, 1), nbest_size=nbest_size, alpha=alpha,
        )
        lengths = np.fromiter((len(ids) for ids in pieces), dtype=np.int64)
        splits = np.concatenate((np.zeros(1, dtype=np.int64), lengths.cumsum()))
        values = np.asarray([piece for row in pieces for piece in row], dtype=np.int32)
        return values, splits

    # Register a TensorFlow callback in this process, without changing the model cache.
    callback_graph = tf.Graph()
    with callback_graph.as_default():
        texts = tf.compat.v1.placeholder(tf.string, shape=[None])
        values, _ = tf.numpy_function(encode, [texts], [tf.int32, tf.int64])

    tokenizer_name = tokenizer.name
    initializer_name = initializer.name
    text_input = tokenizer.input[1]
    tokenizer.op = values.op.type
    tokenizer.ClearField("input")
    tokenizer.input.append(text_input)
    tokenizer.ClearField("attr")
    for attribute in ("Tin", "Tout", "token"):
        tokenizer.attr[attribute].CopyFrom(values.op.node_def.attr[attribute])

    replacement_outputs = {
        f"{tokenizer_name}:output_values:0": f"{tokenizer_name}:output:0",
        f"{tokenizer_name}:output_splits:0": f"{tokenizer_name}:output:1",
    }
    for node in function.node_def:
        for index, reference in enumerate(node.input):
            node.input[index] = replacement_outputs.get(reference, reference)
    for index, node in enumerate(function.node_def):
        if node.name == initializer_name:
            del function.node_def[index]
            break

    with tempfile.TemporaryDirectory(prefix="plna-muse-") as directory:
        model_copy = Path(directory)
        for item in model_path.iterdir():
            if item.is_dir():
                shutil.copytree(item, model_copy / item.name)
            elif item.name != "saved_model.pb":
                shutil.copy2(item, model_copy / item.name)
        (model_copy / "saved_model.pb").write_bytes(saved.SerializeToString())
        model = hub.load(str(model_copy))

    def embed(texts):
        # This graph owns the Python callback and must live as long as the model.
        _ = callback_graph
        return model(texts)

    return embed
