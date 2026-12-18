import io
import unittest

import numpy as np

from dev.tools.nano_mlx_bridge import records


class NanoMlxBridgeTests(unittest.TestCase):
    pattern = "M-M*E"

    def entries(self, name, shape, dtype="BF16", data=b""):
        nbytes = np.prod(shape).item() * {"BF16": 2, "F32": 4, "U32": 4, "U8": 1}[dtype]
        return list(
            records(io.BytesIO(data), name, dtype, shape, 0, nbytes, self.pattern)
        )

    def test_undo_vision_qk_permutation_and_patch_transpose(self):
        # Q and K columns have one distinct BF16 bit pattern per row.
        col = np.arange(2048, dtype="<u2").reshape(16, 64, 2)
        mlx = col.transpose(0, 2, 1).reshape(2048, 1).repeat(2048, axis=1)
        for proj in ("q", "k"):
            name = f"vision_tower.transformer.layers.2.attention.{proj}_proj.weight"
            (entry,) = self.entries(name, list(mlx.shape), data=mlx.tobytes())
            self.assertEqual(
                entry.name,
                f"vision_encoder.transformer.layers.2.attention.w{proj}.weight",
            )
            actual = np.frombuffer(entry.rewrite, dtype="<u2").reshape(2048, 2048)
            np.testing.assert_array_equal(actual[:, 0], col.ravel())
            np.testing.assert_array_equal(actual[:, -1], col.ravel())
        patches = np.arange(2048 * 14 * 14 * 3, dtype="<u2").reshape(2048, 14, 14, 3)
        (entry,) = self.entries(
            "vision_tower.patch_conv.weight",
            list(patches.shape),
            data=patches.tobytes(),
        )
        self.assertEqual(entry.shape, [2048, 3, 14, 14])
        self.assertEqual(entry.rewrite, patches.transpose(0, 3, 1, 2).tobytes())

    def test_fused_predictor_and_delta_product_ranges(self):
        for prefix, target, projection, widths in (
            ("mtp.layers.0", "mtp_layers.0", "qkv_proj", [4096, 256, 256]),
            ("model.layers.1", "layers.2", "wqkv_gate", [3072, 9216, 4608, 1536]),
        ):
            entries = self.entries(
                f"language_model.{prefix}.self_attn.{projection}.weight",
                [sum(widths), 3072],
            )
            names = ["wq", "wk", "wv", "wo_gate"][: len(widths)]
            self.assertEqual(
                [e.name for e in entries],
                [f"{target}.attention.{p}.weight" for p in names],
            )
            self.assertEqual(
                [e.offset for e in entries],
                [sum(widths[:i]) * 6144 for i in range(len(widths))],
            )
            self.assertTrue(all(e.rewrite is None for e in entries))

    def test_moe_shares_mixer_number_dense_ffn_has_own_number(self):
        base = "language_model.model.layers."
        (dense,) = self.entries(base + "0.mlp.w2.weight", [3072, 12288])
        self.assertEqual(dense.name, "layers.1.ffn.ffn.w2.weight")
        experts = self.entries(
            base + "2.mlp.switch_mlp.w1.weight", [512, 4096, 96], "U32"
        )
        self.assertEqual(len(experts), 512)
        self.assertEqual(experts[-1].name, "layers.3.experts.511.w1.weight")
        self.assertEqual(experts[-1].offset, 511 * 4096 * 384)
        self.assertEqual(experts[-1].shape, [4096, 384])
        self.assertEqual(experts[-1].dtype, "U8")
        self.assertIsNone(experts[-1].rewrite)

    def test_cast_back_to_bf16_only_if_exact(self):
        key = "language_model.model.wide_residual_readout.read_logit"
        data = np.array([0.0, 1.0, -1.0], dtype="<f4")
        restored, padding = self.entries(key, [3], "F32", data.tobytes())
        self.assertEqual(restored.rewrite, bytes.fromhex("0000803f80bf"))
        self.assertEqual(padding.offset, len(restored.rewrite))
        self.assertEqual(padding.offset + padding.size, data.nbytes)
        data[0] = 1.000001
        with self.assertRaises(ValueError):
            self.entries(key, [3], "F32", data.tobytes())

    def test_rejects_further_quantization_and_unrecognized_layouts(self):
        with self.assertRaises(ValueError):
            self.entries("language_model.lm_head.weight", [262144, 768], "U32")
        with self.assertRaises(ValueError):
            self.entries("model.layers.0.self_attn.wqkv_gate.weight", [18432, 3072])


if __name__ == "__main__":
    unittest.main()
