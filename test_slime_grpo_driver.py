from types import SimpleNamespace
import unittest

from slime_grpo_driver import (
    install_sglang_argument_compatibility,
    normalize_sglang_parallel_args,
)


class SlimeGRPODriverTests(unittest.TestCase):
    def test_short_sglang_names_populate_terminal_rsi_names(self):
        args = SimpleNamespace(
            sglang_dp_size=2,
            sglang_pp_size=1,
            sglang_ep_size=4,
        )

        populated = normalize_sglang_parallel_args(args)

        self.assertEqual(args.sglang_data_parallel_size, 2)
        self.assertEqual(args.sglang_pipeline_parallel_size, 1)
        self.assertEqual(args.sglang_expert_parallel_size, 4)
        self.assertEqual(populated, [
            'sglang_data_parallel_size',
            'sglang_pipeline_parallel_size',
            'sglang_expert_parallel_size',
        ])

    def test_verbose_sglang_names_populate_short_names(self):
        args = SimpleNamespace(
            sglang_data_parallel_size=3,
            sglang_pipeline_parallel_size=2,
            sglang_expert_parallel_size=1,
        )

        normalize_sglang_parallel_args(args)

        self.assertEqual(args.sglang_dp_size, 3)
        self.assertEqual(args.sglang_pp_size, 2)
        self.assertEqual(args.sglang_ep_size, 1)

    def test_verbose_names_remain_canonical_when_both_exist(self):
        args = SimpleNamespace(
            sglang_data_parallel_size=2,
            sglang_dp_size=8,
            sglang_pipeline_parallel_size=1,
            sglang_pp_size=4,
            sglang_expert_parallel_size=1,
            sglang_ep_size=2,
        )

        normalize_sglang_parallel_args(args)

        self.assertEqual(args.sglang_dp_size, 2)
        self.assertEqual(args.sglang_pp_size, 1)
        self.assertEqual(args.sglang_ep_size, 1)

    def test_missing_parallel_size_pair_fails_with_actionable_error(self):
        args = SimpleNamespace(sglang_dp_size=1, sglang_pp_size=1)

        with self.assertRaisesRegex(AttributeError, 'expert_parallel_size'):
            normalize_sglang_parallel_args(args)

    def test_installed_wrapper_normalizes_before_framework_validation(self):
        calls = []

        def validate(args):
            calls.append((args.sglang_data_parallel_size,
                          args.sglang_pipeline_parallel_size,
                          args.sglang_expert_parallel_size))

        arguments_module = SimpleNamespace(validate_args=validate)
        self.assertTrue(install_sglang_argument_compatibility(arguments_module))
        self.assertFalse(install_sglang_argument_compatibility(arguments_module))

        arguments_module.validate_args(SimpleNamespace(
            sglang_dp_size=2,
            sglang_pp_size=1,
            sglang_ep_size=1,
        ))

        self.assertEqual(calls, [(2, 1, 1)])


if __name__ == '__main__':
    unittest.main()
