"""Initialize Ray with project environment, then execute installed Slime unchanged."""
from functools import wraps
import importlib
import os
import runpy
import signal
import sys


_SGLANG_PARALLEL_ARGUMENT_ALIASES = (
    ('sglang_data_parallel_size', 'sglang_dp_size'),
    ('sglang_pipeline_parallel_size', 'sglang_pp_size'),
    ('sglang_expert_parallel_size', 'sglang_ep_size'),
)


def normalize_sglang_parallel_args(args):
    """Populate both old and new SGLang parallel-size namespace fields.

    SGLang releases have used both the verbose ``*_parallel_size`` names and
    the shorter ``*_size`` names.  Terminal-RSI's Slime validation currently
    reads the verbose fields and then writes the short aliases, so an SGLang
    release which only registers the short fields otherwise fails before any
    rollout worker starts.
    """
    populated = []
    for verbose_name, short_name in _SGLANG_PARALLEL_ARGUMENT_ALIASES:
        verbose_value = getattr(args, verbose_name, None)
        short_value = getattr(args, short_name, None)
        if verbose_value is not None:
            value = verbose_value
        elif short_value is not None:
            value = short_value
        else:
            raise AttributeError(
                'Installed SGLang registered neither '
                f'{verbose_name!r} nor {short_name!r}; its ServerArgs API is '
                'not compatible with this Terminal-RSI launcher.'
            )
        if getattr(args, verbose_name, None) != value:
            setattr(args, verbose_name, value)
            populated.append(verbose_name)
        if getattr(args, short_name, None) != value:
            setattr(args, short_name, value)
            populated.append(short_name)
    return populated


def install_sglang_argument_compatibility(arguments_module=None):
    """Wrap Slime's validator without changing the installed framework."""
    if arguments_module is None:
        arguments_module = importlib.import_module(
            'slime.backends.sglang_utils.arguments'
        )
    original_validate = arguments_module.validate_args
    if getattr(original_validate, '_appworld_sglang_compatibility', False):
        return False

    @wraps(original_validate)
    def compatible_validate(args):
        populated = normalize_sglang_parallel_args(args)
        if populated:
            print(
                'AppWorld SGLang compatibility: populated argument aliases: '
                + ', '.join(populated),
                flush=True,
            )
        return original_validate(args)

    compatible_validate._appworld_sglang_compatibility = True
    arguments_module.validate_args = compatible_validate

    # Normally slime.utils.arguments is imported after this adapter.  Update
    # its local alias too when another dependency imported it earlier.
    slime_arguments = sys.modules.get('slime.utils.arguments')
    if (slime_arguments is not None and
            getattr(slime_arguments, 'sglang_validate_args', None) is original_validate):
        slime_arguments.sglang_validate_args = compatible_validate
    return True


if __name__ == '__main__':
    def terminate(signum, frame):
        raise KeyboardInterrupt('Training termination requested')
    signal.signal(signal.SIGTERM, terminate)
    import ray
    install_sglang_argument_compatibility()
    script, *arguments = sys.argv[1:]
    keys = ['APPWORLD_GRPO_CONFIG', 'TENSORBOARD_DIR', 'PYTHONPATH',
            'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'CUDA_DEVICE_MAX_CONNECTIONS',
            'PYTHONUNBUFFERED', 'RAY_DEDUP_LOGS']
    ray.init(log_to_driver=True, runtime_env={'env_vars': {k:os.environ[k] for k in keys if k in os.environ}})
    sys.argv = [script, *arguments]
    try:
        runpy.run_path(script, run_name='__main__')
    finally:
        ray.shutdown()
