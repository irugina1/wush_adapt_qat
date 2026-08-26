import torch

from .linear import SimulatedTwistFormerLinear

# Defaults for the 'simulated' kernel's fake-quant grid (all-none == a plain
# bf16 linear), so configs only need to spell out the parts they change.
_SIMULATED_DEFAULT_GRID = {
    'fwd': {'had_x': 'none', 'had_w': 'none', 'quant_x': 'none', 'quant_w': 'none'},
    'bwd1': {'had_e': 'none', 'had_w': 'none', 'quant_e': 'none', 'quant_w': 'none'},
    'bwd2': {'had_e': 'none', 'had_x': 'none', 'quant_e': 'none', 'quant_x': 'none'},
    'simulate': True,
}


def _merge_simulated_grid(config):
    """Deep-merge the config over the defaults, per fwd/bwd1/bwd2 block: a
    partially specified block keeps that block's remaining defaults, and an
    unknown key inside a block fails here at wrap time instead of as a
    KeyError deep inside the kernel's first forward."""
    merged = dict(_SIMULATED_DEFAULT_GRID)
    for key, value in (config or {}).items():
        if key in ('fwd', 'bwd1', 'bwd2'):
            block = dict(_SIMULATED_DEFAULT_GRID[key])
            unknown = set(value) - set(block)
            if unknown:
                raise ValueError(
                    f'Unknown keys {sorted(unknown)} in quant_config.{key}; '
                    f'expected a subset of {sorted(block)}')
            block.update(value)
            merged[key] = block
        else:
            merged[key] = value
    return merged


def swap_module(network, module_name, new_module):
    name_parts = module_name.split('.')
    parent = network
    for part in name_parts[:-1]:
        if part.isdigit():
            parent = parent[int(part)]
        else:
            parent = getattr(parent, part)

    last_part = name_parts[-1]
    if last_part.isdigit():
        parent[int(last_part)] = new_module
    else:
        setattr(parent, last_part, new_module)


def is_wrapped(model):
    for _, module in model.named_modules():
        if isinstance(module, SimulatedTwistFormerLinear):
            return True
    return False


def wrap_linear_module(module, config):
    kernel = config.get('kernel', 'simulated')
    if kernel == 'base':
        print(f'not wrapping since kernel is {kernel}')
        return module
    elif kernel in ('simulated', 'none'):
        print(f'wrapping with {kernel}', end=' -> ')
        return SimulatedTwistFormerLinear.from_unquantized(
            module, hq_config=_merge_simulated_grid(config))
    else:
        raise ValueError(f'Unsupported kernel: {kernel}')


def wrap_model(model, config, exceptions=['classifier', 'lm_head']):
    assert config is not None, "config is required"
    setattr(model, "hadamard_config", config)
    print("wrapping config:", getattr(model, "hadamard_config"))

    assert not is_wrapped(model), "model is already wrapped"

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            if any([exc in name for exc in exceptions]):
                print(f"skipped wrapping {name}")
                continue
            wrapped_module = wrap_linear_module(module, config)
            swap_module(model, name, wrapped_module)
            print(f"{name} wrapped")

    return model


def unwrap_model(model):
    assert is_wrapped(model), "model is not wrapped"
    delattr(model, "hadamard_config")

    for name, module in model.named_modules():
        if isinstance(module, SimulatedTwistFormerLinear):
            swap_module(model, name, module.unwrap())
            print(f"{name} unwrapped")

    return model
