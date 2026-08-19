import torch

from .linear import SimulatedTwistFormerLinear
from .jetfire_sim import JetfireSimLinear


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
        if isinstance(module, (SimulatedTwistFormerLinear, JetfireSimLinear)):
            return True
    return False


def wrap_linear_module(module, config):
    kernel = config.get('kernel', 'simulated')
    if kernel == 'base':
        print(f'not wrapping since kernel is {kernel}')
        return module
    elif kernel == 'jetfire_int8':
        print(f'wrapping with {kernel}', end=' -> ')
        return JetfireSimLinear.from_unquantized(module, precision='int8')
    elif kernel == 'jetfire_fp6':
        print(f'wrapping with {kernel}', end=' -> ')
        return JetfireSimLinear.from_unquantized(module, precision='fp6')
    else:
        print(f'wrapping with {kernel}', end=' -> ')
        return SimulatedTwistFormerLinear.from_unquantized(module, hq_config=config)


def wrap_model(model, config, exceptions=['classifier', 'lm_head']):
    from llmfoundry.models.hf.model_wrapper import HuggingFaceModelWithFSDP
    orig_model = model
    if HuggingFaceModelWithFSDP is not None and isinstance(model, HuggingFaceModelWithFSDP):
        model = model.model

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
            setattr(wrapped_module, 'layer_name', name)
            swap_module(model, name, wrapped_module)
            print(f"{name} wrapped")

    return orig_model


def unwrap_model(model):
    assert is_wrapped(model), "model is not wrapped"
    delattr(model, "hadamard_config")

    for name, module in model.named_modules():
        if isinstance(module, (SimulatedTwistFormerLinear, JetfireSimLinear)):
            swap_module(model, name, module.unwrap())
            print(f"{name} unwrapped")

    return model
