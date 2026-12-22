import sys

import torch


def install():
    if "flashinfer" in sys.modules:
        return

    def direct(*args, **kwargs):
        return lambda fn: fn

    library = torch.library
    custom_op, register_fake = library.custom_op, library.register_fake
    library.custom_op = library.register_fake = direct
    try:
        import flashinfer
    except ImportError:
        return
    finally:
        library.custom_op, library.register_fake = custom_op, register_fake
    for name, module in list(sys.modules.items()):
        if name.startswith("flashinfer") and hasattr(module, "register_custom_op"):
            module.register_custom_op = module.register_fake_op = direct


install()
