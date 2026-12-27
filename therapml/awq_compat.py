"""Make autoawq importable with newer transformers versions.

autoawq 0.2.9 imports `PytorchGELUTanh`, which transformers has since renamed to
`GELUTanh`. PEFT imports autoawq whenever it is installed, so without this alias
`get_peft_model` crashes even for models that don't use AWQ.

Import this module before creating a LoRA adapter or importing `awq`:

    import therapml.awq_compat  # noqa: F401
"""
from transformers import activations

if not hasattr(activations, "PytorchGELUTanh"):
    activations.PytorchGELUTanh = activations.GELUTanh
