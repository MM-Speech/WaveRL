"""ONNX provider compatibility for GPU hosts with CPU-only ONNX Runtime."""

from contextlib import contextmanager


@contextmanager
def available_onnx_providers():
    """Route unsupported CUDA ONNX sessions to CPU during vocoder construction.

    PyTorch and ONNX Runtime can have different available backends.
    The vocoder frontend checks PyTorch, so filter ONNX providers separately.
    """
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    original = ort.InferenceSession
    if "CUDAExecutionProvider" in available:
        yield
        return

    def session(*args, **kwargs):
        requested = kwargs.get("providers")
        if requested is not None:
            supported = [provider for provider in requested if provider in available]
            kwargs["providers"] = supported or ["CPUExecutionProvider"]
        return original(*args, **kwargs)

    ort.InferenceSession = session
    try:
        yield
    finally:
        ort.InferenceSession = original
