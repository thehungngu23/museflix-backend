"""API khung DỰ ĐOÁN CỦA MUSE.

- routes framework-free (lane C, stdlib only): PredictionService,
  handle_request, make_handler — import không cần FastAPI.
- FastAPI app (bản Sếp gửi src/api.py 23:04 01/01/2027): Python ưu tiên
  package src/api/ này hơn file src/api.py cùng tên, nên app/create_app/
  EvaluateMatchRequest được nạp lười từ ../api.py chỉ khi được hỏi tới.
  Nhờ vậy worker/test routes cũ không vỡ khi chưa cài FastAPI, còn
  ``uvicorn src.api:app`` / ``from src.api import app`` vẫn chạy đúng.
"""
import importlib.util
import os

from .routes import PredictionService, handle_request, make_handler

__all__ = ["PredictionService", "handle_request", "make_handler",
           "app", "create_app", "EvaluateMatchRequest"]

_FASTAPI_ATTRS = ("app", "create_app", "EvaluateMatchRequest",
                  "storage", "pipeline")
_fastapi_module = None


def _load_fastapi_module():
    global _fastapi_module
    if _fastapi_module is None:
        path = os.path.join(os.path.dirname(__file__), "..", "api.py")
        spec = importlib.util.spec_from_file_location(
            "src.api_fastapi", os.path.normpath(path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _fastapi_module = module
    return _fastapi_module


def __getattr__(name):
    if name in _FASTAPI_ATTRS:
        return getattr(_load_fastapi_module(), name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
