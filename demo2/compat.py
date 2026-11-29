"""Work-around for Windows 'Application Control' / Smart App Control blocking scikit-learn's compiled
HistGradientBoosting extension (e.g. "DLL load failed while importing _predictor").

This demo only uses RandomForest and IsolationForest, never HistGradientBoosting, but `import sklearn.ensemble`
loads that module eagerly.  If the normal import fails, we register a harmless stand-in for it and import again.
On machines where nothing is blocked this file does nothing.
"""
import sys
import types


def _ensure_sklearn_ensemble():
    try:
        import sklearn.ensemble  # noqa: F401
        return
    except ImportError as exc:
        msg = str(exc)
        if "DLL load failed" not in msg and "_predictor" not in msg and "_hist_gradient_boosting" not in msg:
            raise
    # drop anything half-imported, then stub out the blocked module
    for name in [m for m in sys.modules if m == "sklearn.ensemble" or m.startswith("sklearn.ensemble.")]:
        del sys.modules[name]

    class _Unavailable:
        def __init__(self, *args, **kwargs):
            raise ImportError("HistGradientBoosting is disabled on this machine (blocked by Windows policy).")

    stub = types.ModuleType("sklearn.ensemble._hist_gradient_boosting.gradient_boosting")
    stub.HistGradientBoostingClassifier = _Unavailable
    stub.HistGradientBoostingRegressor = _Unavailable
    sys.modules[stub.__name__] = stub
    import sklearn.ensemble  # noqa: F401


_ensure_sklearn_ensemble()
