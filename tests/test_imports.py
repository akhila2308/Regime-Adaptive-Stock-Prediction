"""
Simple smoke test to ensure required packages import correctly.
"""

def test_basic_imports():
    import importlib
    modules = [
        "numpy", "pandas", "sklearn", "xgboost", "lightgbm",
        "catboost", "torch", "transformers", "statsmodels", "prophet",
        "hmmlearn", "shap", "mapie"
    ]
    for m in modules:
        importlib.import_module(m)
