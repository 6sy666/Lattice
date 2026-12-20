"""Clone estimators without carrying fitted components across data partitions."""

from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted


def _components(root):
    """Visit nested estimators, including those stored in lists and mappings."""
    seen = set()
    pending = [root]
    while pending:
        part = pending.pop()
        if id(part) in seen or isinstance(part, type):
            continue
        seen.add(id(part))
        if isinstance(part, dict):
            pending.extend(part.values())
        elif isinstance(part, (list, tuple)):
            pending.extend(part)
        elif hasattr(part, "get_params"):
            if hasattr(part, "fit"):
                yield part
            pending.extend(part.get_params(deep=False).values())


def fresh_estimator(estimator):
    """Reject shared estimators and fitted state retained by custom clones."""
    model = clone(estimator)
    original = {id(part) for part in _components(estimator)}
    for part in _components(model):
        if id(part) in original:
            raise ValueError("Use cloneable estimators without frozen components.")
        try:
            check_is_fitted(part)
        except NotFittedError:
            continue
        # Stateless transformers can pass check_is_fitted before their first fit.
        if hasattr(part, "__sklearn_is_fitted__") or any(
            key.endswith("_") and not key.startswith("__") for key in getattr(part, "__dict__", {})
        ):
            raise ValueError("A cloned component retained fitted state.")
    return model
