"""Преобразования входа, общие для обучения и сервиса."""
import numpy as np
from src.contracts import FEATURE_NAMES


def prepare_features(frame):
    """Вернуть float64 ndarray [n, 4] без метки и ключа хранилища.

    Порядок FEATURE_NAMES: log1p(amount_rub / 6000), account_age_days / 365,
    log1p(prior_orders), recent_orders_1h. Не менять входной DataFrame.
    Пустая таблица с нужными колонками даёт массив формы (0, 4).
    """
    amount = frame["amount_rub"].to_numpy(dtype=np.float64)
    age = frame["account_age_days"].to_numpy(dtype=np.float64)
    prior = frame["prior_orders"].to_numpy(dtype=np.float64)
    recent = frame["recent_orders_1h"].to_numpy(dtype=np.float64)
    result = np.column_stack((np.log1p(amount / 6000), age / 365,
                              np.log1p(prior), recent))
    assert result.shape[1] == len(FEATURE_NAMES)
    return result
