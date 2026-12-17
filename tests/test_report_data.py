import numpy as np
import pytest

from report_data import new_mass


@pytest.mark.parametrize("n,k", [(1,0), (1,1), (50,10), (20000,500), (10,10)])
def test_geometric_post_change_share(n, k):
    ages = np.arange(n) / max(n - 1, 1)
    for decay in (0, 1e-9, 3, 8):
        weights = np.exp(-decay * ages)
        assert new_mass(n, k, decay) == pytest.approx(weights[:k].sum() / weights.sum())
    assert new_mass(n, k, 8) >= new_mass(n, k, 3) >= new_mass(n, k, 0)
