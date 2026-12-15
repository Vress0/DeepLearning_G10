import numpy as np
import pytest

from team_v9 import variants


def test_qwen_feature_blocks():
    original = np.arange(60).reshape(5,12)
    a = np.full((5,6),-1)
    b = np.full((5,6),-2)
    designs = variants(original, {'B': b, 'A': a})
    np.testing.assert_array_equal(designs['Word'],original)
    np.testing.assert_array_equal(designs['replace_B'],np.column_stack((original[:,:6], b)))
    np.testing.assert_array_equal(designs['plus_B'],np.column_stack((original, b)))
    np.testing.assert_array_equal(designs['plus_AB'],np.column_stack((original,a,b)))
    assert set(variants(original,{'B':b})) == {'Word','replace_B','plus_B'}


def test_invalid_feature_jobs():
    original = np.ones((5,10))
    for jobs in [{}, {'Qwen7B':np.ones((5,6))}, {'B':np.ones((4,6))}]:
        with pytest.raises(ValueError):
            variants(original,jobs)
