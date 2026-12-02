import numpy as np
import pytest

from gems.postprocess import LitFraction


def test_lit_fraction_lights_the_top_share_and_keeps_nan():
    p = np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.6, 0.7, 0.8, 0.9, np.nan]], dtype=np.float32)

    out = LitFraction(0.2)(p)

    assert np.isnan(out[1, 4])
    assert out[1, 3] == 1 and out[1, 2] == 1 and np.nansum(out) == 2


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
def test_lit_fraction_must_be_a_share(fraction):
    with pytest.raises(ValueError, match="lit_fraction"):
        LitFraction(fraction)
