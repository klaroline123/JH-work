"""Run with Python and NumPy. Only synthetic data are used here."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from final_v1.utwdbi import calculate
from models import recovery_balance

a = np.genfromtxt(Path(__file__).with_name('example.csv'), delimiter=',', encoding='utf-8-sig', names=True)
s, d = a['S'], a['D']
dates = np.arange('2001-01', '2001-06', dtype='datetime64[M]')
np.testing.assert_array_equal(a['t'], np.arange(1, 6))
for order in (0, 1):
    val = calculate(dates, s, d, 0.5, p=order)
    np.testing.assert_allclose(val, a['I%d' % order], rtol=0, atol=1e-11)
    for end in range(1, 6):
        weights = 0.5 ** np.arange(end)[::-1]
        expected = (np.average(np.log(s[:end]/d[:end]), weights=weights) if order == 0
                    else np.log((weights @ s[:end]) / (weights @ d[:end])))
        np.testing.assert_allclose(val[end - 1], expected, atol=1e-12, rtol=0)
    print('I' if order == 0 else 'J', val)
np.testing.assert_allclose(recovery_balance(s, d, 0.5), a['H1_balance'])
np.testing.assert_allclose([sum(0.5**(i-j)*(s[j]-d[j]) for j in range(i+1)) for i in range(5)], a['F'])
print('PASS. Five synthetic months, both orders, direct sums and volume diagnostics.')

