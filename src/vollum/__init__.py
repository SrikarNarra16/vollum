"""Vollum: arbitrage-free implied volatility surfaces for Python.

Version 0.3 covers the whole road from a raw option chain to a checked surface:

- Black-76 and Black–Scholes prices and Greeks to third order, and vectorized
  implied volatility by Jäckel's "Let's Be Rational" with a bracketed fallback.
- An option chain read from pandas, Polars or PyArrow, with quote cleaning that says
  what it dropped and why.
- Forwards and discount factors for each expiry from put–call parity, and a check
  of every call–put pair against them.
- A raw SVI fit for each expiry, in raw, natural or jump-wings parameters, weighted
  equally, by vega or by bid–ask spread, and a butterfly arbitrage check of the
  fitted smile.
- An SVI surface that joins fitted smiles across expiries without adding arbitrage.
- An SSVI surface fitted across every expiry at once, free of static arbitrage by
  construction, with a calendar arbitrage check between expiries.
- An extended SSVI surface whose skew varies with expiry, fitted slice by slice inside
  the no-arbitrage conditions.
- The risk-neutral density at any expiry, exactly from the smile's derivatives.
- SABR implied volatility by Hagan et al.'s formula.
- A sample chain to try it all on (:mod:`vollum.data`) and plots in the house style
  (:mod:`vollum.plot`, with the ``plot`` extra).

Examples:
    >>> import vollum as vl
    >>> price = vl.black76_price(4812.5, 5000.0, 0.25, 0.18, discount=0.99)
    >>> round(float(vl.implied_vol_black76(price, 4812.5, 5000.0, 0.25, discount=0.99)), 12)
    0.18
"""

from vollum._normalized import normalized_black, normalized_vega
from vollum.arbitrage import (
    ButterflyReport,
    CalendarPair,
    CalendarReport,
    SurfaceReport,
    check_calendar,
    durrleman_g,
)
from vollum.black import (
    Greeks,
    black76_greeks,
    black76_price,
    black_scholes_greeks,
    black_scholes_price,
)
from vollum.chain import CleaningReport, OptionChain
from vollum.density import Density
from vollum.essvi import ESSVISlice, ESSVISurface, fit_essvi
from vollum.forward import ForwardCurve, ParityReport, check_parity, forwards
from vollum.iv import (
    ImpliedVolError,
    ImpliedVols,
    implied_vol,
    implied_vol_black76,
    implied_vol_black_scholes,
    normalized_implied_vol,
)
from vollum.sabr import SABR
from vollum.ssvi import SSVI, HestonLikePhi, PowerLawPhi, SSVISurface, fit_ssvi
from vollum.svi import (
    JumpWingsSVI,
    NaturalSVI,
    RawSVI,
    SVISmile,
    SVISurface,
    fit_svi,
    quote_weights,
)

__version__ = "0.3.0"

__all__ = [
    "SABR",
    "SSVI",
    "ButterflyReport",
    "CalendarPair",
    "CalendarReport",
    "CleaningReport",
    "Density",
    "ESSVISlice",
    "ESSVISurface",
    "ForwardCurve",
    "Greeks",
    "HestonLikePhi",
    "ImpliedVolError",
    "ImpliedVols",
    "JumpWingsSVI",
    "NaturalSVI",
    "OptionChain",
    "ParityReport",
    "PowerLawPhi",
    "RawSVI",
    "SSVISurface",
    "SVISmile",
    "SVISurface",
    "SurfaceReport",
    "__version__",
    "black76_greeks",
    "black76_price",
    "black_scholes_greeks",
    "black_scholes_price",
    "check_calendar",
    "check_parity",
    "durrleman_g",
    "fit_essvi",
    "fit_ssvi",
    "fit_svi",
    "forwards",
    "implied_vol",
    "implied_vol_black76",
    "implied_vol_black_scholes",
    "normalized_black",
    "normalized_implied_vol",
    "normalized_vega",
    "quote_weights",
]
