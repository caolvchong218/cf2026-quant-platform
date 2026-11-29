"""Reproduce the Project 4 event arithmetic and explicitly hypothetical DCF examples.

No trading, credentials, network calls, parameter fitting or return predictions.
numpy-financial is reused for time-zero-indexed annual cash-flow discounting.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy_financial as npf

ROOT = Path(__file__).resolve().parent


def present_value(cashflows, rate: float) -> float:
    """Annual effective rate; cashflows[0] is payable now, not in one year."""
    cf = np.asarray(cashflows, dtype=float)
    if cf.ndim != 1 or cf.size == 0 or not np.all(np.isfinite(cf)):
        raise ValueError("cashflows must be a nonempty finite one-dimensional sequence")
    if not math.isfinite(rate) or rate <= -1:
        raise ValueError("annual effective discount rate must be finite and greater than -1")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = float(npf.npv(rate, cf))
    if not math.isfinite(result):
        raise ValueError("present value exceeds finite numerical range")
    return result


def terminal_cashflow(amount: float, years: int) -> np.ndarray:
    if isinstance(years, bool) or not isinstance(years, (int, np.integer)) or years < 0:
        raise ValueError("years must be a nonnegative integer")
    if not math.isfinite(amount):
        raise ValueError("amount must be finite")
    result = np.zeros(years + 1)
    result[years] = amount
    return result


def rate_derivative(cashflows, rate: float) -> float:
    present_value(cashflows, rate)  # validate the same domain as the pricing function
    cf = np.asarray(cashflows, dtype=float)
    times = np.arange(cf.size)
    return float(np.sum(-times * cf / (1 + rate) ** (times + 1)))


def fractional_change(old: float, new: float) -> float:
    if not math.isfinite(old) or not math.isfinite(new) or old <= 0:
        raise ValueError("base must be positive and both values finite")
    return new / old - 1


def generate(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    with (ROOT / "data/nvda_event_prices.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    prices = {x["date"]: {k: float(x[k]) for k in ("open_usd", "close_usd")} for x in rows}
    before = prices["2024-08-28"]["close_usd"]
    next_open = prices["2024-08-29"]["open_usd"]
    after = prices["2024-08-29"]["close_usd"]
    event = {
        "announcement_time": "2024-08-28T16:20:00-04:00",
        "announcement_time_china": "2024-08-29T04:20:00+08:00",
        "pre_announcement_close": before,
        "next_open": next_open,
        "next_close": after,
        "pre_announcement_day_return": fractional_change(prices["2024-08-27"]["close_usd"], before),
        "close_to_next_open_return": fractional_change(before, next_open),
        "next_open_to_close_return": fractional_change(next_open, after),
        "close_to_next_close_return": fractional_change(before, after),
        "next_day_return": fractional_change(after, prices["2024-08-30"]["close_usd"]),
        "interpretation": "Observed arithmetic; not a causal earnings effect or executable strategy return.",
    }
    table = []
    for years in (1, 5):
        cf = terminal_cashflow(100, years)
        p3, p5 = present_value(cf, .03), present_value(cf, .05)
        deriv = rate_derivative(cf, .03)
        table.append({"years": years, "pv_3pct": p3, "pv_5pct": p5,
                      "change_amount": p5-p3, "change_fraction": fractional_change(p3,p5),
                      "modified_duration_at_3pct": -deriv/p3,
                      "linear_change_fraction": deriv/p3*.02})
    old = present_value(terminal_cashflow(100,5),.10)
    new = present_value(terminal_cashflow(105,5),.12)
    surprise = fractional_change(present_value(terminal_cashflow(110,1),.05),
                                 present_value(terminal_cashflow(105,1),.05))
    h = 1e-5
    cf = np.array([0., 10., 15., 20., 25., 100.])
    finite_diff = (present_value(cf,.08+h)-present_value(cf,.08-h))/(2*h)
    analytic = rate_derivative(cf,.08)
    result = {
        "scope": "Q1 and Q2 complete as researched draft; Q3 personal episode deferred by user",
        "event": event, "discounting": table,
        "hypothetical_growth_and_rate": {"old_cashflow":100,"new_cashflow":105,"years":5,
            "old_rate":.10,"new_rate":.12,"old_pv":old,"new_pv":new,
            "change_fraction":fractional_change(old,new)},
        "hypothetical_expectation_revision": {"old_expected_cashflow":110,"new_expected_cashflow":105,
            "years":1,"unchanged_rate":.05,"value_change_fraction":surprise},
        "derivative_check": {"cashflows":cf.tolist(),"rate":.08,"step":h,
            "analytic_per_unit_rate":analytic,"central_difference_per_unit_rate":finite_diff,
            "absolute_error":abs(analytic-finite_diff)},
        "data_sha256": hashlib.sha256((ROOT/'data/nvda_event_prices.csv').read_bytes()).hexdigest(),
        "runtime": {"numpy":np.__version__,"numpy_financial":npf.__version__,"matplotlib":matplotlib.__version__},
    }
    (output/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    with (output/'discounting.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'savefig.dpi':170}):
        fig,ax=plt.subplots(figsize=(7,3.1))
        labels=['Aug 28 close\n(before release)','Aug 29 open','Aug 29 close']
        ax.plot(labels,[before,next_open,after],color='black',marker='o')
        for i,p in enumerate([before,next_open,after]):ax.annotate(f'${p:.2f}',(i,p),xytext=(0,9),textcoords='offset points',ha='center')
        ax.set_ylim(115,128);ax.set_ylabel('NVDA price (USD)')
        ax.set_title('Observed event-window prices; no causal attribution')
        ax.axvline(.25,color='gray',linestyle=':',linewidth=1)
        ax.text(.28,126.8,'Release: Aug 28, 16:20 EDT',fontsize=8)
        fig.tight_layout();fig.savefig(output/'event_window.png');plt.close(fig)
        grid=np.linspace(0,.12,121)
        fig,ax=plt.subplots(figsize=(7,3.1))
        for years,style in [(1,'-'),(5,'--')]:
            vals=[present_value(terminal_cashflow(100,years),float(r)) for r in grid]
            ax.plot(100*grid,vals,color='black',linestyle=style,label=f'T = {years} year(s)')
        ax.set_xlabel('Annual effective discount rate (%)');ax.set_ylabel('Present value of 100')
        ax.set_title('Hypothetical fixed cash flows: maturity changes rate sensitivity')
        ax.legend(frameon=False);fig.tight_layout();fig.savefig(output/'discount_sensitivity.png');plt.close(fig)
    latex='\n'.join(f'{x["years"]} & {x["pv_3pct"]:.4f} & {x["pv_5pct"]:.4f} & {100*x["change_fraction"]:.4f}\\% & {x["modified_duration_at_3pct"]:.4f} \\\\' for x in table)
    table_tex=(r'\begin{tabular}{rrrrr}\toprule'+'\n'
        +r'$T$ (year) & PV at 3\% & PV at 5\% & Change & $D_{\mathrm{mod}}$ at 3\% \\\midrule'+'\n'
        +latex+'\n'+r'\bottomrule\end{tabular}'+'\n')
    (output/'discount_rows.tex').write_text(table_tex,encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    generate(parser.parse_args().output)
