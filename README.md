# Tehran Market-Making Research Backtests

This repository contains research-only backtests for Tehran Stock Exchange equities and delta-neutral call/put option pairs using `finpy-tse`.

The full usage guide is in Persian: [README.fa.md](README.fa.md). It documents setup, sample commands, contract data requirements, delta sizing, fee inputs, and model limitations.

The option-pair mode requires explicit buy and sell fee rates and records a pair fill only when both option legs trade through their quotes during the same order-book interval. This is not a live trading or broker-ordering system.
