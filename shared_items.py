import numpy as np
import pandas as pd
import random
from math import exp, sqrt, log
from scipy.stats import norm


def calculate_terminal_stock_price_GBM(S0, r, sigma, T, Z=None) -> float:

    if not Z:
        Z = random.gauss(0, 1)  # Generate a standard normal random variable if not provided

    # Calculate the drift and diffusion components
    drift = (r - 0.5 * sigma ** 2) * T
    diffusion = sigma * sqrt(T) * Z

    # Calculate the terminal stock price
    ST = S0 * exp(drift + diffusion)

    return ST


def simulate_stock_price_path_GBM(S0=100, r=0.05, sigma=0.2, T=1, dt=1/252) -> pd.Series:
    
    N = int(T/dt)
    t = np.linspace(0, T, N)
    W = np.random.standard_normal(size=N)
    W = np.cumsum(W) * np.sqrt(dt)
    X = (r - 0.5 * sigma**2) * t + sigma * W
    S = S0 * np.exp(X)
    
    return np.array(S)


def generate_stock_price_path_heston(S0, v0, r, k, theta, xi, rho, T, n_steps):

    dt = T / n_steps
    t = np.linspace(0, T, n_steps+1)
    S = np.zeros(n_steps+1)
    v = np.zeros(n_steps+1)

    S[0] = S0
    v[0] = v0

    for i in range(1, n_steps+1):
        z1 = np.random.normal()
        z2 = np.random.normal()
        # Correlated Brownian motions
        w1 = z1
        w2 = rho * z1 + np.sqrt(1 - rho**2) * z2

        v_pos = max(v[i-1], 0.0)  # full truncation
        v[i] = v[i-1] + k * (theta - v_pos) * dt + xi * np.sqrt(v_pos * dt) * w2
        v[i] = max(v[i], 0.0)  # ensure nonnegative

        S[i] = S[i-1] * np.exp((r - 0.5 * v_pos) * dt + np.sqrt(v_pos * dt) * w1)

    return t, S, v


# Black-Scholes formula for European Call Option
def calculate_european_call_option_price_black_scholes(S0, K, r, sigma, T) -> float:

    d1 = (log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    return S0 * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)