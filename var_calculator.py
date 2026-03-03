import numpy as np


def generate_correlated_returns(mean_returns, cov_matrix, num_sims, num_days):
    num_assets = len(mean_returns)
    cholesky = np.linalg.cholesky(cov_matrix)

    all_sims = np.zeros((num_sims, num_days, num_assets))

    for sim in range(num_sims):
        daily_randoms = np.random.normal(size=(num_days, num_assets))
        correlated = daily_randoms @ cholesky.T
        daily_returns = mean_returns + correlated
        all_sims[sim] = daily_returns

    return all_sims


def calc_portfolio_pnl(simulated_returns, weights, portfolio_value):
    portfolio_returns = simulated_returns @ weights
    cumulative_returns = np.sum(portfolio_returns, axis=1)
    pnl = cumulative_returns * portfolio_value
    return pnl


def calc_var(pnl, confidence_level=0.95):
    var = np.percentile(pnl, (1 - confidence_level) * 100)
    return var


def calc_cvar(pnl, confidence_level=0.95):
    var = calc_var(pnl, confidence_level)
    cvar = np.mean(pnl[pnl <= var])
    return cvar


def run_simulation(
    mean_returns,
    cov_matrix,
    weights,
    portfolio_value,
    num_sims=10000,
    num_days=10,
    confidence_level=0.95,
):
    simulated = generate_correlated_returns(mean_returns, cov_matrix, num_sims, num_days)
    pnl = calc_portfolio_pnl(simulated, weights, portfolio_value)

    var = calc_var(pnl, confidence_level)
    cvar = calc_cvar(pnl, confidence_level)

    return {
        "pnl": pnl,
        "var": var,
        "cvar": cvar,
        "mean_pnl": np.mean(pnl),
        "std_pnl": np.std(pnl),
        "num_sims": num_sims,
        "num_days": num_days,
        "confidence": confidence_level,
    }


if __name__ == "__main__":
    np.random.seed(42)

    # Example: 3-asset portfolio
    mean_returns = np.array([0.0005, 0.0003, 0.0002])  # daily
    cov_matrix = np.array([
        [0.0004, 0.0001, 0.00005],
        [0.0001, 0.0003, 0.00008],
        [0.00005, 0.00008, 0.0002],
    ])
    weights = np.array([0.5, 0.3, 0.2])
    portfolio_value = 1_000_000

    result = run_simulation(mean_returns, cov_matrix, weights, portfolio_value)

    print(f"Portfolio Value: £{portfolio_value:,.0f}")
    print(f"Simulations: {result['num_sims']}")
    print(f"Holding Period: {result['num_days']} days")
    print(f"Confidence: {result['confidence']:.0%}")
    print(f"\nMean P&L:  £{result['mean_pnl']:,.2f}")
    print(f"Std P&L:   £{result['std_pnl']:,.2f}")
    print(f"VaR (95%): £{result['var']:,.2f}")
    print(f"CVaR (95%): £{result['cvar']:,.2f}")
