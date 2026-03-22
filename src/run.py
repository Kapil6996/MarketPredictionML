"""
run.py — Main entry point for the Asset Alpha trading system.

Usage:
    python run.py train       # Train the LightGBM model on asset_alpha_training.csv
    python run.py backtest    # Run walk-forward backtester on historical data
    python run.py agent       # Start the live trading agent
    python run.py all         # train → backtest → agent (full pipeline)

Environment overrides:
    API_URL      — competition server URL (default: from config.py)
    TEAM_API_KEY — your team's API key

Quick start for hackathon:
    python run.py train
    python run.py backtest
    TEAM_API_KEY=<your_key> python run.py agent
"""
import sys, os

# Ensure project root is on the path regardless of working directory
_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)


def _banner(step: str):
    print("\n" + "=" * 62)
    print(f"  Asset Alpha Trading System — {step}")
    print("=" * 62 + "\n")


def cmd_train():
    _banner("Step 1/3 — Training LightGBM Model")
    from models.train_lgbm import train
    train()


def cmd_backtest():
    _banner("Step 2/3 — Walk-Forward Backtesting")
    import runpy, os
    runpy.run_path(
        os.path.join(_ROOT, 'backtest', 'backtester.py'),
        run_name='__main__',
    )


def cmd_agent():
    _banner("Step 3/3 — Live Trading Agent")
    from agent.live_agent import run
    run()


if __name__ == '__main__':
    cmd = sys.argv[1].lower() if len(sys.argv) > 1 else 'help'

    if cmd in ('train', 'all'):
        cmd_train()

    if cmd in ('backtest', 'all'):
        cmd_backtest()

    if cmd in ('agent', 'all'):
        cmd_agent()

    if cmd == 'help':
        print(__doc__)
        sys.exit(0)

    if cmd not in ('train', 'backtest', 'agent', 'all', 'help'):
        print(f"Unknown command: {cmd}")
        print("Valid commands: train | backtest | agent | all")
        sys.exit(1)
