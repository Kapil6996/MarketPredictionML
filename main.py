"""
Algorithmic Trading Bot - Competition Entry
This is the main entry point to start the trading agent.
"""
import sys
import os
import logging

# Ensure src/ is in the module path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

# Import core modules
# Note: Since src/ is in sys.path, we can import from src submodules or directly from src files
from src.agent import TradingAgent
import src.config as config

def main():
    # Setup central logging
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", config.LOG_LEVEL),
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    logger = logging.getLogger("main")
    logger.info("Starting Algo Trading Bot...")
    
    try:
        agent = TradingAgent()
        agent.run()
    except KeyboardInterrupt:
        logger.info("Termination requested. Exiting...")
    except Exception as e:
        logger.critical("Fatal system crash: %s", e, exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
