"""Run both the real Mumbai analysis and mechanistic benchmark."""

import run_analysis
import run_mechanistic

if __name__ == "__main__":
    run_analysis.main()
    run_mechanistic.run()

