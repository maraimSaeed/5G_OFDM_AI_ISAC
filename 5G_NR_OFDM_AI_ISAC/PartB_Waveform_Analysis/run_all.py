"""Run all Part B waveform-analysis experiments."""
from papr_analysis import run_papr
from cfo_analysis import run_cfo

if __name__ == "__main__":
    print("=" * 55)
    print("PART B - WAVEFORM ANALYSIS")
    print("=" * 55)
    run_papr()
    run_cfo()
    print("\nPart B completed. See the results/ folder.")
