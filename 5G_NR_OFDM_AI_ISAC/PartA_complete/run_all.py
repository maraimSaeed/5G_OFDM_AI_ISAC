"""Run the complete Part A experiment suite."""
from simulation import run_awgn, run_tapped, run_tdlc
from channel_estimation import run_channel_estimation
from cp_isi_experiment import run_cp_experiment
from pathlib import Path

def main():
    print("\n[1/5] TX/RX loopback")
    from test_loopback import run
    run()
    print("\n[2/5] AWGN")
    run_awgn()
    print("\n[3/5] Project tapped-delay-line channel")
    run_tapped()
    print("\n[4/5] CP/ISI experiment")
    run_cp_experiment()
    print("\n[5/5] Pilot channel estimation")
    run_channel_estimation()
    npz=Path(__file__).resolve().parent/"tdlc_channel_data.npz"
    if npz.exists():
        print("\n[Extra] Official Sionna TDL-C")
        run_tdlc()
    else:
        print("\nTDL-C skipped: tdlc_channel_data.npz is missing.")
    print("\nPart A experiment suite finished. Check results/.")

if __name__=="__main__": main()
