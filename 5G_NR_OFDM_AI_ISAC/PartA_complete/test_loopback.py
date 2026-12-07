"""Quick TX/RX loopback tests for all requested modulation/numerology settings."""
import numpy as np
from config import OFDMConfig
from transmitter import make_grid
from modulation import demodulate, bit_errors

def run():
    for mu in (0,1,3):
        for mod in ("QPSK","16QAM","64QAM"):
            cfg=OFDMConfig(mu=mu,modulation=mod,n_symbols=5)
            grid,bits=make_grid(cfg,np.random.default_rng(123))
            bhat=demodulate(grid[:,cfg.used_bins].reshape(-1),mod)
            errors,n=bit_errors(bits,bhat)
            print(f"mu={mu}, SCS={cfg.scs_hz/1000:g} kHz, {mod}: errors={errors}/{n}")
            assert errors==0
    print("All 9 loopback tests passed.")

if __name__=="__main__": run()
