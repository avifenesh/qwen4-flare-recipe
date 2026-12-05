#!/usr/bin/env python3
"""1 Hz log of the 5090's heat and clock state for timed cells: epoch, temperature, power, clock, utilization, memory,
software/hardware thermal slowdown, power cap, and whether the AC adapter is online. Stop it with SIGTERM.
usage: gpu_sampler.py OUT.csv"""
import subprocess, sys, time, signal
Q = ("temperature.gpu,power.draw,clocks.gr,utilization.gpu,memory.used,clocks_event_reasons.sw_thermal_slowdown,"
     "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_power_cap")
run = True
def stop(*_):
    global run; run = False
signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
with open(sys.argv[1], "a", buffering=1) as f:
    f.write("epoch,temp_c,power_w,clock_mhz,util,mem_mib,sw_thermal,hw_thermal,sw_power_cap,ac_online\n")
    while run:
        t = time.time()
        try:
            g = subprocess.run(["nvidia-smi", "--query-gpu=" + Q, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip().replace(" ", "")
            ac = open("/sys/class/power_supply/ADP0/online").read().strip()
            f.write(f"{t:.1f},{g},{ac}\n")
        except Exception as e:
            f.write(f"{t:.1f},error:{e}\n")
        time.sleep(max(0.0, 1.0 - (time.time() - t)))
