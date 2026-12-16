"""Run BEFORE any measurement: records the machine, checks AC power, prints what you need for the roofline peak lookup."""
import json

import l9core as C


def main():
    C.ensure_dirs()
    info = C.system_info()
    (C.RES / "system_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print("\n--- controlled-conditions check (protocol) ---")
    if info["on_ac_power"] is True:
        print("OK: laptop is plugged in.")
    elif info["on_ac_power"] is False:
        print("WARNING: laptop is running on BATTERY. Plug in the charger and set the power mode to 'Best performance' before measuring.")
    else:
        print("Could not detect AC power (psutil missing or no battery). Confirm by hand that the charger is plugged in.")
    print("Close browsers, chat apps, IDE indexing/Run windows you do not need, and pause OneDrive/antivirus scans.")
    print("\n--- roofline peak lookup ---")
    print(f"Your CPU: {info['cpu_model']}  ({info['physical_cores']} physical / {info['logical_cpus']} logical cores)")
    print("1) Look the CPU up on the vendor page (Intel ARK / AMD product page) for: base & max turbo GHz, cores, memory type & speed.")
    print("2) Peak FP32 GFLOP/s = physical cores x GHz x FLOPs per cycle per core.")
    print("   FLOPs/cycle/core (FP32) = 32 for Intel Haswell and later (incl. 11th-gen Tiger Lake) and AMD Zen 2+: 2 FMA units x 8 float lanes x 2 ops.")
    print("   (16 for older cores with a single FMA unit, e.g. AMD Zen 1.) State which GHz you use: base or sustained all-core, not single-core turbo.")
    print("3) Peak memory bandwidth GB/s = memory channels x transfers/s (MT/s) x 8 bytes / 1000. e.g. dual-channel DDR4-3200 = 2 x 3200 x 8 / 1000 = 51.2")
    print("4) Put cpu_model, peak_gflops_fp32, peak_mem_bw_gbs and peak_source in lab09/config.yaml (section roofline).")


if __name__ == "__main__":
    main()
