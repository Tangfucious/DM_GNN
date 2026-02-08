# import h5py
#
# file_path = "/Users/tangfucius/Desktop/snap_098.0.hdf5"
#
# with h5py.File(file_path, "r") as f:
#     dm = f["PartType1"]
#
#     print("=== PartType1 contents ===")
#     for name, dset in dm.items():
#         print(f"{name:20s} shape={dset.shape}, dtype={dset.dtype}")

import h5py

file_path = "/Users/tangfucius/Desktop/snap_098.0.hdf5"

with h5py.File(file_path, "r") as f:
    dm = f["PartType1"]

    print("=== PartType1: first 200 entries ===")
    for name, dset in dm.items():
        print(f"\n{name}")
        print(f"shape: {dset.shape}, dtype: {dset.dtype}")

        # Handle vector vs scalar datasets cleanly
        if dset.ndim == 1:
            print(dset[:200])
        else:
            print(dset[:200, ...])


# import h5py
# import numpy as np
#
# file_path = "/Users/tangfucius/Desktop/snap_098.0.hdf5"
#
# with h5py.File(file_path, "r") as f:
#     print(f["PartType1"].keys())
#     dm = f["PartType1"]
#
#     coords = dm["Coordinates"][:]        # (N, 3) ckpc/h
#     ids    = dm["ParticleIDs"][:]        # (N,) uint64
#     vels   = dm["Velocities"][:]         # (N, 3) km*sqrt(a)/s
#
#     # Subbox-only field
#     if "Potential" in dm:
#         pot = dm["Potential"][:]         # (N,) (km/s)^2 / a
#     else:
#         raise RuntimeError(
#             "This file is not a Subbox snapshot: Potential missing"
#         )
#
#
#
# print("DM particles:", coords.shape[0])
# print("Coordinates:", coords.shape)
# print("Velocities:", vels.shape)
# print("ParticleIDs:", ids.shape)
# print("Potential:", pot.shape)
