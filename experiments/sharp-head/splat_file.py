"""Read and write Gaussian splats as .ply files that web viewers understand.

We keep the splats in a small `Splats` object with plain NumPy arrays, so the other
scripts can cut, move and merge them without knowing the file format.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# A Gaussian colour is stored as the first "spherical harmonics" value.
# This constant converts between that value and a normal 0..1 colour.
SH_DEGREE_0 = 0.28209479177387814

PLY_FIELDS = [
    "x", "y", "z",
    "f_dc_0", "f_dc_1", "f_dc_2",
    "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3",
]
PLY_DTYPE = np.dtype([(name, "<f4") for name in PLY_FIELDS])


@dataclass
class Splats:
    """A set of N Gaussians.

    positions: N x 3, centre of each Gaussian.
    scales: N x 3, size of each Gaussian along its own three axes.
    rotations: N x 4, quaternion (w, x, y, z) that turns the Gaussian's axes.
    colors: N x 3, sRGB colour, each value from 0 to 1.
    opacities: N, from 0 (invisible) to 1 (solid).
    """

    positions: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray
    colors: np.ndarray
    opacities: np.ndarray

    def __len__(self) -> int:
        return len(self.positions)

    def select(self, keep: np.ndarray) -> "Splats":
        """Return only the Gaussians where `keep` is True (or the given indices)."""
        return Splats(
            self.positions[keep], self.scales[keep], self.rotations[keep],
            self.colors[keep], self.opacities[keep],
        )


def merge(parts: list[Splats]) -> Splats:
    """Put several sets of Gaussians into one set."""
    return Splats(
        np.concatenate([part.positions for part in parts]),
        np.concatenate([part.scales for part in parts]),
        np.concatenate([part.rotations for part in parts]),
        np.concatenate([part.colors for part in parts]),
        np.concatenate([part.opacities for part in parts]),
    )


def save_ply(splats: Splats, path: Path) -> None:
    """Write the splats in the standard 3D Gaussian Splatting .ply layout."""
    # The file format stores opacity and scale in a "stretched" form (logit and log).
    opacity = np.clip(splats.opacities, 1e-6, 1 - 1e-6)
    rows = np.empty(len(splats), dtype=PLY_DTYPE)
    rows["x"], rows["y"], rows["z"] = splats.positions.T
    sh = (np.clip(splats.colors, 0.0, 1.0) - 0.5) / SH_DEGREE_0
    rows["f_dc_0"], rows["f_dc_1"], rows["f_dc_2"] = sh.T
    rows["opacity"] = np.log(opacity / (1 - opacity))
    log_scales = np.log(np.maximum(splats.scales, 1e-9))
    rows["scale_0"], rows["scale_1"], rows["scale_2"] = log_scales.T
    rows["rot_0"], rows["rot_1"], rows["rot_2"], rows["rot_3"] = splats.rotations.T

    header_lines = ["ply", "format binary_little_endian 1.0", f"element vertex {len(splats)}"]
    header_lines += [f"property float {name}" for name in PLY_FIELDS]
    header_lines += ["end_header", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write("\n".join(header_lines).encode("ascii"))
        file.write(rows.tobytes())


def load_ply(path: Path) -> Splats:
    """Read a .ply file written by save_ply."""
    with path.open("rb") as file:
        header = b""
        while not header.endswith(b"end_header\n"):
            line = file.readline()
            if not line:
                raise ValueError(f"{path} is not a complete .ply file.")
            header += line
        count = next(
            int(line.split()[2]) for line in header.decode("ascii").splitlines()
            if line.startswith("element vertex")
        )
        rows = np.frombuffer(file.read(count * PLY_DTYPE.itemsize), dtype=PLY_DTYPE)

    def columns(names: list[str]) -> np.ndarray:
        return np.stack([rows[name] for name in names], axis=1).astype(np.float32)

    return Splats(
        positions=columns(["x", "y", "z"]),
        scales=np.exp(columns(["scale_0", "scale_1", "scale_2"])),
        rotations=columns(["rot_0", "rot_1", "rot_2", "rot_3"]),
        colors=columns(["f_dc_0", "f_dc_1", "f_dc_2"]) * SH_DEGREE_0 + 0.5,
        opacities=1.0 / (1.0 + np.exp(-rows["opacity"].astype(np.float32))),
    )
