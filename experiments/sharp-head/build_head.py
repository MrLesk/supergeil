"""Build one 3D head from three pictures (front, left, right) and save it as Gaussian splats.

Run it from this folder:

    .venv/bin/python build_head.py \\
        --front ../../selfie_front_normalized.png \\
        --left ../../selfie_left_normalized.png \\
        --right ../../selfie_right_normalized.png

The result is outputs/head.ply. Look at it with the viewer (see README.md).

The steps:
1. SHARP turns every picture into a 3D surface made of Gaussians (sharp_model.py, head_view.py).
2. Face landmarks tell us how the side pictures sit relative to the front (view_alignment.py).
3. The three surfaces are nudged until they agree where they overlap (view_agreement.py).
4. For every part of the head we keep the Gaussians of the best view (head_fusion.py).
5. The back and the top of the head, which no picture shows, are closed with a stand-in
   that continues the hair from the sides (head_completion.py).
"""

import argparse
import time
from pathlib import Path

import numpy as np

import sharp_model
from head_completion import complete_head
from head_fusion import fade_out_neck, fuse, neck_bottom
from head_view import load_view
from splat_file import merge, save_ply
from view_agreement import agree_on_depth
from view_alignment import LandmarkFinder, align_to_front, head_axes

DEFAULT_OUTPUT = sharp_model.EXPERIMENT_DIR / "outputs" / "head.ply"
# The pictures carry no camera data, so we must guess the lens. See "The lens guess" in README.md.
DEFAULT_FOCAL_MM = 50.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--front", type=Path, required=True, help="Picture of the face from the front.")
    parser.add_argument("--left", type=Path, required=True, help="Picture with the head turned to one side.")
    parser.add_argument("--right", type=Path, required=True, help="Picture with the head turned to the other side.")
    parser.add_argument(
        "--focal-mm", type=float, default=DEFAULT_FOCAL_MM,
        help="Guessed lens of the pictures, as a 35 mm equivalent focal length.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Where to save the .ply file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    total_start = time.perf_counter()
    device = sharp_model.pick_device()

    step_start = time.perf_counter()
    predictor = sharp_model.load_predictor(device)
    print(f"Loading SHARP on {device}:  {time.perf_counter() - step_start:5.1f} s (once per start)")

    step_start = time.perf_counter()
    pictures = {"front": args.front, "left": args.left, "right": args.right}
    views = [load_view(name, path, args.focal_mm, predictor, device) for name, path in pictures.items()]
    print(f"SHARP on 3 pictures:    {time.perf_counter() - step_start:5.1f} s")

    step_start = time.perf_counter()
    finder = LandmarkFinder()
    landmarks = [finder.find(view) for view in views]
    front = views[0]
    for side, side_landmarks in zip(views[1:], landmarks[1:]):
        error_m = align_to_front(front, side, landmarks[0], side_landmarks)
        turn_degrees = np.degrees(np.arccos(np.clip((np.trace(side.to_front.rotation) - 1) / 2, -1, 1)))
        print(f"  {side.name}: turned {turn_degrees:.0f} degrees, landmark error {error_m * 1000:.1f} mm")
    print(f"Lining up the pictures: {time.perf_counter() - step_start:5.1f} s")

    step_start = time.perf_counter()
    agree_on_depth(views)
    print(f"Agreeing on the shape:  {time.perf_counter() - step_start:5.1f} s")

    step_start = time.perf_counter()
    axes, eye_centre = head_axes(front, landmarks[0])
    seen, hints = fuse(views, axes, eye_centre)
    bottom_y = neck_bottom(seen)
    head = merge([seen, complete_head(seen, hints, bottom_y)])
    fade_out_neck(head, bottom_y)
    save_ply(head, args.output)
    print(f"Joining and saving:     {time.perf_counter() - step_start:5.1f} s")

    print(f"Total:                  {time.perf_counter() - total_start:5.1f} s")
    print(f"Saved {len(head):,} Gaussians to {args.output}")


if __name__ == "__main__":
    main()
