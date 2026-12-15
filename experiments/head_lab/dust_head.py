"""Local Dust head trial. Generate text first, then export a reviewed program separately."""

import argparse
import os
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
MODELS = ROOT / "models"
OUTPUT = LAB / "out" / "dust"
sys.path[:0] = [str(ROOT), str(MODELS / "comfyui-dust")]


def load_view(path):
    """Keep the entire head in frame and composite transparent renders on white."""
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    view = Image.new("RGB", (512, 512), "white")
    view.paste(image, ((512 - image.width) // 2, (512 - image.height) // 2), image)
    return view


def mesh_views(path):
    """Render the A–D camera angles in Sandflow's model card from a front-matched GLB."""
    import numpy as np
    from PIL import Image
    import trimesh
    from head_render import Camera, SIZE, rasterize

    scene = trimesh.load_scene(path, process=False)
    if not scene.metadata.get("frontMatch") or len(scene.geometry) != 1:
        raise ValueError("Use a single-surface FLUX front-matched head")
    head = scene.to_mesh()
    center = head.bounds.mean(axis=0)
    rotations = []
    for azimuth, elevation in [(45, 35.26), (225, 35.26), (135, -35.26), (315, -35.26)]:
        # Sand3D uses +Z up. Supergeil uses +Y up, with the nose towards +Z.
        a, e = np.radians([azimuth, elevation])
        eye = np.array([np.cos(e) * np.cos(a), np.sin(e), -np.cos(e) * np.sin(a)])
        right = np.array([-np.sin(a), 0, -np.cos(a)])
        rotations.append(np.stack([right, np.cross(eye, right), eye]))

    # Keep one scale for all four views, leaving space around the longest lock.
    radius = max(np.abs((head.vertices - center) @ r[:2].T).max() for r in rotations)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("The head needs finite, nonzero dimensions")
    images = []
    for rotation in rotations:
        camera = Camera(center, rotation, 235 / radius, (SIZE / 2, SIZE / 2))
        image = np.full((SIZE, SIZE, 3), 255, np.uint8)
        depth = np.full((SIZE, SIZE), -np.inf)
        rasterize(head, camera, depth, np.zeros_like(depth, dtype=np.uint8), 1, image, unlit=True)
        images.append(Image.fromarray(image))
    return images, round(float(head.extents.max()) * 1000)


def generate(args, program):
    # Only use the installed weights. A portrait never goes to the model hub.
    os.environ["HF_HUB_OFFLINE"] = "1"
    from generate.prompt import header, prompt
    from mlx_vlm import generate as infer, load

    if args.head:
        images, measured = mesh_views(args.head)
    else:
        images, measured = [load_view(path) for path in args.views], 0
    # Keep the fixed camera order instead of using the benchmark's shuffled list.
    parts, _ = prompt(0, args.text, images, header(largest_dimension=args.size_mm or measured))
    model, processor = load(str(MODELS / "dust-2b"))
    result = infer(model, processor, prompt="".join(parts), image=images or None,
                   temperature=args.temperature, max_tokens=15000, verbose=True)
    if result.finish_reason == "length" or not result.text.strip():
        raise SystemExit("Dust did not finish a program. Try different views or a shorter description.")
    with program.open("x", encoding="utf-8") as file:
        file.write(result.text)
    print(f"Review {program} before exporting. Treat the text as untrusted code.")


def export(program, output):
    from execute import execute

    # The upstream executor checks the program and runs it in a separate worker.
    python = MODELS / "sand3d-env" / "bin" / "python"
    result = execute(program.read_text(encoding="utf-8"), form="parts", python=str(python))
    if not result.ok:
        raise SystemExit(f"{result.status} {result.error}\n{result.log[-2000:]}")
    with output.open("xb") as file:
        file.write(result.glb)
    print(output, result.details)


def portrait(mesh_path, hair_prefixes):
    """Pack solid Dust colours into the texture required by the mirror's local GLB reader."""
    import numpy as np
    from PIL import Image
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals
    from head_render import linear_to_srgb

    scene = trimesh.load_scene(mesh_path, process=False)
    groups = {}
    skin = []
    prefixes = tuple(hair_prefixes)
    for part in scene.dump():
        name = part.metadata["node"]
        if not len(part.faces) or not np.isfinite(part.vertices).all() or not np.isfinite(part.vertex_normals).all():
            raise ValueError(f"{name} has invalid geometry")
        material = getattr(part.visual, "material", None)
        if (not isinstance(material, PBRMaterial) or material.baseColorTexture is not None
                or part.visual.vertex_attributes.get("color") is not None):
            raise ValueError("This experiment only supports solid-colour materials")
        color = material.baseColorFactor
        if color is None or color[3] != 255:
            raise ValueError(f"{name} needs an opaque base colour")
        hair = name.startswith(prefixes)
        key = (hair, tuple(color[:3]))
        groups.setdefault(key, []).append(part)
        if not hair:
            skin.append((np.prod(part.extents), key))
    if not skin or (hair_prefixes and not any(hair for hair, _ in groups)):
        raise ValueError("Check the hair node names in the Dust program")

    # The mirror samples the first skin mesh for the body colour. Keep eye and lip
    # colours off that mesh, even when they have more vertices than the face.
    _, face = max(skin)
    result = trimesh.Scene()
    for index, key in enumerate(sorted(groups, key=lambda key: key != face)):
        hair, color = key
        name = "Portrait" if key == face else f"Hair_{index}" if hair else f"Detail_{index}"
        parts = groups[key]
        vertices, faces = trimesh.util.append_faces([p.vertices for p in parts], [p.faces for p in parts])
        srgb = linear_to_srgb(np.array(color) / 255)
        texture = Image.new("RGB", (4, 4), tuple(np.rint(255 * srgb).astype(int)))
        visual = TextureVisuals(uv=np.full((len(vertices), 2), .5), material=PBRMaterial(
            baseColorTexture=texture, roughnessFactor=.8, metallicFactor=0))
        mesh = trimesh.Trimesh(vertices, faces, visual=visual, process=False,
                               vertex_normals=np.vstack([p.vertex_normals for p in parts]))
        result.add_geometry(mesh, geom_name=name, node_name=name)
    return result.export(file_type="glb")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("generate", help="Write a Sand3D program as plain text")
    build.add_argument("name")
    build.add_argument("views", type=Path, nargs="*")
    build.add_argument("--head", type=Path, help="Render four views of a front-matched Supergeil GLB")
    build.add_argument("--text", help="Description for a text-only trial")
    build.add_argument("--size-mm", type=int, default=0, help="Override the longest side in mm")
    build.add_argument("--temperature", type=float, default=0)
    convert = commands.add_parser("export", help="Run a reviewed program with the Sandflow executor")
    convert.add_argument("name")
    fit = commands.add_parser("mirror", help="Make a separate GLB for Edit avatar")
    fit.add_argument("name")
    fit.add_argument("--hair", nargs="+", default=[], help="Prefixes of the hair mesh names")
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in {".", ".."}:
        parser.error("Use a file stem for the trial name")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    program = OUTPUT / f"{args.name}.txt"
    mesh = OUTPUT / f"{args.name}.glb"
    if args.command == "generate":
        sources = (args.views, (args.text or "").strip(), args.head)
        if sum(map(bool, sources)) != 1 or len(args.views) > 4:
            parser.error("Supply one to four local views, --head or --text")
        if args.size_mm < 0 or not 0 <= args.temperature <= 1:
            parser.error("Use a nonnegative size and a temperature from 0 to 1")
        if program.exists() or mesh.exists():
            parser.error("Choose a new trial name to keep the previous result")
        generate(args, program)
    elif args.command == "export":
        if not program.is_file() or mesh.exists():
            parser.error("Expected a generated program without an existing GLB")
        export(program, mesh)
    else:
        data = portrait(mesh, args.hair)
        output = OUTPUT / f"{args.name}-mirror.glb"
        with output.open("xb") as file:
            file.write(data)
        print(output)


if __name__ == "__main__":
    main()
