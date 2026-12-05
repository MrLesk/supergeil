"""Generate photorealistic studio cutouts + sculpted 3D PBR .glb meshes for all 8 DEMO_WARDROBE items!

Outputs to web/public/demo-garments/<id>/:
  - cutout.png
  - garment_male.glb
  - garment_female.glb
"""
import base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import time

from openai import OpenAI

# The repo root: the folder above scripts/. Found from this file's own place, so it works in every checkout.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "head_worker"))
import service
from garment_pipeline import generate_3d_garment_glb

OUT_ROOT = ROOT / "web/public/demo-garments"

STUDIO_COMMON = (
    "Ultra-photorealistic 3D ghost-mannequin studio product photograph isolated on a 100% transparent background, "
    "shot straight-on from the front at 0-degree level camera pitch with soft neutral 5500K commercial fashion lighting. "
    "Natural 3D volumetric form as if worn on an invisible human body (never flat-lay folded, no hanger, no human skin). "
    "Crisp macro fabric weave, authentic stitching, seams, and natural micro-folds."
)

GARMENT_SPECS = [
    (
        "g-coat",
        "camel-wool-coat.png",
        f"A tailored knee-length camel light-brown double-faced Italian wool overcoat, buttoned at the waist with dark horn buttons, crisp notched lapels, structured shoulders, welt side pockets, and long sleeves angled gently outward at 14 degrees from the body. {STUDIO_COMMON}",
    ),
    (
        "g-knit",
        "charcoal-merino-sweater.png",
        f"A luxury dark charcoal-grey fine merino wool crewneck long-sleeve sweater with crisp ribbed collar, ribbed wrist cuffs, ribbed waist hem, natural sleeve drape folds, and long sleeves angled gently outward at 14 degrees from the torso. {STUDIO_COMMON}",
    ),
    (
        "g-trouser",
        "ecru-wide-trouser.png",
        f"A pair of tailored cream-ecru off-white wide-leg pleated wool-linen trousers, upright full-length standing ghost-mannequin fit with crisp tailored waistband, belt loops, concealed fly, subtle front pleat creases, side slash pockets, and clean straight-wide trouser legs separated slightly. {STUDIO_COMMON}",
    ),
    (
        "g-tank",
        "ivory-rib-tank.png",
        f"A fitted warm-ivory off-white sleeveless fine-ribbed organic cotton tank top with clean bound scoop-crew neckline, sculpted sleeveless armholes, vertical rib knit texture, and neat straight hem. {STUDIO_COMMON}",
    ),
    (
        "g-denim",
        "washed-indigo-jeans.png",
        f"A pair of classic mid-washed vintage indigo selvedge straight-fit blue jeans, upright full-length standing ghost-mannequin fit with authentic denim twill weave, subtle thigh whisker fading, tobacco contrast stitching, copper rivets, five-pocket waistband with metal button, and two straight legs separated slightly. {STUDIO_COMMON}",
    ),
    (
        "g-blazer",
        "black-tailored-blazer.png",
        f"A sharp modern black tailored single-breasted wool blazer jacket, fastened at the single front button, crisp notched lapels, structured tailored shoulders, chest welt pocket, hip flap pockets, and long sleeves angled gently outward at 14 degrees from the body. {STUDIO_COMMON}",
    ),
    (
        "g-shirt",
        "sky-oxford-shirt.png",
        f"A crisp light sky-blue brushed cotton Oxford button-down long-sleeve shirt, neatly buttoned up to a relaxed open top collar button, mother-of-pearl buttons along center placket, left chest patch pocket, buttoned barrel cuffs, and sleeves angled gently outward at 14 degrees from the torso. {STUDIO_COMMON}",
    ),
    (
        "g-skirt",
        "graphite-pleated-skirt.png",
        f"A chic dark graphite-grey tailored knee-length knife-pleated wool A-line skirt, upright ghost-mannequin 3D silhouette with crisp structured waistband and sharp vertical knife pleats flaring gently to knee length. {STUDIO_COMMON}",
    ),
]


def generate_one_cutout(spec, api_key: str):
    gid, fname, prompt = spec
    gdir = OUT_ROOT / gid
    gdir.mkdir(parents=True, exist_ok=True)
    cutout_png = gdir / "cutout.png"
    if cutout_png.is_file() and cutout_png.stat().st_size > 20000:
        return gid, cutout_png, fname, 0.0
    src_png = gdir / fname
    if src_png.is_file() and src_png.stat().st_size > 20000:
        return gid, src_png, fname, 0.0
    client = OpenAI(api_key=api_key)
    t0 = time.perf_counter()
    res = client.images.generate(
        model="gpt-image-2.6-sunburst",
        prompt=prompt,
        size="1024x1024",
        background="transparent",
    )
    src_png.write_bytes(base64.b64decode(res.data[0].b64_json))
    dt = round(time.perf_counter() - t0, 2)
    print(f"[cutout] {gid} generated in {dt:.2f}s", flush=True)
    return gid, src_png, fname, dt


def main():
    t_all = time.perf_counter()
    api_key = service.load_openai_key()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("1/2 Generating 8 studio ghost-mannequin cutouts in parallel...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        cutout_results = list(pool.map(lambda sp: generate_one_cutout(sp, api_key), GARMENT_SPECS))

    print("2/2 Building 3D sculpted PBR .glb assets on M5 MPS...", flush=True)
    pipe = service.get_warm_hy3d_pipeline()
    for gid, src_png, fname, _ in cutout_results:
        gdir = OUT_ROOT / gid
        meta = generate_3d_garment_glb(
            src_image_path=src_png,
            work_dir=gdir,
            hy3d_pipe=pipe,
            api_key=api_key,
            filename_hint=fname,
            atlas_w=2048,
            atlas_h=1024,
            octree_res=208,
        )
        # Remove intermediate raw_hy3d_garment.glb & source duplicate from public/ so web/public stays lean!
        raw_c = gdir / "raw_hy3d_garment.glb"
        if raw_c.is_file():
            raw_c.unlink()
        if src_png.is_file() and (gdir / "cutout.png").is_file() and src_png.name != "cutout.png":
            src_png.unlink()
        print(f"[3D ready] {gid} ({meta['category']}, {meta['color']}) in {meta['timings']['totalSeconds']:.2f}s", flush=True)

    # Also copy our 4K pre-built DevDay hoodie into demo-garments/g-hoodie in case needed!
    print(f"ALL 8 PHOTOREALISTIC 3D DEMO GARMENTS BUILT IN {time.perf_counter() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
