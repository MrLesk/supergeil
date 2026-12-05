# Supergeil localhost demo

Build the mirror around one full-body 3D avatar that can turn, zoom, and change clothes. Prepare the mannequin, head materials, eyes, hair options, and clothing shapes in Blender before the demo. When someone uploads photos, the Mac only needs to fit the head, transfer the visible detail, size the body, and dress it. Each clothing change reuses the same face and body.

The target machine reports an Apple M5 and 32 GB of unified memory, shared by the CPU and GPU. **MetaHuman-level facial realism in under 60 seconds is an acceptance target.** There is no end-to-end measurement for Supergeil yet. Epic’s own identity workflow starts from a mesh or footage, uses Unreal plugins, and includes a backend service. Its documentation gives no three-selfie runtime for this Mac. Use a high-quality MetaHuman render as the visual reference. [Epic’s identity workflow](https://dev.epicgames.com/documentation/metahuman/mesh-to-metahuman?application_version=5.8) · [Epic’s hardware guidance](https://dev.epicgames.com/documentation/metahuman/metahuman-hardware-requirements-in-unreal-engine)

## What runs where

```mermaid
flowchart LR
    Browser["React and Three.js mirror"] --> API["Local Node.js service"]
    API -->|Guidance and wardrobe requests| Pi["Pi with Sol Ultrafast"]
    API -->|New photos| Queue["SQLite job queue"]
    Queue --> Editor["Local image normalizer"]
    Editor -->|Face views| Head["Fit head and size mannequin"]
    Editor -->|Clothing photo| Clothes["Prepare wearable item"]
    Head --> Assets["Account asset storage"]
    Clothes --> Assets
    Assets -->|Meshes and textures via local API| Browser
```

| Component | Responsibility |
| --- | --- |
| React and Three.js in the browser | Keep one mirror on screen. Show account creation, three photo slots and body inputs in a side panel. After generation, the panel becomes the wardrobe. Keep rotation, face zoom, and a return-to-front control available. Show progress from the worker and identify the specific photo if a retake is needed. |
| Local Node.js service | Listen on `127.0.0.1` and serve the page and its assets from the same address. Handle registration and sign-in with salted password hashes and HTTP-only session cookies. Store accounts, job state, and outfit choices in SQLite. Keep photos and assets in account-specific folders outside the repository. Stream job progress to the page. |
| Pi with Sol Ultrafast | Embed Pi in the Node service. Give it named actions to read capture feedback, look up a wardrobe item, and apply an outfit. Use Sol for retake guidance and interpreting requests. Buttons call the same application functions directly. A clothing switch needs no model round trip. |
| Local Python worker | Run the image editor, head fitting, and garment preparation. Keep one heavy image job active at a time. Cache each face and garment by account, source photo hashes, and pipeline version. Include body inputs and template versions when caching a fitted outfit. |
| Browser asset format | Load the rigged meshes as GLB, the binary form of glTF. A rig is the skeleton that moves the mesh. Keep the mannequin and common garment shapes in browser memory. Load the person’s face texture and each garment’s appearance separately. [Three.js GLB loader](https://threejs.org/docs/pages/GLTFLoader.html) · [Three.js skinned meshes](https://threejs.org/docs/pages/SkinnedMesh.html) |

Pi 1.7.0 is installed on the demo Mac. Its local model list showed no Sol entry on 5 December 2026. The first integration check is a small text request through Pi using the actual provider’s model ID and Ultrafast tier or deployment. Record which route served it. If Sol is hosted, that text request needs network access. The proposed design keeps selfies, clothing photos, and 3D processing on the Mac. [Pi SDK](https://docs.pi.dev/latest/sdk) · [Pi model selection](https://docs.pi.dev/latest/models)

## From three selfies to a face

1. **Capture three real views.** Ask for a front view and a turn to each side, with a neutral expression and even light. Check blur, face visibility, and whether the views cover different angles. Keep each original at full resolution.
2. **Normalize every upload.** Start by testing the four-step FLUX.2 [klein] 4B image editor through MFLUX, which runs on Apple silicon. Give the normalizer a simple output contract consisting of the cleaned image, a subject mask, and the crop and scale that map it back to its original. Use a fixed canvas and preserve the camera viewpoint. If a normalizer is already available, it can supply the same outputs. [FLUX.2 model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) · [MFLUX editing support](https://github.com/mflux-community/mflux/blob/main/src/mflux/models/flux2/README.md)
3. **Protect the evidence for likeness.** Composite the original aligned face pixels back inside the protected mask after editing. Apply the same rule to garment prints, lettering, and logos. This makes exact pixel preservation testable in those regions after the same crop and scale. Even perfect input fidelity leaves the back of the head, hidden surfaces, and depth between views partly unknown. Use original camera coordinates for fitting and original high-resolution detail for the face texture.
4. **Fit a shared head shape.** Detect visible facial landmarks with MediaPipe. Map them to a FLAME 2023 Open head template, an adjustable 3D model learned from scans. Estimate a camera pose for each photo, then use a bounded OpenCV/SciPy fit to minimize the distance between observed landmarks and the projected 3D head in all three views. Weight the jaw, nose profile, and visible outlines. Ignore points hidden from a camera. Precompute how this fitted surface moves a higher-detail render mesh. [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) · [FLAME model and Open edition](https://flame.is.tue.mpg.de/) · [Example of camera, shape, and texture fitting](https://patrikhuber.github.io/eos/)
5. **Build the face seen in the mirror.** Project the clearest visible skin from each photo into a shared 2D texture map. Match exposure and remove broad shadows before lighting the face in the browser. Preserve the person’s skin color and markings. Add a pore detail map, skin shading that approximates light scattering beneath the surface, and separate iris and glossy cornea surfaces so the eyes react to light. Use prepared lashes and hair. Join head and body at a matching ring of points around the neck and blend the skin color and shading across it. Compare 2K and 4K face textures at the face-zoom distance.

## From a clothing photo to a wearable item

Use an unclothed, smooth mannequin prepared with MakeHuman’s MPFB tools in Blender. Scale it to the supplied height. Use gender and weight to pick an initial body shape and interpolate between authored shapes. This gives a repeatable visual estimate. Accurate sizing would also need body and garment measurements. Prepare the body and garments with the same skeleton and matching shape adjustments. [MPFB body and clothing helpers](https://static.makehumancommunity.org/mpfb/docs/assets/concept_basemesh_and_helpers.html)

Start with **short-sleeved T-shirts and straight-leg trousers** so the first demo supports a complete outfit. For each cut, prepare a 3D garment, its texture layout, and its drape across supported body shapes. At upload time, normalize a photo of the item laid flat, isolate the garment, and locate points such as the collar, cuffs, waistband, and hems. Use their proportions to select a prepared width and length. Warp the visible fabric onto the template using these points. Preserve the direction of text and asymmetric prints. If the cut is unclear, let the user select the category or retake the photo. Offer a back photo for rear details. With only a front photo, use a plain back in the garment’s color and mark it as estimated in the wardrobe. [Published garment template and texture-transfer method](https://openaccess.thecvf.com/content/WACV2022/papers/Majithia_Robust_3D_Garment_Digitization_From_Monocular_2D_Images_for_3D_WACV_2022_paper.pdf)

When the user selects an item, apply its saved texture and garment mesh to the current body. Hide covered body surfaces where needed to prevent skin showing through cloth. Keep top and bottom as separate slots. FASHN VTON v1.5 could provide an optional photographic still. Its reference pipeline returns an image and documents CUDA and CPU execution. The rotating mirror needs a 3D garment attached to the skeleton. [FASHN VTON v1.5](https://github.com/fashn-AI/fashn-vton-1.5) · [Reference pipeline](https://github.com/fashn-AI/fashn-vton-1.5/blob/main/src/fashn_vton/pipeline.py)

## The 60-second budget

Start the clock when a user submits three new raw photos. Stop at the first **fully textured, rotatable full-body frame**. Include upload, queueing, image generation, fitting, file loading, and browser rendering. Preinstall shared assets and weights. Report the first run after restarting the service as well as later runs with the models loaded. Every timed avatar uses new photos or has its derived assets cleared.

| Stage | Design allocation |
| --- | ---: |
| Receive, decode, and check all three photos | 3 s |
| Normalize all three and verify protected regions | 22 s |
| Fit the head and the three camera poses | 10 s |
| Build and blend the face texture | 10 s |
| Size the body, attach the head, and write the asset | 4 s |
| Load in the browser and draw the interactive frame | 5 s |
| **Total before reserve** | **54 s** |

These are engineering allocations. The first experiment is whether **all three edits together fit in 22 seconds**. Compare three low-resolution edits with one edit of three views placed side by side in fixed positions. Use the original full-resolution faces for texturing in both cases. Test four-bit weights, keep the worker warm, and target a combined app, browser, and worker footprint below 20 GB. Record peak memory, system memory pressure, and swap growth. If the editor misses its budget, change its resolution or model and rerun the likeness test. If it still misses, report both raw-upload time and time from pre-normalized inputs. Moving work before the timer would change the product promise.

For clothing, use two user-visible targets. Aim for **under 15 seconds from one new front photo to the item appearing on the avatar**, including normalization, and **under 250 milliseconds** to wear an item already loaded in the wardrobe. Measure both with the mirror open and target at least 30 frames per second while rotating the dressed avatar.

## Implementation order and acceptance

| Step | Build and test | Exit condition |
| --- | --- | --- |
| 1. Establish the visual ceiling | A 3D artist prepares one reference head, mannequin, and studio lighting. Render them in Three.js. In parallel, time real normalization on the M5 and verify the Sol route through Pi. | An approved face at mirror distance and face zoom, recorded editing times, and a confirmed model route. |
| 2. Personalize the avatar | Implement three-view fitting, texturing, and the neck join. Keep a fourth photo of each participant out of generation. | Reviewers compare the result to the held-out photo for likeness and to a MetaHuman reference for realism, at matching crop and lighting. |
| 3. Dress the avatar | Implement T-shirt and trouser uploads, caching, slot changes, and removal. Test small and large body presets, text prints, and optional rear photos. | A tester can rotate a complete outfit, read its logo, and swap either item within the wardrobe target. |
| 4. Finish the one-page flow | Connect account creation, saved wardrobe, progress, retakes, and retries. Run timing tests on the actual Mac with the browser open. | A new user can register, create an avatar, dress it, and reload the saved outfit. Publish median, 95th-percentile, and slowest times plus failures for cold and warm runs. |

For the first review, use at least 10 consenting participants with varied skin tones, hairstyles, and face shapes. Run at least 30 uncached avatar jobs, including first runs after a restart. Count timeouts and retakes. For an unqualified under-60 claim, every valid test run must finish below 60 seconds. As proposed visual thresholds, require reviewers to match at least 9 of 10 avatars to the correct held-out photo in a shuffled set, and an average realism score within 0.5 points of the MetaHuman reference on a five-point scale at both viewing distances. If likeness fails at specific angles, test a short guided head-turn capture. If even the artist-made reference looks artificial in the browser, improve the eyes, skin, hair, or lighting before changing the fitting model.

After the MVP, run MediaPipe Pose Landmarker on webcam frames in a browser worker. Smooth its joint positions and map them to the shared skeleton so the dressed avatar can follow the person. The six stylists, their voices and music, and voice control can use the same wardrobe actions through Pi. [MediaPipe Pose Landmarker for the web](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js)
