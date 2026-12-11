# Supergeil localhost demo

> This is the original project plan. See the [2.0 guide](../README.md) for the current implementation and setup.

Build the mirror around one full-body 3D avatar per user. Prepare the mannequin, head materials, eyes, hair options, and clothing shapes in Blender. During setup, generate the user's face once, attach it to the sized mannequin, and save the avatar. Reuse it for each clothing upload and when the user returns.

The first milestone on the 32 GB M5 Mac is to upload a real clothing photo and see the item on the saved avatar. For the one-time head generation, prioritize likeness and use a high-quality MetaHuman render as the visual reference. Epic's own identity workflow starts from a mesh or footage and uses Unreal plugins and a backend service. [Epic’s identity workflow](https://dev.epicgames.com/documentation/metahuman/mesh-to-metahuman?application_version=5.8) · [Epic’s hardware guidance](https://dev.epicgames.com/documentation/metahuman/metahuman-hardware-requirements-in-unreal-engine)

## What runs where

```mermaid
flowchart LR
    Browser["React and Three.js mirror"] --> API["Local Node.js service"]
    API -->|Guidance and wardrobe requests| Pi["Pi with Sol Ultrafast"]
    API -->|New photos| Queue["SQLite job queue"]
    Queue --> Editor["Local image normalizer"]
    Editor -->|Face views| Head["Fit head and size mannequin"]
    Editor -->|Clothing photo| Clothes["Prepare wearable item"]
    Head -->|Save avatar once| Assets["Account asset storage"]
    Clothes --> Assets
    Assets -->|Meshes and textures via local API| Browser
```

| Component | Responsibility |
| --- | --- |
| React and Three.js in the browser | Keep one mirror on screen. Show account creation, three photo slots and body inputs in a side panel. After generation, the panel becomes the wardrobe. Keep rotation, face zoom, and a return-to-front control available. Show progress from the worker and identify the specific photo if a retake is needed. |
| Local Node.js service | Listen on `127.0.0.1` and serve the page and its assets from the same address. Registration and sign-in happen at Auth0. The service checks the Auth0 ID token on every request (see [`server/`](../server/README.md)). Store accounts, job state, and outfit choices in SQLite. Keep photos and assets in account-specific folders outside the repository. Stream job progress to the page. |
| Pi with Sol Ultrafast | Embed Pi in the Node service. Give it named actions to read capture feedback, look up a wardrobe item, and apply an outfit. Use Sol for retake guidance and interpreting requests. Buttons call the same application functions directly. A clothing switch needs no model round trip. |
| Local Python worker | Run the one-time head fitting during avatar setup and store the result with the user's account. Each garment job uses the saved avatar's body inputs. Keep one heavy image job active at a time. Cache prepared garments by account, source photo hashes, and pipeline version. Include body inputs and template versions when caching a fitted outfit. |
| Browser asset format | Load the rigged meshes as GLB, the binary form of glTF. A rig is the skeleton that moves the mesh. Keep the mannequin and common garment shapes in browser memory. Load the person’s face texture and each garment’s appearance separately. [Three.js GLB loader](https://threejs.org/docs/pages/GLTFLoader.html) · [Three.js skinned meshes](https://threejs.org/docs/pages/SkinnedMesh.html) |

Pi 1.7.0 is installed on the demo Mac. Its local model list showed no Sol entry on 5 December 2026. The first integration check is a small text request through Pi using the actual provider’s model ID and Ultrafast tier or deployment. Record which route served it. If Sol is hosted, that text request needs network access. The proposed design keeps selfies, clothing photos, and 3D processing on the Mac. [Pi SDK](https://docs.pi.dev/latest/sdk) · [Pi model selection](https://docs.pi.dev/latest/models)

## From three selfies to a face

1. **Capture three real views.** Ask for a front view and a turn to each side, with a neutral expression and even light. Check blur, face visibility, and whether the views cover different angles. Keep each original at full resolution.
2. **Create the face reference sheet.** The final normalization prompt takes one or more reference photos and requests one horizontal image with a transparent background. From left to right, the head turns 45 degrees toward the viewer's left, faces forward, and turns 45 degrees toward the viewer's right. All three views share the same scale, eye level, and lighting. [Final face normalization prompt](../prompts/face-normalization.txt)
3. **Use the original views for fitting.** The sheet contains generated camera angles. Estimate the 3D shape from landmarks in the original photos and use their full-resolution skin detail for texturing. The local lighting tool can supply a texture aligned to each source photo. [Head pipeline scripts](head-scripts.md)
4. **Fit a shared head shape.** Detect visible facial landmarks with MediaPipe. Map them to a FLAME 2023 Open head template, an adjustable 3D model learned from scans. Estimate a camera pose for each photo, then use a bounded OpenCV/SciPy fit to minimize the distance between observed landmarks and the projected 3D head in all three views. Weight the jaw, nose profile, and visible outlines. Ignore points hidden from a camera. Precompute how this fitted surface moves a higher-detail render mesh. [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) · [FLAME model and Open edition](https://flame.is.tue.mpg.de/) · [Example of camera, shape, and texture fitting](https://patrikhuber.github.io/eos/)
5. **Build the face seen in the mirror.** Project the clearest visible skin from each photo into a shared 2D texture map. Match exposure and remove broad shadows before lighting the face in the browser. Preserve the person’s skin color and markings. Add a pore detail map, skin shading that approximates light scattering beneath the surface, and separate iris and glossy cornea surfaces so the eyes react to light. Use prepared lashes and hair. Join head and body at a matching ring of points around the neck and blend the skin color and shading across it. Compare 2K and 4K face textures at the face-zoom distance.

## From a clothing photo to a wearable item

Use an unclothed, smooth mannequin prepared with MakeHuman’s MPFB tools in Blender. Scale it to the supplied height. Use gender and weight to pick an initial body shape and interpolate between authored shapes. This gives a repeatable visual estimate. Accurate sizing would also need body and garment measurements. Prepare the body and garments with the same skeleton and matching shape adjustments. [MPFB body and clothing helpers](https://static.makehumancommunity.org/mpfb/docs/assets/concept_basemesh_and_helpers.html)

Start with **short-sleeved T-shirts and straight-leg trousers** so the first demo supports a complete outfit. For each cut, prepare a 3D garment, its texture layout, and its drape across supported body shapes. At upload time, normalize a photo of the item laid flat, isolate the garment, and locate points such as the collar, cuffs, waistband, and hems. Use their proportions to select a prepared width and length. Warp the visible fabric onto the template using these points. Preserve the direction of text and asymmetric prints. If the cut is unclear, let the user select the category or retake the photo. Offer a back photo for rear details. With only a front photo, use a plain back in the garment’s color and mark it as estimated in the wardrobe. [Published garment template and texture-transfer method](https://openaccess.thecvf.com/content/WACV2022/papers/Majithia_Robust_3D_Garment_Digitization_From_Monocular_2D_Images_for_3D_WACV_2022_paper.pdf)

When the user selects an item, apply its saved texture and garment mesh to the current body. Hide covered body surfaces where needed to prevent skin showing through cloth. Keep top and bottom as separate slots. FASHN VTON v1.5 could provide an optional photographic still. Its reference pipeline returns an image and documents CUDA and CPU execution. The rotating mirror needs a 3D garment attached to the skeleton. [FASHN VTON v1.5](https://github.com/fashn-AI/fashn-vton-1.5) · [Reference pipeline](https://github.com/fashn-AI/fashn-vton-1.5/blob/main/src/fashn_vton/pipeline.py)

## Implementation order

| Step | Build and test | A working result |
| --- | --- | --- |
| 1. Get one try-on working | Save the textured head returned by the existing local `/api/head` endpoint, attach it to a mannequin, and display it in Three.js. Normalize a real T-shirt photo and apply it to a garment on that mannequin. | A tester can put on the shirt, rotate the avatar, and take it off. A second upload and a page reload reuse the saved head. |
| 2. Complete the one-page demo | Connect account creation, body sizing, saved outfits, T-shirts and trousers, progress, and retries. Integrate Pi for guidance. | A new user can register, make an avatar once, dress it, and return to the same avatar and wardrobe. |
| 3. Review quality and measure try-on | Test both garment types on different body sizes. Check seams, prints, and the neck join. Time new garment uploads on the M5 with the browser open. | Record the actual clothing times and visual issues. Use these results to choose what to improve first. |

## Timing a new garment

Once try-on works, **under 60 seconds is the ideal time for a new clothing photo to appear as a worn item**. Start when the user submits the garment photo with their saved avatar already open. Stop at the first mirror frame showing that item on the avatar. A successful try-on that takes longer still meets the first milestone.

Record how much of that wait goes to upload and queueing, clothing photo normalization, garment preparation and fitting, and loading and drawing the result. Try new garments with the worker freshly started and again with its models loaded. Measure switching to a previously prepared item separately, since it can reuse the saved mesh and texture. Optimize the slowest clothing stage, then repeat with the same photos and check that prints and fit still look right.

## Reviewing the face

Keep a fourth photo out of generation and compare it with the saved head at the same angle. Judge likeness against that photo and realism against a MetaHuman reference at matching crop and lighting, both at mirror distance and at face zoom. For a later quality review, use 10 consenting participants with varied skin tones, hairstyles, and face shapes. Aim for reviewers to match at least 9 of 10 avatars to the correct photo in a shuffled set and to score realism within half a point of the reference on a five-point scale. If likeness fails at specific angles, test a short guided head-turn capture.

## After the MVP

Live movement already runs MediaPipe Pose Landmarker on webcam frames in the browser and moves the placeholder mannequin (`web/src/pose/`). It covers the upper body, the head (turn, nod and tilt), and both arms and legs with their elbows and knees. For the real avatar, smooth the joint positions and map them to the shared skeleton, so the dressed avatar can follow the person. Move the tracking into a browser worker if it slows the page. The six stylists, their voices and music, and voice control can use the same wardrobe actions through Pi. [MediaPipe Pose Landmarker for the web](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js)
