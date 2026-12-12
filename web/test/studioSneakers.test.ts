import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { Vector3, type SkinnedMesh } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { createStudioSneakers } from '../src/avatar/studioSneakers.ts';
import { measureSoles } from '../src/avatar/standingFeet.ts';

for (const gender of ['male', 'female'] as const) {
  test(gender + ' sneakers sit on the floor, conceal the toes and follow each foot independently', async () => {
    const file = new URL('../public/mannequins/' + gender + '_realistic.glb', import.meta.url);
    const rig = (await new GLTFLoader().parseAsync(new Uint8Array(await readFile(file)).buffer, '')).scene;
    const body = rig.getObjectByName('MannequinBody') as SkinnedMesh;
    const shoes = createStudioSneakers(body, gender);
    rig.add(shoes);
    rig.updateMatrixWorld(true);
    const soles = measureSoles([shoes]);
    assert.ok(Math.abs(soles.slope) < 0.00001);
    assert.ok(Math.abs(soles.centerY) < 0.00001);

    const skin = body.geometry.getAttribute('position');
    const faces = body.geometry.index!.array;
    for (let i = 0; i < faces.length; i += 3) {
      assert.ok(Math.max(skin.getY(faces[i]), skin.getY(faces[i+1]), skin.getY(faces[i+2])) > 0.08);
    }

    const count = shoes.geometry.getAttribute('position').count;
    const rest = Array.from({ length: count }, (_, i) => shoes.getVertexPosition(i, new Vector3()));
    const left = rig.getObjectByName('FootL')!;
    const pivot = left.getWorldPosition(new Vector3());
    left.rotateZ(0.6);
    rig.updateMatrixWorld(true);
    let moved = 0;
    for (const [i, start] of rest.entries()) {
      const current = shoes.getVertexPosition(i, new Vector3());
      if (start.x < 0) {
        assert.ok(current.distanceTo(start) < 0.000001);
      } else {
        assert.ok(Math.abs(current.distanceTo(pivot) - start.distanceTo(pivot)) < 0.000001);
        if (current.distanceTo(start) > 0.001) moved++;
      }
    }
    assert.ok(moved > count * 0.45);
    let disposed = false;
    shoes.material.addEventListener('dispose', () => { disposed = true; });
    shoes.geometry.dispose();
    assert.equal(disposed, true);
  });
}
