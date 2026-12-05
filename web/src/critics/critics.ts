import type { Garment } from '../types';

const describe = (garment: Garment) => garment.description ?? garment.name;

function brightness(colour?: string) {
  if (!colour || !/^#[\da-f]{6}$/i.test(colour)) return undefined;
  const red = parseInt(colour.slice(1, 3), 16);
  const green = parseInt(colour.slice(3, 5), 16);
  const blue = parseInt(colour.slice(5, 7), 16);
  return (0.2126 * red + 0.7152 * green + 0.0722 * blue) / 255;
}

function toneContrast(first?: Garment, second?: Garment) {
  const left = brightness(first?.color);
  const right = brightness(second?.color);
  if (left === undefined || right === undefined) return 'unknown';
  const difference = Math.abs(left - right);
  if (difference > 0.35) return 'strong';
  if (difference < 0.18) return 'close';
  return 'soft';
}

/** Local, written styling notes based on the garment details the mirror has. */
export function getCritiques(outfit: readonly Garment[]) {
  const top = outfit.find(garment => garment.category === 'tops');
  const bottom = outfit.find(garment => garment.category === 'bottoms');
  const layer = outfit.find(garment => garment.category === 'outerwear');
  const mainPiece = layer ?? top ?? bottom;
  const companion = layer ? bottom ?? top : top ? bottom : undefined;
  const pairing = mainPiece && companion && `the ${describe(mainPiece)} with the ${describe(companion)}`;
  const contrast = toneContrast(mainPiece, companion);

  const editorialAdvice = {
    strong: 'That light-dark contrast is enough. Repeat the darker tone in the shoes.',
    close: 'The tones sit close together. Add texture in the shoes to give the look depth.',
    soft: 'The contrast is quiet. Carry one of those shades into the shoes.',
    unknown: 'Pick up one of those tones in the shoes and keep the rest quiet.',
  }[contrast];

  const fittingAdvice = bottom?.cut === 'skirt'
    ? 'Try a slight tuck to show where the skirt starts. Then sit down and see how it feels.'
    : 'Try a loose tuck and walk a few steps. Check how the waist and hem move together.';

  // The order matches the portrait sheet, left to right and top to bottom.
  return [
    {
      name: 'Cruella de Vil',
      lens: 'Drama and contrast',
      note: pairing
        ? `Darling, ${pairing} ${contrast === 'strong' ? 'already has a little bite. Keep the contrast and add' : 'could make more of an entrance. Give it'} one wicked hit of red.`
        : mainPiece && `The ${describe(mainPiece)} will do for the opening act, darling. Bring in one piece with a shape sharp enough to stop conversation.`,
    },
    {
      name: 'Anna Wintour',
      lens: 'The editorial edit',
      note: pairing
        ? `Keep ${pairing}. ${editorialAdvice}`
        : mainPiece && `One clear idea. Build around the ${describe(mainPiece)} and pick up one of its tones in your shoes.`,
    },
    {
      name: 'Karl Lagerfeld',
      lens: 'Precision and tailoring',
      note: layer
        ? `The ${describe(layer)} sets the outline. ${layer.length === 'long' ? 'Keep the line underneath narrow so the coat can carry the volume.' : 'Keep the shoulder clean and give it a crisp collar in a contrasting shade.'}`
        : top
          ? `Frame the ${describe(top)} with a structured jacket. ${top.sleeve === 'none' ? 'Give the open neckline one clean edge.' : 'Check the shoulder seam and let a sliver of cuff show.'}`
          : bottom && `Start with the ${describe(bottom)}. Put a structured black jacket above it and finish with one crisp white detail. Keep that outline precise.`,
    },
    {
      name: 'Tim Gunn',
      lens: 'Proportion and movement',
      note: top && bottom
        ? `Let’s check how the ${describe(top)} sits against the ${describe(bottom)}. ${fittingAdvice}`
        : layer
          ? `Check where the ${describe(layer)} ends relative to your hips. Try two hem lengths underneath and see which gives you room to move.`
          : mainPiece && `Start with the ${describe(mainPiece)} and add one piece to balance its volume. Check the proportions from the side as well as straight on.`,
    },
    {
      name: 'Law Roach',
      lens: 'Red-carpet storytelling',
      note: layer && top
        ? `Picture the photographers at the door. The ${describe(layer)} is your first shot. When it comes off, the ${describe(top)} gets its moment. Give it a detail the camera can pick up.`
        : mainPiece && `Picture your entrance in the ${describe(mainPiece)}. Let the camera find ${contrast === 'strong' ? 'the contrast you already have, then echo it in one strong accessory' : 'one detail it can remember, like a sculptural shoe'}.`,
    },
    {
      name: 'Iris Apfel',
      lens: 'Colour and collecting',
      note: mainPiece && `Now for the fun part. With the ${describe(mainPiece)}, try ${layer ? 'a flea-market brooch pinned high on the collar' : 'your biggest vintage necklace'}. ${contrast === 'strong' ? 'Pick up a colour that is already in the outfit.' : 'Bring in a colour you haven’t used yet and repeat it in a stack of bangles.'}`,
    },
  ];
}
