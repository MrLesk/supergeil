import type { Garment, Outfit } from '../types';

// The wardrobe every studio starts with. There are no real garment photos yet, so each garment only has a fabric
// colour: the rail shows it as a hatched chip and the placeholder mannequin wears it. Add `src` when cutouts exist.
export const DEMO_WARDROBE: Garment[] = [
  { id: 'g-coat', name: 'Camel wool coat', category: 'outerwear', color: '#B08D62', length: 'long', status: 'ready' },
  { id: 'g-knit', name: 'Charcoal merino crew', category: 'tops', color: '#3B3936', sleeve: 'long', status: 'ready' },
  { id: 'g-trouser', name: 'Ecru wide trouser', category: 'bottoms', color: '#D9CFBD', cut: 'trouser', status: 'ready' },
  { id: 'g-tank', name: 'Ivory rib tank', category: 'tops', color: '#E8E0D2', sleeve: 'none', status: 'ready' },
  { id: 'g-denim', name: 'Washed indigo denim', category: 'bottoms', color: '#4E5F78', cut: 'trouser', status: 'ready' },
  { id: 'g-blazer', name: 'Black tailored blazer', category: 'outerwear', color: '#262422', length: 'short', status: 'ready' },
  { id: 'g-shirt', name: 'Sky oxford shirt', category: 'tops', color: '#AEBFCF', sleeve: 'long', status: 'ready' },
  { id: 'g-skirt', name: 'Graphite pleated skirt', category: 'bottoms', color: '#4A4744', cut: 'skirt', status: 'ready' },
];

/** What the avatar wears when the studio opens. The ids must exist in DEMO_WARDROBE. */
export const DEMO_OUTFIT: Outfit = { tops: 'g-knit', outerwear: null, bottoms: 'g-trouser' };
