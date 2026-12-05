import type { Garment, Outfit } from '../types';

// The wardrobe every studio starts with. There are no real garment photos yet, so each garment only has a fabric
// colour: the rail shows it as a hatched chip and the placeholder mannequin wears it. Add `src` when cutouts exist.
//
// `description` says in plain words what the garment is. Voice control needs it: people ask for "the blue jeans",
// not for "Washed indigo denim". Write the colour and the type the way a person would say them.
//
// `tags` are for the wardrobe filter and for voice control. TypeScript only accepts words from
// shared/garmentVocabulary.ts. Uploaded clothes get their tags from the server (services/garmentLabels.ts).
export const DEMO_WARDROBE: Garment[] = [
  { id: 'g-coat', name: 'Camel wool coat', description: 'long light-brown wool coat', tags: ['brown', 'coat', 'plain', 'formal'], category: 'outerwear', color: '#B08D62', length: 'long', status: 'ready' },
  { id: 'g-knit', name: 'Charcoal merino crew', description: 'dark grey long-sleeve sweater', tags: ['grey', 'sweater', 'plain', 'knit', 'casual'], category: 'tops', color: '#3B3936', sleeve: 'long', status: 'ready' },
  { id: 'g-trouser', name: 'Ecru wide trouser', description: 'cream-white wide trousers', tags: ['white', 'trousers', 'plain', 'casual'], category: 'bottoms', color: '#D9CFBD', cut: 'trouser', status: 'ready' },
  { id: 'g-tank', name: 'Ivory rib tank', description: 'white sleeveless tank top', tags: ['white', 'tank top', 'plain', 'casual'], category: 'tops', color: '#E8E0D2', sleeve: 'none', status: 'ready' },
  { id: 'g-denim', name: 'Washed indigo denim', description: 'blue jeans', tags: ['blue', 'jeans', 'plain', 'denim', 'casual'], category: 'bottoms', color: '#4E5F78', cut: 'trouser', status: 'ready' },
  { id: 'g-blazer', name: 'Black tailored blazer', description: 'black blazer jacket', tags: ['black', 'blazer', 'plain', 'formal'], category: 'outerwear', color: '#262422', length: 'short', status: 'ready' },
  { id: 'g-shirt', name: 'Sky oxford shirt', description: 'light blue long-sleeve shirt', tags: ['blue', 'shirt', 'plain', 'formal'], category: 'tops', color: '#AEBFCF', sleeve: 'long', status: 'ready' },
  { id: 'g-skirt', name: 'Graphite pleated skirt', description: 'dark grey pleated skirt', tags: ['grey', 'skirt', 'plain', 'formal'], category: 'bottoms', color: '#4A4744', cut: 'skirt', status: 'ready' },
];

/** What the avatar wears when the studio opens. The ids must exist in DEMO_WARDROBE. */
export const DEMO_OUTFIT: Outfit = { tops: 'g-knit', outerwear: null, bottoms: 'g-trouser' };
