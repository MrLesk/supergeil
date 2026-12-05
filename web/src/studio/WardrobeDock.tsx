import { useLayoutEffect, useRef } from 'react';
import { Button } from '../components/core/Button';
import { Icon } from '../components/core/Icon';
import { IconButton } from '../components/core/IconButton';
import { Dock } from '../components/wardrobe/Dock';
import { FilterTabs } from '../components/wardrobe/FilterTabs';
import { GarmentRail } from '../components/wardrobe/GarmentRail';
import { GarmentTile } from '../components/wardrobe/GarmentTile';
import type { Filter, Garment, Layout, Outfit } from '../types';

const FILTERS: { value: Filter; label: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'tops', label: 'Tops' },
  { value: 'outerwear', label: 'Outerwear' },
  { value: 'bottoms', label: 'Bottoms' },
];

interface WardrobeDockProps {
  layout: Layout;
  garments: Garment[];
  outfit: Outfit;
  filter: Filter;
  onFilter: (filter: Filter) => void;
  onToggle: (garment: Garment) => void;
  onRemove: (garment: Garment) => void;
  onAddFiles: (files: File[]) => void;
  /** Live movement is on. */
  live: boolean;
  onToggleLive: () => void;
}

/**
 * The wardrobe. Along the lower edge it shows the "Add clothes" button, the garment rail, the filters above and the
 * "Live movement" button beneath. In the side layout it is a narrow column: no filters, and Live movement is an icon.
 */
export function WardrobeDock({ layout, garments, outfit, filter, onFilter, onToggle, onRemove, onAddFiles, live, onToggleLive }: WardrobeDockProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const side = layout === 'side';
  const orientation = side ? 'vertical' : 'horizontal';
  // The side layout has no filter buttons, so it always shows everything.
  const shown = filter === 'all' || side ? garments : garments.filter(garment => garment.category === filter);

  // New uploads are added at the start of the rail. On its own the browser keeps the old tiles in view when that
  // happens (scroll snapping holds on to the tile it was at), so the new ones would be hidden. Whenever the first
  // tile changes, go back to the start. This also covers a change of filter.
  const railRef = useRef<HTMLDivElement>(null);
  const firstShownId = shown[0]?.id;
  useLayoutEffect(() => {
    railRef.current?.scrollTo({ left: 0, top: 0 });
  }, [firstShownId]);

  return (
    <div className="kit-wardrobe">
      <Dock
        orientation={orientation}
        // Filters only help when there is more than one garment to choose from.
        header={!side && garments.length > 1 ? <FilterTabs options={FILTERS} value={filter} onChange={onFilter} /> : null}
        footer={side ? <IconButton icon="video" label="Live movement" size="sm" variant={live ? 'solid' : 'ghost'} aria-pressed={live} onClick={onToggleLive} /> : null}
      >
        <button type="button" className="kit-add" aria-label="Add clothes" onClick={() => fileInputRef.current?.click()}>
          <span className="kit-add__ring"><Icon name="plus" size={18} /></span>
          {side ? null : <span>Add clothes</span>}
        </button>
        {/* Resetting the value lets the user pick the same files again. */}
        <input
          ref={fileInputRef} type="file" accept="image/*" multiple hidden
          onChange={event => { onAddFiles(Array.from(event.target.files ?? [])); event.target.value = ''; }}
        />
        <span className="sg-dock__divider" />
        <GarmentRail ref={railRef} orientation={orientation} emptyLabel={garments.length ? 'Nothing in this one yet' : 'Nothing here yet. Add some clothes.'}>
          {shown.map(garment => (
            <GarmentTile
              key={garment.id} garment={garment} equipped={outfit[garment.category] === garment.id}
              onToggle={() => onToggle(garment)} onRemove={() => onRemove(garment)}
            />
          ))}
        </GarmentRail>
      </Dock>
      {side ? null : <Button variant="quiet" size="sm" icon="video" aria-pressed={live} onClick={onToggleLive}>Live movement</Button>}
    </div>
  );
}
