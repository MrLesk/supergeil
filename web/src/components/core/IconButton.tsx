import type { ButtonHTMLAttributes } from 'react';
import { Icon, type IconName } from './Icon';

interface IconButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  icon: IconName;
  /** Required: the tooltip and the name screen readers announce. */
  label: string;
  /** outline: ring in the surface ink. chrome: black disc for any paper. ghost: no fill. solid: the surface ink colour. */
  variant?: 'outline' | 'chrome' | 'ghost' | 'solid';
  /** Diameter: xs 24px, sm 34px, md 44px. */
  size?: 'xs' | 'sm' | 'md';
}

const ICON_SIZE = { xs: 12, sm: 14, md: 16 };

/** Round button that shows only an icon. */
export function IconButton({ icon, label, variant = 'outline', size = 'md', className = '', ...rest }: IconButtonProps) {
  const classes = ['sg-iconbtn', 'sg-iconbtn--' + variant, size !== 'md' && 'sg-iconbtn--' + size, className].filter(Boolean).join(' ');
  return (
    <button type="button" className={classes} aria-label={label} title={label} {...rest}>
      <Icon name={icon} size={ICON_SIZE[size]} />
    </button>
  );
}
