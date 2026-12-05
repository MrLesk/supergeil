# Fitting mirror backdrop check

The signed-out demo wore the charcoal merino crew and ecru wide trousers for all three captures. The desktop comparison pairs each approved 1672 × 941 mockup on the left with its browser screenshot on the right. Each pair is scaled to the same 1280 × 720 frame. The browser captured one image pixel per CSS pixel. [Approved mockups](design/mockups/backdrops/README.md) · [Desktop comparison](design/mockups/backdrops/verification/desktop.webp)

## Desktop

- Street keeps the diagonal railing shadow on the left. Club carries a single beam from the upper right to the graphite floor. Gala keeps the satin folds at the right edge. The floor is visible beneath the mannequin in each set.
- The logo, avatar, wardrobe and theme controls line up with the mockups. A full-size check of the 760 × 208 region around the wardrobe confirms the tab labels, garment names, Plus Jakarta Sans type and selected rings stay legible. The current app also shows the outfit feedback button added after the mockups.
- The backdrops contain only the set. The live renderer draws the mannequin and its contact shadow. The three WebP images total 96,032 bytes.

## Phone and short screens

At 390 × 844, the first Club crop lost much of the beam and Gala’s fabric reached behind the legs. Moving the horizontal focus to 84% for Club and 79% for Gala keeps the beam visible above the shoulder and the drape to the right of the outfit. Street uses 12% to retain the railing. The final phone captures show all three settings. At 844 × 390 the wardrobe sits on the right and the background covers the full screen. [Phone comparison](design/mockups/backdrops/verification/phone.webp)

## Interaction checks

- Switched among all three styles, selected Gala with the keyboard and verified the demo restored Gala after a reload.
- Checked the actual setup component with a local test profile. Its cards displayed all three photographs and selecting Gala returned the `gala` choice.
- The final browser check reported no console errors. The production web build bundled all three images.

final result: passed
