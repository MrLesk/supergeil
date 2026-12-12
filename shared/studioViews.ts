// The six cutouts exported by the Supergeil 1 studio. File picker order varies
// across browsers, so each camera is selected by its exact file name.
const filenames = {
  front: 'selfie_front_normalized.png',
  left: 'selfie_left_normalized.png',
  right: 'selfie_right_normalized.png',
  profile_left: 'selfie_profile_left_90.png',
  profile_right: 'selfie_profile_right_90.png',
  back: 'selfie_back_normalized.png',
};

export type StudioRole = keyof typeof filenames;

export function matchStudioViews(files: File[]): Record<StudioRole, File> | null {
  const roles = Object.keys(filenames) as StudioRole[];
  if (files.length !== roles.length) return null;
  const matched = {} as Record<StudioRole, File>;
  for (const role of roles) {
    const file = files.find(item => item.name === filenames[role]);
    if (!file?.size || (file.type && file.type !== 'image/png')) return null;
    matched[role] = file;
  }
  return matched;
}
