// Public settings of the website.
// vite.config.ts fills in these two values from the .env file in the repo root when the dev server starts.
// They are safe to show in the browser. Secrets never belong in this file.
declare const __AUTH0_DOMAIN__: string;
declare const __AUTH0_CLIENT_ID__: string;

export const AUTH0_DOMAIN = __AUTH0_DOMAIN__;
export const AUTH0_CLIENT_ID = __AUTH0_CLIENT_ID__;
