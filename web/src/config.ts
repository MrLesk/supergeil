// Public settings of the website.
// Everything in this file is safe to show in the browser. Secrets never belong here.

// vite.config.ts fills in these two values from the .env file in the repo root when the dev server starts.
declare const __AUTH0_DOMAIN__: string;
declare const __AUTH0_CLIENT_ID__: string;

export const AUTH0_DOMAIN = __AUTH0_DOMAIN__;
export const AUTH0_CLIENT_ID = __AUTH0_CLIENT_ID__;

/**
 * The public address of the website. The QR code popup (studio/QrCodeSheet.tsx) draws its code from this text,
 * so a new address only needs a change here. The popup always shows this address, also when the page itself is
 * open on localhost.
 */
export const PUBLIC_SITE_URL = 'https://supergeil.mrlesk.com';
