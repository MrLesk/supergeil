// Files on our server that an <img> tag or a 3D loader cannot fetch by itself, for example the photos of uploaded clothes.

/**
 * Downloads a file from our server and returns a local blob: URL for it. The server wants the sign-in header,
 * which an <img> tag or the three.js loader cannot send. A blob: URL needs no header.
 *
 * Pass null as idToken for a file that needs no sign-in.
 * The browser keeps the file in memory until URL.revokeObjectURL is called with the blob: URL.
 */
export async function fetchAsBlobUrl(url: string, idToken: string | null): Promise<string> {
  const response = await fetch(url, { headers: idToken ? { Authorization: 'Bearer ' + idToken } : {} });
  if (!response.ok) throw new Error(`Failed to download ${url} (${response.status})`);
  return URL.createObjectURL(await response.blob());
}
