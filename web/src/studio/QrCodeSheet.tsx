import { QRCodeSVG } from 'qrcode.react';
import { Button } from '../components/core/Button';
import { Sheet } from '../components/overlay/Sheet';
import { PUBLIC_SITE_URL } from '../config';

// The address as a person would type it: without "https://" at the start.
const TYPED_ADDRESS = PUBLIC_SITE_URL.replace(/^https?:\/\//, '');

interface QrCodeSheetProps {
  onClose: () => void;
}

/**
 * Popup with a big QR code of the website's public address. Somebody who sees the mirror on this screen can scan
 * the code and open the website on their own phone. The QR code button in the corner of the mirror opens it (Studio.tsx).
 *
 * The qrcode.react library draws the code from the text of PUBLIC_SITE_URL every time the popup opens. So there is
 * no picture file of the code, and a new address needs no new picture.
 */
export function QrCodeSheet({ onClose }: QrCodeSheetProps) {
  return (
    <Sheet
      // The text says what the visitor gets after the scan. It does not explain how to scan: people know that.
      title="Try it on your phone"
      description="The Supergeil fitting mirror opens in your browser. Build your avatar and try on clothes."
      onClose={onClose}
      footer={<Button size="lg" block onClick={onClose}>Done</Button>}
    >
      <div className="kit-qr">
        {/* Keep the library's colours, black on white, although the popup is black: many phones do not read a
            light code on a dark background.
            level "M": the phone can still read the code when about 15% of it is hidden or blurred.
            marginSize 4: the white border that the QR standard asks for, 4 of the code's small squares wide.
            The size comes from product.css (.kit-qr__code). */}
        <QRCodeSVG className="kit-qr__code" value={PUBLIC_SITE_URL} level="M" marginSize={4} title={'QR code for ' + TYPED_ADDRESS} />
        {/* For people who cannot scan the code. */}
        <p className="kit-qr__address">{TYPED_ADDRESS}</p>
      </div>
    </Sheet>
  );
}
