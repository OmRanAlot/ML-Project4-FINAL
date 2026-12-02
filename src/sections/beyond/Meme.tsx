/**
 * A meme image from public/memes/. While the file is missing it shows a dashed placeholder
 * naming the file it expects, so slots can be laid out before the images exist.
 */
import { useState } from "react";

const MEME_DIR = `${import.meta.env.BASE_URL}memes/`;

interface MemeProps {
  image: string;
  alt?: string;
  className?: string;
}

export function Meme({ image, alt, className = "" }: MemeProps) {
  const [isMissing, setIsMissing] = useState(false);
  if (isMissing) {
    return (
      <div className={`segue__placeholder ${className}`} role="img" aria-label={alt ?? "Meme placeholder"}>
        <span>meme goes here</span>
        <code>public/memes/{image}</code>
      </div>
    );
  }
  return (
    <img
      className={`segue__img ${className}`}
      src={`${MEME_DIR}${image}`}
      alt={alt ?? ""}
      onError={() => setIsMissing(true)}
    />
  );
}
