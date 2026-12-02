/**
 * The presentation slides shown right before the Section 09 header.
 * Edit the text here; drop each meme into `public/memes/` with the matching file name.
 * A slide whose image is missing shows a placeholder naming the file it expects.
 */
export interface SegueSlide {
  /** Optional small label above the line. */
  kicker?: string;
  /** The big line you say out loud. */
  line: string;
  /** Optional smaller follow-up under the line. */
  sub?: string;
  /** File name inside public/memes/ (jpg, png, gif or webp). */
  image?: string;
  /** Alt text for the meme, read by screen readers. */
  alt?: string;
}

export const SEGUE_SLIDES: readonly SegueSlide[] = [
  {
    line: "But wait…",
    image: "meme-1.jpg",
    alt: "Meme",
  },
  {
    line: "Are more layers always better?",
    sub: "If every layer bends space a little more, why not just keep piling them on?",
    image: "meme-3.jpg",
    alt: "Meme",
  },
  {
    line: "And what happens on a real-life dataset?",
    image: "meme-2.jpg",
    alt: "Meme",
  },
];
