/*
Root route for the VoiceRT product landing page. Renders the client shell
that holds the static sections and interactive feature reel.
*/

import type { JSX } from "react";
import VoiceRtPage from "@/components/VoiceRtPage";

/** Render the VoiceRT landing page at "/". */
export default function HomePage(): JSX.Element {
  return <VoiceRtPage />;
}
