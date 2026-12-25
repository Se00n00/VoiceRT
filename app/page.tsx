/*
Root route for the Lumo product landing page. Renders the client shell
that holds the static sections and interactive feature reel.
*/

import type { JSX } from "react";
import LumoPage from "@/components/LumoPage";

/** Render the Lumo landing page at "/". */
export default function HomePage(): JSX.Element {
  return <LumoPage />;
}
