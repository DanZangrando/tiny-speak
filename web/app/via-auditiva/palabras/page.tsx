import type { Metadata } from "next";
import { StepPage } from "@/components/StepPage";

export const metadata: Metadata = { title: "TinyEars · palabras" };

export default function Page() {
  return <StepPage stepId="train_ears_words" />;
}
