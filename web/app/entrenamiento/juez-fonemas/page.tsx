import type { Metadata } from "next";
import { StepPage } from "@/components/StepPage";

export const metadata: Metadata = { title: "TinyEars · fonemas" };

export default function Page() {
  return <StepPage stepId="train_ears_phonemes" />;
}
