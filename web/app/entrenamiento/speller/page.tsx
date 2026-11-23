import type { Metadata } from "next";
import { StepPage } from "@/components/StepPage";

export const metadata: Metadata = { title: "TinySpeller · G2P" };

export default function Page() {
  return <StepPage stepId="train_speller" />;
}
