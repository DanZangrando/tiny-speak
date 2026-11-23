import type { Metadata } from "next";
import { StepPage } from "@/components/StepPage";

export const metadata: Metadata = { title: "TinyReader · P2W" };

export default function Page() {
  return <StepPage stepId="train_reader" />;
}
